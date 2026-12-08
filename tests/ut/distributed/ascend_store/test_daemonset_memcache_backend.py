# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for Scheme 3 vllm-ascend MemcacheBackend DaemonSet proxy mode & clean buffer release."""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_STUB_ROOTS = {"torch", "vllm", "memcache_hybrid"}


class _VllmStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in _STUB_ROOTS:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = MagicMock()
        mod.__path__ = []
        mod.__spec__ = spec
        if spec.name == "vllm_ascend":
            return None
        return mod

    def exec_module(self, module):
        return None


if not any(isinstance(f, _VllmStubFinder) for f in sys.meta_path):
    sys.meta_path.append(_VllmStubFinder())


def _load_memcache_backend_module():
    repo_root = Path(__file__).resolve().parents[4]
    backend_dir = repo_root / "vllm_ascend" / "distributed" / "kv_transfer" / "kv_pool" / "ascend_store" / "backend"
    # Stub lightweight sibling imports inside ascend_store so memcache_backend loads standalone
    base_stub = SimpleNamespace(
        QOS_VALUE_MAX=7,
        QOS_VALUE_MIN=0,
        QOS_WARNING_THRESHOLD=4,
        Backend=object,
        BatchResultShapeError=RuntimeError,
        get_scheduler_device_id=lambda _: 0,
        parse_qos_from_extra_config=lambda _: None,
        require_aligned_batch_results=lambda _label, _keys, res: res,
    )
    sys.modules.setdefault(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base",
        base_stub,  # type: ignore[arg-type]
    )
    sys.modules.setdefault(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys",
        SimpleNamespace(LayerwiseKeyBuilder=MagicMock()),  # type: ignore[arg-type]
    )

    class _MemLoc:
        HOST = "HOST"
        DEVICE = "DEVICE"

    sys.modules.setdefault(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer",
        SimpleNamespace(
            BufferDescriptor=SimpleNamespace,
            MemoryLocation=_MemLoc,
            buffer_arrays=lambda bufs: ([b.ptr for b in bufs], [b.size for b in bufs]),
        ),  # type: ignore[arg-type]
    )
    sys.modules.setdefault(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata",
        SimpleNamespace(get_sharded_mamba_group_ids=lambda _: set(), infer_group_block_sizes=lambda *_, **__: [128]),  # type: ignore[arg-type]
    )

    spec = importlib.util.spec_from_file_location("memcache_backend_under_test", backend_dir / "memcache_backend.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestDaemonSetMemcacheBackend(unittest.TestCase):
    def test_daemonset_host_rdma_proxy_forces_zero_dram_and_skips_npu_set_device(self):
        """Engine worker in daemonset host_rdma mode injects DRAM=0, role=writer,NODE_NAME and skips set_device()."""
        mb = _load_memcache_backend_module()
        fake_store = MagicMock()
        fake_store.init.return_value = 0
        fake_store.register_buffer.return_value = 0
        fake_store.unregister_buffer.return_value = 0
        fake_hybrid = SimpleNamespace(DistributedObjectStore=lambda: fake_store)

        with tempfile.TemporaryDirectory() as tmpdir:
            conf = Path(tmpdir) / "mmc-local-inprocess.conf"
            conf.write_text("ock.mmc.local_service.protocol = host_shm:host_rdma\n", encoding="utf-8")
            env = {
                "MMC_LOCAL_CONFIG_PATH": str(conf),
                "MMC_LOCAL_SERVICE_MODE": "daemonset",
                "NODE_NAME": "ascend-node-07",
            }
            with patch.dict(os.environ, env, clear=False), patch.dict(
                sys.modules, {"memcache_hybrid": fake_hybrid}
            ), patch.object(mb.MemcacheBackend, "set_device") as mock_set_device:
                os.environ.pop("MMC_LOCAL_SERVICE_BACKEND_ID", None)
                os.environ.pop("MMC_LOCAL_SERVICE_ROLE", None)

                backend = mb.MemcacheBackend(parallel_config=MagicMock(), device_id=None, init_bm=True)
                self.assertEqual(os.environ["MMC_LOCAL_SERVICE_DRAM_SIZE"], "0")
                self.assertEqual(os.environ["MMC_LOCAL_SERVICE_ROLE"], "writer")
                self.assertEqual(os.environ["MMC_LOCAL_SERVICE_BACKEND_ID"], "ascend-node-07")
                mock_set_device.assert_not_called()

                # Register buffers, then verify close() unregisters all worker GVA slices before closing store!
                bufs = [
                    SimpleNamespace(ptr=0x100000, size=4096, memory_location="DEVICE"),
                    SimpleNamespace(ptr=0x200000, size=8192, memory_location="DEVICE"),
                ]
                backend.register_buffer(bufs)
                self.assertEqual(fake_store.register_buffer.call_count, 2)

                backend.close()
                self.assertEqual(fake_store.unregister_buffer.call_count, 2)
                fake_store.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
