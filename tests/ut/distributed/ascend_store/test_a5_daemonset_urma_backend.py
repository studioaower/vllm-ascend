# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for Scheme 3 A5 incremental vllm-ascend patch & zero-if/else A6/A7/A8 transport extensibility."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from test_daemonset_memcache_backend import _load_memcache_backend_module


class TestA5DaemonSetUrmaBackend(unittest.TestCase):
    def test_a5_host_urma_and_device_urma_inject_ub_comm_res_and_lazy_init(self):
        """A5 plugin injects ASCEND_LOCAL_COMM_RES v1.3 and enables lazy_init on device_urma without core edits."""
        mb = _load_memcache_backend_module()
        fake_store = MagicMock()
        fake_store.init.return_value = 0
        fake_hybrid = SimpleNamespace(DistributedObjectStore=lambda: fake_store)

        with tempfile.TemporaryDirectory() as tmpdir:
            conf = Path(tmpdir) / "mmc-local-inprocess.conf"
            conf.write_text("ock.mmc.local_service.protocol = host_shm:host_urma\n", encoding="utf-8")
            env = {
                "MMC_LOCAL_CONFIG_PATH": str(conf),
                "MMC_LOCAL_SERVICE_MODE": "daemonset",
                "NODE_NAME": "a5-sp0-node01",
                "MF_DEVICE_UB_QOS": "3",
            }
            with patch.dict(os.environ, env, clear=False), patch.dict(
                sys.modules, {"memcache_hybrid": fake_hybrid}
            ), patch.object(mb.MemcacheBackend, "set_device") as mock_set_device:
                os.environ.pop("ASCEND_LOCAL_COMM_RES", None)
                backend = mb.MemcacheBackend(parallel_config=MagicMock(), device_id=None, init_bm=True)
                self.assertEqual(os.environ["ASCEND_LOCAL_COMM_RES"], '{"version":"1.3"}')
                self.assertEqual(os.environ["MMC_LOCAL_SERVICE_DRAM_SIZE"], "0")
                mock_set_device.assert_not_called()
                backend.close()

            conf.write_text("ock.mmc.local_service.protocol = host_shm:device_urma\n", encoding="utf-8")
            with patch.dict(os.environ, env, clear=False), patch.dict(
                sys.modules, {"memcache_hybrid": fake_hybrid}
            ):
                lazy_backend = mb.MemcacheBackend(parallel_config=MagicMock(), device_id=0, init_bm=True, lazy_init=True)
                self.assertTrue(lazy_backend._lazy_init)  # pylint: disable=protected-access
                self.assertFalse(lazy_backend._store_initialized)  # pylint: disable=protected-access

    def test_future_a6_a7_a8_transports_onboard_via_registry_and_env_json_with_zero_ifelse(self):
        """Future A6, A7, A8 transports register declaratively without touching MemcacheBackend.__init__."""
        mb = _load_memcache_backend_module()
        mb.register_memcache_transport_layer(
            mb.MemcacheTransportLayerSpec(
                layer="device_a6_ub2",
                host_only=False,
                supports_lazy_init=True,
                daemonset_default_env={"ASCEND_UB2_COMM_RES": "v2.0"},
            )
        )
        env_json = json.dumps(
            [
                {
                    "layer": "device_a7_photonic",
                    "host_only": False,
                    "supports_lazy_init": True,
                    "daemonset_default_env": {"ASCEND_PHOTONIC_VER": "1.0"},
                },
                {
                    "layer": "host_a8_cxl",
                    "host_only": True,
                    "supports_lazy_init": False,
                    "daemonset_default_env": {"ASCEND_CXL_SHM": "enabled"},
                },
            ]
        )
        fake_store = MagicMock()
        fake_store.init.return_value = 0
        fake_hybrid = SimpleNamespace(DistributedObjectStore=lambda: fake_store)

        with tempfile.TemporaryDirectory() as tmpdir:
            conf = Path(tmpdir) / "mmc-local-inprocess.conf"
            conf.write_text("ock.mmc.local_service.protocol = host_shm:host_a8_cxl\n", encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "MMC_LOCAL_CONFIG_PATH": str(conf),
                    "MMC_LOCAL_SERVICE_MODE": "daemonset",
                    "VLLM_ASCEND_EXTRA_MMC_TRANSPORTS_JSON": env_json,
                },
                clear=False,
            ), patch.dict(sys.modules, {"memcache_hybrid": fake_hybrid}), patch.object(
                mb.MemcacheBackend, "set_device"
            ) as mock_set_device:
                backend = mb.MemcacheBackend(parallel_config=MagicMock(), device_id=None, init_bm=True)
                self.assertEqual(os.environ["ASCEND_CXL_SHM"], "enabled")
                mock_set_device.assert_not_called()
                backend.close()

            self.assertEqual(
                mb.MemcacheTransportRegistry.analyze_protocol("host_shm:device_a6_ub2", apply_daemonset_env=False),
                (False, True),
            )
            with patch.dict(os.environ, {"VLLM_ASCEND_EXTRA_MMC_TRANSPORTS_JSON": env_json}, clear=False):
                self.assertEqual(
                    mb.MemcacheTransportRegistry.analyze_protocol("host_shm:device_a7_photonic", apply_daemonset_env=False),
                    (False, True),
                )


if __name__ == "__main__":
    unittest.main()
