# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Declarative A5 (Ascend950 / UnifiedBus) Memcache transport layer plugins.

Auto-discovered by :class:`MemcacheTransportRegistry` with zero modifications to ``memcache_backend.py``.
"""

import importlib
import sys


def _resolve_backend_module():
    if __package__:
        parent_pkg = __package__.rsplit(".", 1)[0]
        return importlib.import_module(f"{parent_pkg}.memcache_backend")
    if "memcache_backend_under_test" in sys.modules:
        return sys.modules["memcache_backend_under_test"]
    return importlib.import_module("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend")


_backend = _resolve_backend_module()
MemcacheTransportLayerSpec = _backend.MemcacheTransportLayerSpec
register_memcache_transport_layer = _backend.register_memcache_transport_layer

_A5_UB_DEFAULT_ENV = {"ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}'}

register_memcache_transport_layer(
    MemcacheTransportLayerSpec(
        layer="host_urma",
        host_only=True,
        supports_lazy_init=False,
        daemonset_default_env=_A5_UB_DEFAULT_ENV,
    )
)

register_memcache_transport_layer(
    MemcacheTransportLayerSpec(
        layer="device_urma",
        host_only=False,
        supports_lazy_init=True,
        daemonset_default_env=_A5_UB_DEFAULT_ENV,
    )
)

register_memcache_transport_layer(
    MemcacheTransportLayerSpec(
        layer="device_ub_rtp",
        host_only=False,
        supports_lazy_init=True,
        daemonset_default_env=_A5_UB_DEFAULT_ENV,
    )
)

register_memcache_transport_layer(
    MemcacheTransportLayerSpec(
        layer="device_uboe",
        host_only=False,
        supports_lazy_init=False,
        daemonset_default_env=_A5_UB_DEFAULT_ENV,
    )
)
