"""Publish prepared FP32 LoRA adapters with explicit collective-permute.

The fixed BF16 base is initialized separately on rollout devices. Publication
accepts unscaled optimizer adapters and applies the original alpha/r preparation
once on learner devices. The consumer's LoRAPolicyParams therefore contains
*prepared* adapters: it must not prepare them again or merge them into the base.

Consumers must not donate/delete/mutate owned arrays or launch device work absent
from their returned pytree. Aliases may be returned, but retain memory. Failures
after device work begins close the owner to further use; recovery creates a fresh
owner and republishes the checkpoint's raw adapters at its saved version.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Any

from .ici_transfer import _reshard, destination_layout_on_source, transfer_array_ici


@dataclass(frozen=True)
class _Snapshot:
    policy: Any
    version: int


def _named_devices(sharding: Any) -> tuple[Any, ...]:
    from jax.sharding import NamedSharding

    if not isinstance(sharding, NamedSharding) or not sharding.is_fully_addressable:
        raise ValueError("LoRA publication requires fully addressable NamedSharding")
    if sharding.memory_kind != "device":
        raise ValueError("LoRA publication only accepts device memory, never host offload")
    devices = tuple(sharding.mesh.devices.flat)
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("LoRA publication requires two devices in each role")
    return devices


def _check_base(base: Any, destinations: Any, config: Any) -> None:
    import jax

    from .lora import check_lora_config

    check_lora_config(config)
    layouts = jax.tree.leaves(destinations)
    leaves = jax.tree.leaves(base)
    if not layouts or not leaves:
        raise ValueError("base and adapter destination trees must be nonempty")
    target = _named_devices(layouts[0])
    if any(_named_devices(layout) != target for layout in layouts):
        raise ValueError("all adapter destinations must use one ordered rollout device group")
    for value in leaves:
        if not isinstance(value, jax.Array) or str(value.dtype) != "bfloat16" or not value.is_fully_addressable:
            raise ValueError("fixed base must be an addressable BF16 JAX tree")
        if _named_devices(value.sharding) != target:
            raise ValueError("fixed base must already reside on the rollout group")
    jax.block_until_ready(base)


def _check_source(base: Any, raw: Any, destinations: Any, config: Any) -> None:
    import jax

    from .lora import check_lora_params

    check_lora_params(base, raw, config)
    leaves, tree = jax.tree.flatten(raw)
    layouts, layout_tree = jax.tree.flatten(destinations)
    if tree != layout_tree or not leaves:
        raise ValueError("adapter and destination trees must have identical typed structure")
    source = None
    target = _named_devices(layouts[0])
    for value, layout in zip(leaves, layouts, strict=True):
        if not isinstance(value, jax.Array) or str(value.dtype) != "float32" or not value.is_fully_addressable:
            raise ValueError("source adapters must be addressable FP32 JAX arrays")
        devices = _named_devices(value.sharding)
        source = devices if source is None else source
        if devices != source or _named_devices(layout) != target:
            raise ValueError("all adapters must use the same ordered device groups")
        if set(source) & set(target):
            raise ValueError("learner and rollout groups must be disjoint")
        if {d.platform for d in source + target} not in ({"cpu"}, {"tpu"}):
            raise ValueError("publication requires one CPU or TPU runtime")
        value.sharding.shard_shape(value.shape)
        layout.shard_shape(value.shape)


@lru_cache(maxsize=16)
def _preparer(config: Any, shardings: Any) -> Any:
    import jax

    from .lora import prepare_lora_params

    return jax.jit(lambda raw: prepare_lora_params(raw, config), in_shardings=(shardings,), out_shardings=shardings)


@lru_cache(maxsize=64)
def _read_bits(sharding: Any) -> Any:
    """Read actual buffers and reduce finiteness across every physical replica."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    @jax.shard_map(mesh=sharding.mesh, in_specs=sharding.spec, out_specs=(sharding.spec, P()), check_vma=False)
    def read(value):
        bits = jax.lax.bitcast_convert_type(value, jnp.uint32)
        finite = jnp.all((bits & jnp.uint32(0x7F800000)) != jnp.uint32(0x7F800000))
        return bits, jax.lax.pmin(finite.astype(jnp.int32), sharding.mesh.axis_names).astype(jnp.bool_)

    return jax.jit(read)


@lru_cache(maxsize=64)
def _decoder(sharding: Any) -> Any:
    import jax
    import jax.numpy as jnp

    return jax.jit(
        lambda bits: jax.lax.bitcast_convert_type(bits, jnp.float32),
        in_shardings=sharding,
        out_shardings=sharding,
    )


@lru_cache(maxsize=64)
def _equal_bits(sharding: Any) -> Any:
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    @jax.shard_map(mesh=sharding.mesh, in_specs=(sharding.spec, sharding.spec), out_specs=P(), check_vma=False)
    def equal(expected, actual):
        same = jnp.all(expected == actual)
        return jax.lax.pmin(same.astype(jnp.int32), sharding.mesh.axis_names).astype(jnp.bool_)

    return jax.jit(equal)


def _finite_bits(value: Any) -> Any:
    import jax

    bits, finite = _read_bits(value.sharding)(value)
    jax.block_until_ready((bits, finite))
    if not bool(jax.device_get(finite)):
        raise ValueError("nonfinite raw, prepared or received LoRA adapter")
    return bits


def transfer_prepared_adapters(raw: Any, destinations: Any, config: Any, *, roundtrip_check: bool) -> tuple[Any, dict]:
    """Prepare on L2, send uint32 payloads using ppermute, and optionally verify."""
    import jax

    started = time.perf_counter()
    raw_leaves = jax.tree.leaves(raw)
    for value in raw_leaves:
        _finite_bits(value)
    prepared = _preparer(config, jax.tree.map(lambda value: value.sharding, raw))(raw)
    jax.block_until_ready(prepared)
    leaves, tree = jax.tree.flatten(prepared)
    layouts = jax.tree.leaves(destinations)
    outputs = []
    validation_s = 0.0
    physical_bytes = 0
    for value, layout in zip(leaves, layouts, strict=True):
        expected = _finite_bits(value)
        transported = transfer_array_ici(expected, layout)
        incoming = _decoder(layout)(transported)
        actual = _finite_bits(incoming)
        outputs.append(incoming)
        physical_bytes += sum(shard.data.nbytes for shard in incoming.addressable_shards)
        if roundtrip_check:
            validation_started = time.perf_counter()
            mirror = destination_layout_on_source(expected, layout)
            returned = transfer_array_ici(actual, mirror)
            same = _equal_bits(mirror)(_reshard(mirror)(expected), returned)
            jax.block_until_ready(same)
            if not bool(jax.device_get(same)):
                raise ValueError("LoRA destination FP32 bits differ, including physical replicas")
            validation_s += time.perf_counter() - validation_started
    result = jax.tree.unflatten(tree, outputs)
    jax.block_until_ready(result)
    elapsed = time.perf_counter() - started
    return result, {
        "protocol": "direct-lora-fp32-ppermute-v1",
        "source_adapter_convention": "unscaled_fp32",
        "destination_adapter_convention": "prepared_fp32",
        "prepared_alpha_over_rank": config.alpha / config.rank,
        "transport": "uint32 bitcast / shared four-device mesh / lax.ppermute",
        "base_transferred": False,
        "host_weight_payload_bytes": 0,
        "raw_prepared_received_finite": True,
        "logical_adapter_bytes": sum(value.nbytes for value in leaves),
        "destination_physical_adapter_bytes": physical_bytes,
        "adapter_leaves": len(leaves),
        "roundtrip_check": roundtrip_check,
        "all_destination_replicas_bits_equal": True if roundtrip_check else None,
        "forward_prepare_finite_collective_ready_s": elapsed - validation_s,
        "roundtrip_validation_s": validation_s,
        "total_s": elapsed,
        "timing_includes_cold_compilation_when_uncached": True,
        "inherits_previous_full_policy_timing": False,
    }


class NativeLoRAPolicyOwner:
    """Serialize publish/consume; a policy contains already prepared adapters."""

    def __init__(self, base_bf16: Any, destination_adapter_shardings: Any, lora_config: Any, *, roundtrip_check=True):
        if not isinstance(roundtrip_check, bool):
            raise ValueError("roundtrip_check must be bool")
        _check_base(base_bf16, destination_adapter_shardings, lora_config)
        self._base = base_bf16
        self._destinations = destination_adapter_shardings
        self._config = lora_config
        self._roundtrip_check = roundtrip_check
        self._snapshot: _Snapshot | None = None
        self._lock = Lock()
        self._failed = False
        self._closed = False

    @property
    def version(self) -> int | None:
        return None if self._snapshot is None else self._snapshot.version

    @property
    def failed(self) -> bool:
        return self._failed

    def _enter(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("LoRA policy owner is busy")
        if self._failed or self._closed:
            self._lock.release()
            raise RuntimeError("LoRA policy owner has failed device work or is closed")

    def publish(self, unscaled_adapters_f32: Any, *, version: int) -> dict[str, Any]:
        self._enter()
        try:
            _check_version(version)
            if self._snapshot is not None and version <= self._snapshot.version:
                raise ValueError("publication requires a strictly newer version")
            _check_source(self._base, unscaled_adapters_f32, self._destinations, self._config)
            import jax

            from .lora_training import LoRAPolicyParams

            try:
                jax.block_until_ready(unscaled_adapters_f32)
                incoming, report = transfer_prepared_adapters(
                    unscaled_adapters_f32, self._destinations, self._config, roundtrip_check=self._roundtrip_check
                )
                jax.block_until_ready(incoming)
            except BaseException:
                self._failed = True
                raise
            self._snapshot = _Snapshot(LoRAPolicyParams(self._base, incoming), version)
            return report | {"version": version}
        finally:
            self._lock.release()

    def consume(self, expected_version: int, consumer: Callable[[Any], Any]) -> Any:
        self._enter()
        try:
            _check_version(expected_version)
            snapshot = self._snapshot
            if snapshot is None or snapshot.version != expected_version:
                raise ValueError("consumer must request the currently published version")
            import jax

            try:
                result = consumer(snapshot.policy)
                jax.block_until_ready(result)
            except BaseException:
                self._failed = True
                raise
            return result
        finally:
            self._lock.release()

    def close(self) -> None:
        self._enter()
        try:
            self._closed = True
            self._snapshot = None
            self._base = None
        finally:
            self._lock.release()


def _check_version(version: int) -> None:
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError("policy version must be a nonnegative integer, not bool")
