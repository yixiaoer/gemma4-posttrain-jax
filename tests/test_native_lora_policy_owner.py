"""Owner lifecycle plus explicit four-device adapter bit/replica controls."""

import os
import sys
import unittest
from threading import Thread
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

from gemma4_posttrain_jax import native_lora_policy_owner as module


class Policy(NamedTuple):
    frozen_base: object
    adapters_f32: object


class OwnerControls(unittest.TestCase):
    def setUp(self):
        self.ready = []
        self.jax = SimpleNamespace(block_until_ready=self.ready.append)
        for patch in (
            mock.patch.dict(
                sys.modules,
                {"jax": self.jax, "gemma4_posttrain_jax.lora_training": SimpleNamespace(LoRAPolicyParams=Policy)},
            ),
            mock.patch.object(module, "_check_base"),
            mock.patch.object(module, "_check_source"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(module, "transfer_prepared_adapters")
        self.transfer = patch.start()
        self.addCleanup(patch.stop)
        self.base = object()
        self.owner = module.NativeLoRAPolicyOwner(self.base, "destinations", "config")

    def publish(self, incoming, version=0):
        self.transfer.return_value = (incoming, {"roundtrip_check": True})
        return self.owner.publish("raw", version=version)

    def test_atomic_version_and_prepared_container(self):
        self.publish("first", 2)
        seen = []
        self.jax.block_until_ready = lambda value: seen.append((value, self.owner.version))
        self.publish("second", 3)
        self.assertEqual(seen, [("raw", 2), ("second", 2)])
        policy = self.owner.consume(3, lambda value: value)
        self.assertIs(policy.frozen_base, self.base)
        self.assertEqual(policy.adapters_f32, "second")
        self.transfer.assert_called_with("raw", "destinations", "config", roundtrip_check=True)

    def test_validation_and_versions_do_not_poison(self):
        for value in (True, -1, 1.5, None):
            with self.assertRaises(ValueError):
                self.owner.publish("raw", version=value)
        self.transfer.assert_not_called()
        self.publish("old", 4)
        with self.assertRaises(ValueError):
            self.publish("bad", 4)
        with (
            mock.patch.object(module, "_check_source", side_effect=ValueError("layout")),
            self.assertRaises(ValueError),
        ):
            self.owner.publish("raw", version=5)
        self.assertFalse(self.owner.failed)
        self.assertEqual(self.owner.version, 4)
        for version in (3, 5, True):
            with self.assertRaises(ValueError):
                self.owner.consume(version, lambda _: self.fail("must not consume"))

    def test_transfer_and_ready_fail_closed(self):
        for phase in ("raw", "transfer", "incoming"):
            self.owner = module.NativeLoRAPolicyOwner(self.base, "destinations", "config")
            self.jax.block_until_ready = self.ready.append
            self.transfer.side_effect = None
            self.publish("old", 2)
            snapshot = self.owner._snapshot
            self.transfer.return_value = ("incoming", {})

            def ready(value, phase=phase):
                if phase == value:
                    raise RuntimeError("incomplete")

            self.jax.block_until_ready = ready
            if phase == "transfer":
                self.transfer.side_effect = ValueError("bad bits")
            with self.assertRaises((ValueError, RuntimeError)):
                self.owner.publish("raw", version=3)
            self.assertIs(self.owner._snapshot, snapshot)
            self.assertEqual(self.owner.version, 2)
            self.assertTrue(self.owner.failed)
            for action in (self.owner.close, lambda: self.owner.consume(2, lambda p: p)):
                with self.assertRaises(RuntimeError):
                    action()

    def test_lock_covers_callback_and_readiness(self):
        self.publish("old")
        events = []

        def busy():
            for action in (self.owner.close, lambda: self.owner.publish("raw", version=1)):
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    action()

        def callback(policy):
            busy()
            thread = Thread(target=busy)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            events.append("callback")
            return policy

        def ready(_):
            busy()
            events.append("ready")

        self.jax.block_until_ready = ready
        self.owner.consume(0, callback)
        self.assertEqual(events, ["callback", "ready"])

    def test_consumer_failure_and_fresh_restore(self):
        self.publish("old", 12)
        with self.assertRaisesRegex(RuntimeError, "callback"):
            self.owner.consume(12, lambda _: (_ for _ in ()).throw(RuntimeError("callback")))
        self.assertTrue(self.owner.failed)
        with self.assertRaises(RuntimeError):
            self.owner.publish("raw", version=13)
        restored = module.NativeLoRAPolicyOwner(self.base, "destinations", "config")
        self.transfer.return_value = ("restored prepared", {})
        restored.publish("checkpoint raw", version=12)
        self.assertEqual(restored.consume(12, lambda p: p.adapters_f32), "restored prepared")

    def test_consumer_output_wait_failure_is_closed(self):
        self.publish("old", 2)
        self.jax.block_until_ready = mock.Mock(side_effect=RuntimeError("unfinished consumer"))
        with self.assertRaisesRegex(RuntimeError, "unfinished consumer"):
            self.owner.consume(2, lambda p: p)
        self.assertTrue(self.owner.failed)
        self.assertEqual(self.owner.version, 2)
        with self.assertRaises(RuntimeError):
            self.owner.close()

    def test_unchecked_and_returned_aliases_preserved(self):
        self.owner = module.NativeLoRAPolicyOwner(self.base, "destinations", "config", roundtrip_check=False)
        old = SimpleNamespace(delete=mock.Mock(side_effect=AssertionError("must never delete")))
        self.publish(old)
        self.assertFalse(self.transfer.call_args.kwargs["roundtrip_check"])
        alias = self.owner.consume(0, lambda p: p)
        self.publish("new", 1)
        self.owner.close()
        self.assertIs(alias.adapters_f32, old)
        self.assertIs(alias.frozen_base, self.base)
        old.delete.assert_not_called()
        self.assertIsNone(self.owner.version)


class ProjectionBase(NamedTuple):
    q_proj: object
    k_proj: object
    v_proj: object
    o_proj: object


class LayerBase(NamedTuple):
    attention: ProjectionBase


class Base(NamedTuple):
    layers: tuple


def real_device_control(platform):
    """Small typed projection fixture, not a model-generation qualification."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from gemma4_posttrain_jax.lora import (
        AttentionLoRAParams,
        Gemma4LoRAParams,
        LoRAConfig,
        LowRankParams,
        prepare_lora_params,
    )
    from gemma4_posttrain_jax.tp_rollout import tp_lora_param_specs, tp_shardings

    devices = sorted(jax.devices(platform), key=lambda device: device.id)
    if len(devices) != 4:
        raise ValueError("four devices required")
    source_mesh = Mesh(np.array(devices[:2]), ("d",))
    target_mesh = Mesh(np.array(devices[2:]).reshape(1, 2), ("dp", "tp"))
    target_replicated = NamedSharding(target_mesh, P())
    source_layout = NamedSharding(source_mesh, P("d", None))
    config = LoRAConfig()

    def weight(shape):
        return jax.device_put(np.full(shape, 0.25, np.float32), target_replicated).astype(jnp.bfloat16)

    base = Base(
        (
            LayerBase(
                ProjectionBase(weight((8, 1, 2, 4)), weight((8, 1, 1, 4)), weight((8, 1, 1, 4)), weight((1, 2, 4, 8)))
            ),
            LayerBase(ProjectionBase(weight((8, 1, 2, 4)), None, None, weight((1, 2, 4, 8)))),
        )
    )

    def adapter(inputs, outputs, offset):
        a = (np.arange(inputs * config.rank, dtype=np.float32).reshape(inputs, config.rank) - offset) / 1024
        b = (np.arange(config.rank * outputs, dtype=np.float32).reshape(config.rank, outputs) - 17) / 512
        a[0, 0] = np.float32(-0.0)
        a.view(np.uint32)[0, 1:6] = np.array([0, 1, 0x80000001, 0x007FFFFF, 0x00800000], np.uint32)
        b[0, 0] = np.float32(-0.0)
        return LowRankParams(jax.device_put(a, source_layout), jax.device_put(b, source_layout))

    raw = Gemma4LoRAParams(
        (
            AttentionLoRAParams(adapter(8, 8, 7), adapter(8, 4, 3), adapter(8, 4, 5), adapter(8, 8, 9)),
            AttentionLoRAParams(adapter(8, 8, 11), None, None, adapter(8, 8, 13)),
        )
    )
    destinations = tp_shardings(target_mesh, tp_lora_param_specs(raw))
    expected = prepare_lora_params(raw, config)
    expected_bits = [np.asarray(v).view(np.uint32).copy() for v in jax.tree.leaves(expected)]
    base_bits = [np.asarray(v).view(np.uint16).copy() for v in jax.tree.leaves(base)]
    source_bits = [np.asarray(v).view(np.uint32).copy() for v in jax.tree.leaves(raw)]
    owner = module.NativeLoRAPolicyOwner(base, destinations, config)
    report = owner.publish(raw, version=7)
    first = owner.consume(7, lambda p: p)
    if first.frozen_base is not base:
        raise AssertionError("base identity changed")
    for value, bits in zip(jax.tree.leaves(first.adapters_f32), expected_bits, strict=True):
        np.testing.assert_array_equal(np.asarray(value).view(np.uint32), bits)
        for shard in value.addressable_shards:
            np.testing.assert_array_equal(np.asarray(shard.data).view(np.uint32), bits[shard.index])
    raw2 = jax.jit(lambda tree: jax.tree.map(lambda value: value + jnp.float32(0.125), tree))(raw)
    owner.publish(raw2, version=8)
    second = owner.consume(8, lambda p: p)
    if all(
        np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))
        for a, b in zip(jax.tree.leaves(first.adapters_f32), jax.tree.leaves(second.adapters_f32), strict=True)
    ):
        raise AssertionError("new source version did not change received adapters")
    owner.close()
    for value, bits in zip(jax.tree.leaves(first.adapters_f32), expected_bits, strict=True):
        np.testing.assert_array_equal(np.asarray(value).view(np.uint32), bits)
    for value, bits in zip(jax.tree.leaves(base), base_bits, strict=True):
        np.testing.assert_array_equal(np.asarray(value).view(np.uint16), bits)
    for value, bits in zip(jax.tree.leaves(raw), source_bits, strict=True):
        np.testing.assert_array_equal(np.asarray(value).view(np.uint32), bits)

    # Corrupt one actual destination replica after decoding, before its independent
    # bit reader. The reverse collective must detect that replica even for P().
    original_decoder = module._decoder
    corrupted = False

    def decoder(layout):
        decode = original_decoder(layout)

        def run(bits):
            nonlocal corrupted
            actual = decode(bits)
            if corrupted or layout.spec != P():
                return actual
            corrupted = True
            shards = list(actual.addressable_shards)
            buffers = [shard.data for shard in shards]
            buffers[-1] = jax.jit(
                lambda value: jax.lax.bitcast_convert_type(
                    jax.lax.bitcast_convert_type(value, jnp.uint32).at[0, 0].set(jnp.uint32(0x3F800001)), jnp.float32
                ),
                out_shardings=buffers[-1].sharding,
            )(buffers[-1])
            return jax.make_array_from_single_device_arrays(actual.shape, layout, buffers)

        return run

    bad = module.NativeLoRAPolicyOwner(base, destinations, config)
    with mock.patch.object(module, "_decoder", side_effect=decoder):
        try:
            bad.publish(raw, version=0)
        except ValueError as error:
            if "bits differ" not in str(error):
                raise
        else:
            raise AssertionError("corrupted second replica was accepted")
    if not corrupted or not bad.failed or bad.version is not None:
        raise AssertionError("failed publication was not atomic and closed")
    for action in (bad.close, lambda: bad.consume(0, lambda p: p)):
        try:
            action()
        except RuntimeError:
            pass
        else:
            raise AssertionError("failed owner resumed")

    restored = module.NativeLoRAPolicyOwner(base, destinations, config, roundtrip_check=False)
    unchecked = restored.publish(raw2, version=8)
    if unchecked["all_destination_replicas_bits_equal"] is not None or unchecked["roundtrip_validation_s"] != 0:
        raise AssertionError("unchecked publication claimed complete bit validation")
    restored.consume(8, lambda p: p.adapters_f32)
    malformed = raw2._replace(layers=raw2.layers[:1])
    try:
        restored.publish(malformed, version=9)
    except ValueError:
        pass
    else:
        raise AssertionError("bad adapter schema accepted")
    if restored.failed or restored.version != 8:
        raise AssertionError("static schema rejection poisoned owner")
    bad_raw = jax.tree.map(lambda v: v, raw2)
    bad_q = bad_raw.layers[0].q_proj._replace(a=raw2.layers[0].q_proj.a.at[0, 0].set(jnp.inf))
    bad_raw = bad_raw._replace(layers=(bad_raw.layers[0]._replace(q_proj=bad_q), *bad_raw.layers[1:]))
    try:
        restored.publish(bad_raw, version=9)
    except ValueError as error:
        if "nonfinite" not in str(error):
            raise
    else:
        raise AssertionError("nonfinite source accepted")
    if not restored.failed or restored.version != 8:
        raise AssertionError("nonfinite rejection did not preserve old committed version")
    return {
        "publication": report,
        "source_fp32_bits_unchanged": True,
        "finite_encodings_cover_signed_zero_and_subnormal": True,
        "target_prepared_fp32_all_physical_replicas_exact": True,
        "base_bits_and_identity_unchanged": True,
        "nonzero_adapter_update_observed": True,
        "old_alias_after_replace_and_close_readable": True,
        "second_replica_corruption_rejected": True,
        "nonfinite_source_fail_closed": True,
        "static_schema_rejection_keeps_owner_usable": True,
        "fresh_owner_republishes_saved_version": 8,
        "unchecked_report_preserved": True,
        "scope": "Small projection tree publication; no generation, E2B or previous timing qualification",
    }


@unittest.skipUnless(os.environ.get("LORA_OWNER_REAL_DEVICES") in ("cpu", "tpu"), "explicit real-device control")
class RealDevices(unittest.TestCase):
    def test_exact_transfer_and_failed_replica(self):
        real_device_control(os.environ["LORA_OWNER_REAL_DEVICES"])


if __name__ == "__main__":
    unittest.main()
