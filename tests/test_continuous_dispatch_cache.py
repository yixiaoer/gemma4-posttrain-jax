"""Reuse executables for new values while distinguishing shape, dtype and physical devices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from gemma4_posttrain_jax.continuous_batching import ContinuousBatcher
from gemma4_posttrain_jax.sampler import SamplerConfig


def test_dispatch_reuses_layout_but_separates_shape_and_dtype(grad_tiny):
    _, _, config = grad_tiny
    engine = ContinuousBatcher(config, SamplerConfig(1, 1), slots=1)
    function = jax.jit(lambda value: value + 1)
    for i in range(2):
        # Equal independently created shardings must share the cache, regardless of Python identity.
        sharding = NamedSharding(Mesh(np.asarray(jax.devices()[:1]), ("d",)), P())
        value = jax.device_put(np.arange(4, dtype=np.float32) + i, sharding)
        actual = engine._call("decode", function, value)
        np.testing.assert_array_equal(actual, np.asarray(value) + 1)
    assert engine.metrics.compilations == 1
    for shape, dtype in [((8,), jnp.float32), ((8,), jnp.int32)]:
        value = jax.device_put(jnp.zeros(shape, dtype), sharding)
        actual = engine._call("decode", function, value)
        np.testing.assert_array_equal(actual, np.ones(shape, dtype))
    assert engine.metrics.compilations == 3


@pytest.mark.skipif(len(jax.devices()) < 2, reason="requires at least two CPU or TPU devices")
def test_dispatch_separates_physical_device_sets(grad_tiny):
    _, _, config = grad_tiny
    engine = ContinuousBatcher(config, SamplerConfig(1, 1), slots=1)
    function = jax.jit(lambda value: value * 2)
    for device in jax.devices()[:2]:
        sharding = NamedSharding(Mesh(np.asarray([device]), ("d",)), P())
        value = jax.device_put(np.arange(4, dtype=np.float32), sharding)
        actual = engine._call("decode", function, value)
        np.testing.assert_array_equal(actual, np.arange(4, dtype=np.float32) * 2)
        assert actual.devices() == {device}
    assert engine.metrics.compilations == 2
