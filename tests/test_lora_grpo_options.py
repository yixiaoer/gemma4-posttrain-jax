"""Opt-in dispatch, legacy defaults and direct host-shard staging controls."""

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from gemma4_posttrain_jax.lora_grpo import validate_options
from gemma4_posttrain_jax.sharding import make_mesh, stage_host_array


def parse(monkeypatch, *extra):
    path = Path(__file__).resolve().parents[1] / "scripts/train_grpo.py"
    spec = importlib.util.spec_from_file_location("grpo_options_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(path), "--output-dir", "unused-output", *extra])
    return module.parse_args()


def test_legacy_defaults_preserved(monkeypatch):
    args = parse(monkeypatch)
    assert (args.execution, args.rollout_engine, args.lora_rank) == ("sync", None, None)
    assert (args.rollout_layout, args.learning_rate, args.max_steps, args.remat) == ("replicated", 1e-6, 30, False)
    assert (args.layer_remat_policy, args.microbatch_size, args.sampler_is_cap) == ("full", None, None)


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--execution", "async"], "sampler-is-cap"),
        (["--lora-alpha", "0"], "alpha"),
        (["--learning-rate", "nan"], "learning_rate"),
        (["--beta", "0.1"], "beta"),
    ],
)
def test_reject_invalid_protocol(monkeypatch, extra, match):
    args = parse(monkeypatch, "--model-path", "model", "--lora-rank", "3", "--rollout-engine", "refill64", *extra)
    with pytest.raises(ValueError, match=match):
        validate_options(args)


def test_reject_ignored_flag(monkeypatch):
    args = parse(monkeypatch, "--model-path", "model", "--lora-rank", "3")
    with pytest.raises(ValueError, match="eval-every"):
        validate_options(args, {"eval-every"})
    with pytest.raises(ValueError, match="audit-execution-layout"):
        validate_options(args, {"audit-execution-layout"})


@pytest.mark.parametrize(
    "extra",
    [
        ["--rollout-slots", "64"],
        ["--rollout-prefill-rows", "8"],
        ["--rollout-decode-quantum", "32"],
    ],
)
def test_legacy_path_rejects_tp_lora_rollout_flags(monkeypatch, extra):
    path = Path(__file__).resolve().parents[1] / "scripts/train_grpo.py"
    spec = importlib.util.spec_from_file_location("grpo_options_main_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [str(path), "--output-dir", "unused-output", *extra])
    with pytest.raises(ValueError, match="rollout-engine"):
        module.main()


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_direct_host_shards_preserve_bytes(dtype):
    mesh = make_mesh(list(reversed(jax.devices())))
    value = jnp.arange(len(jax.devices()) * 7 * 3, dtype=dtype).reshape(-1, 3)
    for spec in (P("d", None), P()):
        layout = NamedSharding(mesh, spec)
        actual = stage_host_array(value, layout)
        assert actual.sharding.is_equivalent_to(layout, 2)
        assert np.asarray(actual).tobytes() == np.asarray(value).tobytes()
