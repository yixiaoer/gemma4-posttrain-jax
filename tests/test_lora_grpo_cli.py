"""Real HF files and CLI sync/async four-step runs with fresh-process recovery."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import TINY_A, build_hf_model
from safetensors.numpy import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from gemma4_posttrain_jax.lora_grpo import request_identities, source_indices

ROOT = Path(__file__).resolve().parents[1]


def test_cursor_order_and_identity():
    assert source_indices(4, 11, 2, order="sequential", seed=7).tolist() == [8, 9]
    assert source_indices(5, 11, 2, order="sequential", seed=7).tolist() == [0, 1]
    assert request_identities(5, 2, 3).tolist() == [[10, 0], [10, 1], [10, 2], [11, 0], [11, 1], [11, 2]]
    with pytest.raises(ValueError, match="uint32"):
        request_identities(2**32, 2, 3)


@pytest.fixture(scope="module")
def cli_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("lora-grpo-cli")
    model_path = root / "model"
    raw = {
        **TINY_A,
        "vocab_size": 96,
        "vocab_size_per_layer_input": 96,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
    }
    model = build_hf_model(raw, seed=7, weight_std=0.03, norm_std=0.05, layer_scalar_min=0.8)
    model.save_pretrained(model_path)
    words = ["<pad>", "<eos>", "<bos>", "<unk>", *map(str, range(4, 96))]
    token = Tokenizer(models.WordLevel(dict(zip(words, range(96), strict=True)), unk_token="<unk>"))
    token.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=token, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", unk_token="<unk>"
    ).save_pretrained(model_path)
    records = [{"question": str(i), "gold": "4", "gold_alternatives": list(map(str, range(5, 50)))} for i in range(20)]
    dataset = root / "train.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in records))
    return root, model_path, dataset


@pytest.mark.parametrize(
    "execution,engine", [("sync", "refill64"), ("async", "refill64"), ("sync", "native"), ("async", "static64")]
)
def test_real_cli_four_steps_and_new_process_resume(cli_model, execution, engine):
    root, model, dataset = cli_model
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "JAX_DEFAULT_MATMUL_PRECISION": "highest",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=4",
        "PYTHONPATH": str(ROOT),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
    }
    common = [
        "--model-path",
        str(model),
        "--data-path",
        str(dataset),
        "--data-order",
        "sequential",
        "--prompt-style",
        "plain",
        "--execution",
        execution,
        "--rollout-engine",
        engine,
        "--lora-rank",
        "2",
        "--lora-alpha",
        "3",
        "--lora-targets",
        "q_proj",
        "v_proj",
        "--lora-init-seed",
        "3",
        "--seed",
        "17",
        "--prompt-batch-size",
        "2",
        "--group-size",
        "4",
        "--max-prompt-len",
        "32",
        "--max-new-tokens",
        "4",
        "--microbatch-size",
        "4",
        "--rollout-slots",
        "4",
        "--rollout-prefill-rows",
        "1",
        "--rollout-decode-quantum",
        "2",
        "--vocab-chunk",
        "24",
        "--sequence-chunk",
        "8",
        "--learning-rate",
        "0.001",
        "--sampler-is-cap",
        "2",
        "--max-steps",
        "4",
        "--save-every",
        "2",
        "--reward-workers",
        "1",
        "--audit-rollout-batches",
        "--audit-update-state",
        "--audit-final-state",
    ]

    def invoke(name, extra=(), success=True):
        out = root / f"{execution}-{engine}-{name}"
        log = root / f"{execution}-{engine}-{name}.log"
        with log.open("w") as stream:
            process = subprocess.run(
                [sys.executable, str(ROOT / "scripts/train_grpo.py"), *common, "--output-dir", str(out), *extra],
                cwd=ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=360,
            )
        assert (process.returncode == 0) == success, log.read_text()[-14000:]
        return out, log

    full, _ = invoke("full")
    prefix = full / "checkpoints/step_00000002"
    resume, _ = invoke("resume", ("--resume", str(prefix)))
    for step in (2, 3):
        for kind in ("consumed", "metrics"):
            with np.load(full / f"{kind}_{step:04d}.npz") as left, np.load(resume / f"{kind}_{step:04d}.npz") as right:
                assert left.files == right.files
                for name in left:
                    assert left[name].dtype == right[name].dtype and left[name].shape == right[name].shape
                    assert left[name].tobytes() == right[name].tobytes(), (kind, step, name)
    final = full / "checkpoints/step_00000004/state.safetensors"
    assert final.read_bytes() == (resume / "checkpoints/step_00000004/state.safetensors").read_bytes()
    before, after = load_file(prefix / "state.safetensors"), load_file(final)
    assert any(before[k].tobytes() != after[k].tobytes() for k in before if "params_f32" in k)
    report = json.loads((full / "summary.json").read_text())
    assert report["complete"] and report["final_state"]["all_finite"]
    if engine != "native":
        assert all(row["generation"]["scheduler"]["compilations"] == 0 for row in report["steps"][1:])
    if execution == "async":
        assert any("pending" in key for key in after)
        assert all(row["max_pending"] == 1 for row in report["steps"])
    _, bad = invoke("reject-lr", ("--resume", str(prefix), "--learning-rate", "0.002"), success=False)
    assert "identity changed" in bad.read_text()
