"""CLI/checkpoint controls and CPU graph bridges for static layer remat policies."""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import inspect
import io
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts/train_grpo.py"


def trainer_functions():
    source = ast.parse(TRAINER.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in ("parse_args", "validate_resume_config")
    ]
    namespace = {"argparse": argparse, "Path": Path, "Any": Any, "__doc__": "CPU CLI control"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(TRAINER), "exec"), namespace)
    return namespace


class LayerRematConfiguration(unittest.TestCase):
    def test_cli_keeps_default_and_requires_explicit_remat_for_dots(self):
        parse = trainer_functions()["parse_args"]
        for options, remat, policy in (
            ([], False, "full"),
            (["--remat"], True, "full"),
            (["--remat", "--layer-remat-policy", "dots_saveable"], True, "dots_saveable"),
        ):
            with mock.patch.object(sys, "argv", ["train_grpo.py", "--output-dir", "unused", *options]):
                args = parse()
            self.assertEqual((args.remat, args.layer_remat_policy), (remat, policy))
        for options in (["--layer-remat-policy", "dots_saveable"], ["--layer-remat-policy", "none"]):
            with (
                mock.patch.object(sys, "argv", ["train_grpo.py", "--output-dir", "unused", *options]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse()

    def test_resume_legacy_full_and_explicit_policy_are_strict(self):
        validate = trainer_functions()["validate_resume_config"]
        for enabled in (False, True):
            old = {"beta": 0.0, "remat": enabled, "kl_estimator": "none", "kl_clamp_value": None}
            current = old | {"layer_remat_policy": "full"}
            validate(old, current)
            self.assertNotIn("layer_remat_policy", old)
            validate(current, current)
            with self.assertRaises(ValueError):
                validate(old, current | {"layer_remat_policy": "dots_saveable"})
        dots = current | {"layer_remat_policy": "dots_saveable"}
        validate(dots, dots)
        for changed in (
            {"layer_remat_policy": "full"},
            {"layer_remat_policy": "unknown"},
            {"layer_remat_policy": None},
            {"remat": False},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate(dots, dots | changed)
        with self.assertRaises(ValueError):
            validate(current, dots)

    def test_main_records_policy_and_both_jit_closures_forward_it(self):
        tree = ast.parse(TRAINER.read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        calls = [
            node
            for node in ast.walk(main)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("trainer_completion_logps", "grpo_train_step")
        ]
        self.assertEqual(len(calls), 2)
        for call in calls:
            policy = next(keyword.value for keyword in call.keywords if keyword.arg == "layer_remat_policy")
            self.assertEqual(ast.unparse(policy), "args.layer_remat_policy")
        run = next(
            node.value
            for node in main.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "run_config" for target in node.targets)
        )
        values = {ast.literal_eval(key): value for key, value in zip(run.keys, run.values, strict=True)}
        self.assertEqual(ast.unparse(values["layer_remat_policy"]), "args.layer_remat_policy")
        self.assertEqual(ast.unparse(values["remat"]), "args.remat")


def hardcoded_forward(model, policy):
    """Independent checkpoint call on the same model body, without policy routing."""
    tree = ast.parse(inspect.getsource(model.forward_gemma4_text))
    replaced = 0

    class FixedCheckpoint(ast.NodeTransformer):
        def visit_If(self, node):
            nonlocal replaced
            if ast.unparse(node.test) == "remat_layers and layer_remat_policy == 'dots_saveable'":
                replaced += 1
                call = (
                    "jax.checkpoint(run_layer)"
                    if policy == "full"
                    else ("jax.checkpoint(run_layer, prevent_cse=True, policy=jax.checkpoint_policies.dots_saveable)")
                )
                return ast.parse(f"layer_fn = {call} if remat_layers else run_layer").body[0]
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(FixedCheckpoint().visit(tree))
    if replaced != 1:
        raise AssertionError("exactly one layer checkpoint routing site required")
    namespace = dict(vars(model))
    exec(compile(tree, "hardcoded_layer_remat_oracle.py", "exec"), namespace)
    return namespace["forward_gemma4_text"]


@unittest.skipUnless(os.environ.get("JAX_PLATFORMS") == "cpu", "explicit CPU graph/Adam control")
class LayerRematGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jnp
        import numpy as np

        from gemma4_posttrain_jax import losses, model

        if jax.default_backend() != "cpu":
            raise RuntimeError("CPU-only policy bridge")
        jax.config.update("jax_default_matmul_precision", "highest")
        # Reuse the established tiny model containing PLE and shared-KV layers.
        spec = importlib.util.spec_from_file_location("layer_remat_fixtures", ROOT / "tests/conftest.py")
        fixtures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixtures)
        hf_model = fixtures.build_hf_model(
            fixtures.TINY_A, seed=7, weight_std=0.03, norm_std=0.05, layer_scalar_min=0.8
        )
        config = model.config_from_hf(fixtures.TINY_A)
        params = fixtures.convert_gemma4_text_params(hf_model.state_dict().__getitem__, config)
        cls.jax, cls.jnp, cls.np, cls.losses, cls.model = jax, jnp, np, losses, model
        cls.params, cls.config = params, config
        cls.ids = jnp.asarray([[0, 2, 7], [2, 8, 3], [0, 2, 7], [2, 8, 3]], jnp.int32)
        cls.completions = jnp.asarray([[4, 5, 1], [5, 1, 0], [6, 7, 1], [7, 1, 0]], jnp.int32)
        cls.tokens = (cls.ids, cls.ids != 0, cls.completions, cls.completions != 0)
        cls.options = dict(
            config=config,
            compute_dtype=jnp.bfloat16,
            vocab_chunk=17,
            sequence_chunk=5,
            microbatch_size=2,
            remat_layers=True,
        )

    def equal_tree(self, left, right):
        self.assertEqual(self.jax.tree.structure(left), self.jax.tree.structure(right))
        for actual, expected in zip(self.jax.tree.leaves(left), self.jax.tree.leaves(right), strict=True):
            self.np.testing.assert_array_equal(self.np.asarray(actual), self.np.asarray(expected))

    def graph(self, function, *args):
        closed = self.jax.make_jaxpr(function)(*args)
        # Text includes nested remat/scan jaxprs, dtypes, policies and CSE settings;
        # constants are compared separately rather than trusting their printed shape.
        return str(closed), closed.consts

    def test_same_policy_primal_ad_microbatch_and_full_adam_match_hardcoded_oracle(self):
        jax, jnp, losses = self.jax, self.jnp, self.losses
        optimizer, trainable = losses.make_optimizer(self.params, learning_rate=1e-6, freeze_embeddings=False)
        state = losses.init_train_state(self.params, optimizer)
        old = jnp.zeros(self.completions.shape, jnp.float32)
        advantages = jnp.asarray([1.0, -1.0, 1.0, -1.0], jnp.float32)

        def functions(policy):
            def logps(params):
                return losses.trainer_completion_logps(params, *self.tokens, layer_remat_policy=policy, **self.options)

            def scalar(params):
                return jnp.sum(logps(params))

            def update(current, capture):
                return losses.grpo_train_step(
                    current,
                    *self.tokens,
                    advantages,
                    old,
                    None,
                    optimizer=optimizer,
                    trainable_mask=trainable,
                    use_current_policy_as_old=capture,
                    behavior_logps=old,
                    sampler_is_cap=2.0,
                    layer_remat_policy=policy,
                    **self.options,
                )

            return logps, jax.value_and_grad(scalar), update

        for policy in ("full", "dots_saveable"):
            with self.subTest(policy=policy):
                candidate = functions(policy)
                arguments = ((self.params,), (self.params,), (state, jnp.asarray(True)))
                candidate_graphs = [self.graph(fn, *args) for fn, args in zip(candidate, arguments, strict=True)]
                candidate_outputs = [jax.jit(fn)(*args) for fn, args in zip(candidate, arguments, strict=True)]
                oracle = hardcoded_forward(self.model, policy)
                with mock.patch.object(losses, "forward_gemma4_text", oracle):
                    reference = functions(policy)
                    for index, (fn, args) in enumerate(zip(reference, arguments, strict=True)):
                        graph, constants = self.graph(fn, *args)
                        self.assertEqual(candidate_graphs[index][0], graph)
                        self.equal_tree(candidate_graphs[index][1], constants)
                        self.equal_tree(candidate_outputs[index], jax.jit(fn)(*args))

    def test_disabled_remat_keeps_original_behavior_and_invalid_policy_is_rejected(self):
        options = self.options | {"remat_layers": False}
        full = self.losses.trainer_completion_logps(self.params, *self.tokens, **options)
        dots = self.losses.trainer_completion_logps(
            self.params, *self.tokens, layer_remat_policy="dots_saveable", **options
        )
        self.equal_tree(full, dots)
        with self.assertRaises(ValueError):
            self.losses.trainer_completion_logps(self.params, *self.tokens, layer_remat_policy="typo", **options)


if __name__ == "__main__":
    unittest.main()
