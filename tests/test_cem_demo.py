"""Tests of the reproducible end-to-end CEM demo contract."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "le-wm"))

from cem_demo import (  # noqa: E402
    ACTION_BLOCK,
    BUDGET_ACTIONS,
    CANDIDATE_STEP,
    COMPACT_TRACE_SCHEMA_VERSION,
    DEMO_CASES,
    DEMO_DIR_NAME,
    ELITE_COUNT,
    EXPECTED_DECISION_OFFSETS,
    HORIZON,
    ITERATIONS,
    MAX_KEPT_CANDIDATES,
    ON_POLICY_DIR_NAME,
    POPULATION,
    assert_portable,
    build_compact_trace,
    expected_decision_offsets,
    git_provenance,
    keep_candidate_indices,
    plan_matches_executed,
    portable_path,
    sanitize_value,
    sha256_file,
    validate_compact_trace,
    write_compact_trace,
)
from postprocess_cem_demo import load_demo_inputs  # noqa: E402


def synthetic_trace(latent_dim: int = 4, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    iterations, environments, population = ITERATIONS, 2, POPULATION
    candidates = rng.normal(size=(iterations, environments, population, HORIZON, ACTION_BLOCK * 2)).astype(np.float32)
    costs = rng.uniform(0.0, 2.0, size=(iterations, environments, population)).astype(np.float32)
    elite_indices = np.argsort(costs, axis=2)[:, :, :ELITE_COUNT].astype(np.int64)
    elite_costs = np.take_along_axis(costs, elite_indices, axis=2)
    mean_before = rng.normal(size=(iterations, environments, HORIZON, ACTION_BLOCK * 2)).astype(np.float32)
    std_before = rng.uniform(0.2, 1.0, size=(iterations, environments, HORIZON, ACTION_BLOCK * 2)).astype(np.float32)
    mean_after = rng.normal(size=(iterations, environments, HORIZON, ACTION_BLOCK * 2)).astype(np.float32)
    std_after = rng.uniform(0.01, 0.8, size=(iterations, environments, HORIZON, ACTION_BLOCK * 2)).astype(np.float32)
    predicted_emb = rng.normal(size=(iterations, environments, population, 6, latent_dim)).astype(np.float32)
    goal_emb = rng.normal(size=(iterations, environments, 1, latent_dim)).astype(np.float32)
    return {
        "candidates": candidates,
        "costs": costs,
        "elite_indices": elite_indices,
        "elite_costs": elite_costs,
        "mean_before": mean_before,
        "std_before": std_before,
        "mean_after": mean_after,
        "std_after": std_after,
        "predicted_emb": predicted_emb,
        "goal_emb": goal_emb,
    }


def synthetic_plan(environment: int, latent_dim: int = 4, seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "normalized_actions": rng.normal(size=(2, HORIZON, ACTION_BLOCK * 2)).astype(np.float32),
        "predicted_emb": rng.normal(size=(2, 6, latent_dim)).astype(np.float32),
        "goal_emb": rng.normal(size=(2, latent_dim)).astype(np.float32),
        "final_cost": rng.uniform(size=(2,)).astype(np.float32),
    }


def compact_args(trace: dict[str, np.ndarray], environment: int = 0) -> dict:
    plan = synthetic_plan(environment)
    return dict(
        decision_index=0,
        environment_index=environment,
        episode=DEMO_CASES[0][0],
        start_step=DEMO_CASES[0][1],
        success=True,
        trace=trace,
        plan=plan,
        real_latents=np.zeros((6, 4), dtype=np.float32),
        executed_action_indices=np.arange(BUDGET_ACTIONS, dtype=np.int64),
        executed_actions_normalized=np.zeros((BUDGET_ACTIONS, 2), dtype=np.float32),
        executed_actions_postprocessed=np.zeros((BUDGET_ACTIONS, 2), dtype=np.float32),
        decision_action_offsets=EXPECTED_DECISION_OFFSETS,
        seed=42,
        checkpoint_sha256="a" * 64,
        lab_commit="b" * 40,
        lewm_commit="c" * 40,
    )


def with_block_metrics(metadata: dict) -> dict:
    """Attach the post-processing block metrics required by the schema."""
    metadata = dict(metadata)
    metadata["block_metrics"] = {
        "factual_blocks": [1, 2, 3, 4, 5],
        "latent_mse": [0.01] * 5,
        "block_position_error_px": [1.0] * 5,
        "block_angle_error_deg": [0.5] * 5,
        "decoder_ceiling_block_position_error_px": [0.5] * 5,
        "decoder_ceiling_block_angle_error_deg": [0.2] * 5,
        "comparison_note": "synthetic test values",
    }
    return metadata


class CompactTraceContractTest(unittest.TestCase):
    def test_schema_round_trip_and_reading(self):
        trace = synthetic_trace()
        arrays, metadata = build_compact_trace(**compact_args(trace))
        metadata = with_block_metrics(metadata)
        with tempfile.TemporaryDirectory() as directory:
            path = write_compact_trace(Path(directory) / "compact.npz", arrays, metadata)
            read_arrays, read_metadata = validate_compact_trace(
                path, COMPACT_TRACE_SCHEMA_VERSION
            )
            self.assertEqual(read_metadata["schema_version"], COMPACT_TRACE_SCHEMA_VERSION)
            self.assertEqual(read_metadata["episode"], DEMO_CASES[0][0])
            for key in arrays:
                np.testing.assert_array_equal(read_arrays[key], arrays[key])

    def test_deterministic_candidate_selection(self):
        rng = np.random.default_rng(1)
        elite = rng.integers(0, POPULATION, size=(ITERATIONS, ELITE_COUNT))
        first = keep_candidate_indices(elite, POPULATION, CANDIDATE_STEP)
        second = keep_candidate_indices(elite, POPULATION, CANDIDATE_STEP)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        systematic = set(range(0, POPULATION, CANDIDATE_STEP))
        for iteration in range(ITERATIONS):
            count = int(first[1][iteration])
            kept = first[0][iteration, :count]
            self.assertEqual(len(set(kept.tolist())), count)
            self.assertTrue(systematic.issubset(set(kept.tolist())))
            self.assertTrue(set(elite[iteration].tolist()).issubset(set(kept.tolist())))
            self.assertEqual(count, len(systematic | set(elite[iteration].tolist())))
            self.assertTrue(np.all(first[0][iteration, count:] == -1))

    def test_elites_preserved_in_compact_trace(self):
        trace = synthetic_trace(seed=11)
        arrays, _ = build_compact_trace(**compact_args(trace, environment=1))
        for iteration in range(ITERATIONS):
            elites = trace["elite_indices"][iteration, 1]
            np.testing.assert_allclose(
                arrays["elite_actions"][iteration],
                trace["candidates"][iteration, 1, elites],
            )
            np.testing.assert_allclose(
                arrays["elite_costs"][iteration],
                trace["elite_costs"][iteration, 1],
            )
            np.testing.assert_allclose(
                arrays["elite_terminal_latents"][iteration],
                trace["predicted_emb"][iteration, 1, elites, -1],
            )

    def test_distribution_stats_match_raw_trace(self):
        trace = synthetic_trace(seed=5)
        arrays, _ = build_compact_trace(**compact_args(trace))
        costs = trace["costs"][:, 0]
        np.testing.assert_allclose(arrays["cost_stats_min"], costs.min(axis=1), rtol=1e-5)
        np.testing.assert_allclose(arrays["cost_stats_median"], np.median(costs, axis=1), rtol=1e-5)
        np.testing.assert_allclose(arrays["cost_stats_mean"], costs.mean(axis=1), rtol=1e-5)
        np.testing.assert_allclose(arrays["cost_stats_p90"], np.quantile(costs, 0.90, axis=1), rtol=1e-5)
        np.testing.assert_allclose(arrays["cost_stats_p95"], np.quantile(costs, 0.95, axis=1), rtol=1e-5)
        np.testing.assert_allclose(arrays["mean_before"], trace["mean_before"][:, 0])
        np.testing.assert_allclose(arrays["mean_after"], trace["mean_after"][:, 0])

    def test_incomplete_compact_trace_is_rejected(self):
        arrays, metadata = build_compact_trace(**compact_args(synthetic_trace()))
        metadata = with_block_metrics(metadata)
        del arrays["goal_latent"]
        with tempfile.TemporaryDirectory() as directory:
            path = write_compact_trace(Path(directory) / "incomplete.npz", arrays, metadata)
            with self.assertRaises(ValueError):
                validate_compact_trace(path, COMPACT_TRACE_SCHEMA_VERSION)
        arrays, metadata = build_compact_trace(**compact_args(synthetic_trace()))
        incomplete_metadata = metadata.copy()
        incomplete_metadata.pop("block_metrics", None)
        with tempfile.TemporaryDirectory() as directory:
            path = write_compact_trace(Path(directory) / "no_metrics.npz", arrays, incomplete_metadata)
            with self.assertRaises(ValueError):
                validate_compact_trace(path, COMPACT_TRACE_SCHEMA_VERSION)

    def test_missing_raw_decision_trace_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            raw_root = Path(directory)
            (raw_root / "raw").mkdir(parents=True)
            (raw_root / "traces").mkdir()
            arrays = {
                "observations": np.zeros((2, BUDGET_ACTIONS + 1, 8, 8, 3), dtype=np.uint8),
                "states": np.zeros((2, BUDGET_ACTIONS + 1, 7)),
                "actions_postprocessed": np.zeros((2, BUDGET_ACTIONS, 2)),
                "actions_normalized": np.zeros((2, BUDGET_ACTIONS, 2)),
                "decision_index_per_action": np.broadcast_to(
                    np.repeat([0, 1], [25, 25])[None, :], (2, BUDGET_ACTIONS)
                ),
                "episode_ids": np.asarray([episode for episode, _ in DEMO_CASES], dtype=np.int64),
                "start_steps": np.asarray([start for _, start in DEMO_CASES], dtype=np.int64),
            }
            execution_metadata = {
                "schema_version": 1,
                "checkpoint_sha256": "a" * 64,
                "cem_seed": 42,
                "selected_plan_files": {"0": "plans/missing.npz", "1": "plans/missing.npz"},
                "evaluation_results": {"episode_successes": [True, False]},
                "planning_times_seconds_per_batch_mpc_call": [1.0, 1.0],
            }
            (raw_root / "raw" / "execution.json").write_text(json.dumps(execution_metadata))
            with open(raw_root / "raw" / "execution.npz", "wb") as handle:
                np.savez_compressed(handle, **arrays)
            with self.assertRaises(FileNotFoundError):
                load_demo_inputs(raw_root)

    def test_plan_matches_executed_exact(self):
        plan = np.arange(50, dtype=np.float64).reshape(5, 10)
        executed = plan.reshape(-1, 2)
        self.assertTrue(plan_matches_executed(plan, executed, ACTION_BLOCK, 2))
        corrupted = executed.copy()
        corrupted[3, 1] += 1e-3
        self.assertFalse(plan_matches_executed(plan, corrupted, ACTION_BLOCK, 2))
        with self.assertRaises(ValueError):
            plan_matches_executed(plan, executed[:7], ACTION_BLOCK, 2)

    def test_decision_offsets_zero_and_twenty_five(self):
        schedule = np.repeat([0, 1], [25, 25])
        self.assertEqual(expected_decision_offsets(schedule), [0, 25])
        self.assertEqual(
            expected_decision_offsets(np.repeat([0, 1, 2], [5, 20, 25])),
            [0, 5, 25],
        )
        self.assertEqual(expected_decision_offsets(np.zeros(50, dtype=np.int64)), [0])

    def test_actions_observations_frames_alignment(self):
        actions = np.zeros((BUDGET_ACTIONS, 2))
        observations = np.zeros((BUDGET_ACTIONS + 1, 8, 8, 3), dtype=np.uint8)
        self.assertEqual(len(observations), len(actions) + 1)
        schedule = np.repeat([0, 1], [25, 25])
        self.assertEqual(expected_decision_offsets(schedule), EXPECTED_DECISION_OFFSETS)
        plan = np.zeros((HORIZON, ACTION_BLOCK * 2))
        for offset in EXPECTED_DECISION_OFFSETS:
            executed = actions[offset : offset + 25]
            self.assertTrue(plan_matches_executed(plan, executed, ACTION_BLOCK, 2))


class ProvenanceAndPortabilityTest(unittest.TestCase):
    def test_dirty_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            (repo / "file.txt").write_text("content")
            subprocess.run(["git", "-C", str(repo), "add", "file.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
            clean = git_provenance(repo, repo, strict=False)
            self.assertTrue(clean["lab_clean"])
            (repo / "file.txt").write_text("modified")
            with self.assertRaises(RuntimeError):
                git_provenance(repo, repo, strict=False)
            with self.assertRaises(RuntimeError):
                git_provenance(repo, repo, strict=True)
            (repo / "file.txt").write_text("content")
            (repo / "untracked.txt").write_text("new")
            self.assertEqual(git_provenance(repo, repo, strict=False)["lab_clean"], True)
            with self.assertRaises(RuntimeError):
                git_provenance(repo, repo, strict=True)

    def test_non_git_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                git_provenance(Path(directory), Path(directory), strict=False)

    def test_portable_paths_and_sanitization(self):
        stable = Path("/home/fakeuser/stablewm")
        inside = stable / "pusht" / "demo"
        self.assertEqual(portable_path(inside, stable), "$STABLEWM_HOME/pusht/demo")
        config = {"solver": {"trace_dir": str(inside)}, "list": [str(stable)]}
        sanitized = sanitize_value(config, stable)
        self.assertEqual(sanitized["solver"]["trace_dir"], "$STABLEWM_HOME/pusht/demo")
        assert_portable(sanitized, "test")
        with self.assertRaises(ValueError):
            assert_portable(config, "test")

    def test_sha256_recalculation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blob.bin"
            content = bytes(range(256)) * 7
            path.write_bytes(content)
            import hashlib

            expected = hashlib.sha256(content).hexdigest()
            self.assertEqual(sha256_file(path), expected)

    def test_demo_never_overwrites_on_policy_directories(self):
        self.assertNotEqual(DEMO_DIR_NAME, ON_POLICY_DIR_NAME)
        script = (ROOT / "scripts" / "run_reproducible_cem_demo.sh").read_text()
        self.assertIn(DEMO_DIR_NAME, script)
        for path in (
            '"solver.trace_dir=$DEMO_ROOT/traces"',
            '"solver.selected_plan_dir=$DEMO_ROOT/plans"',
            '"on_policy_artifact_dir=$DEMO_ROOT/raw"',
        ):
            self.assertIn(path, script)
        self.assertNotIn("$STABLEWM_HOME/pusht/on_policy_cem", script)

    def test_deterministic_post_processing(self):
        trace = synthetic_trace(seed=21)
        args = compact_args(trace, environment=1)
        first_arrays, first_metadata = build_compact_trace(**args)
        second_arrays, second_metadata = build_compact_trace(**args)
        for key in first_arrays:
            np.testing.assert_array_equal(first_arrays[key], second_arrays[key])
        self.assertEqual(first_metadata, second_metadata)
        with tempfile.TemporaryDirectory() as directory:
            first_path = write_compact_trace(Path(directory) / "first.npz", first_arrays, first_metadata)
            second_path = write_compact_trace(Path(directory) / "second.npz", second_arrays, second_metadata)
            self.assertEqual(sha256_file(first_path), sha256_file(second_path))
            self.assertEqual(
                sha256_file(first_path.with_suffix(".json")),
                sha256_file(second_path.with_suffix(".json")),
            )

    def test_compact_trace_size_limits(self):
        trace = synthetic_trace(latent_dim=192, seed=9)
        arrays, metadata = build_compact_trace(**compact_args(trace))
        with tempfile.TemporaryDirectory() as directory:
            path = write_compact_trace(Path(directory) / "full.npz", arrays, metadata)
            self.assertLess(path.stat().st_size, 10 * 1024 * 1024)
            self.assertLessEqual(
                arrays["kept_candidate_indices"].shape[1], MAX_KEPT_CANDIDATES
            )


if __name__ == "__main__":
    unittest.main()
