import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from stable_worldmodel.solver import CEMSolver
from stable_worldmodel.policy import PlanConfig

from cem_trace import TracedCEMSolver
from on_policy import SELECTED_PLAN_SCHEMA_VERSION, read_versioned_npz


class DummyCostModel:
    def get_cost(self, info_dict, action_candidates):
        batch, samples, horizon, _ = action_candidates.shape
        latent = action_candidates.cumsum(dim=2)[..., :1]
        info_dict["predicted_emb"] = latent
        info_dict["goal_emb"] = torch.zeros(
            batch, horizon, 1, device=action_candidates.device
        )
        return action_candidates.square().sum(dim=(2, 3))


class TracedCEMSolverTest(unittest.TestCase):
    def setUp(self):
        self.action_space = Box(-1.0, 1.0, shape=(1, 2), dtype=np.float32)
        self.config = PlanConfig(horizon=3, receding_horizon=1, action_block=1)
        self.info = {"pixels": torch.zeros(2, 1, 1)}

    def test_trace_preserves_reference_actions_and_records_every_iteration(self):
        reference = CEMSolver(
            model=DummyCostModel(), batch_size=1, num_samples=8, n_steps=3,
            topk=2, device="cpu", seed=7,
        )
        reference.configure(action_space=self.action_space, n_envs=2, config=self.config)

        with tempfile.TemporaryDirectory() as directory:
            traced = TracedCEMSolver(
                model=DummyCostModel(), batch_size=1, num_samples=8, n_steps=3,
                topk=2, device="cpu", seed=7, trace_dir=directory,
            )
            traced.configure(action_space=self.action_space, n_envs=2, config=self.config)
            reference_outputs = reference.solve(self.info.copy())
            traced_outputs = traced.solve(self.info.copy())

            torch.testing.assert_close(
                reference_outputs["actions"], traced_outputs["actions"]
            )
            np.testing.assert_allclose(reference_outputs["costs"], traced_outputs["costs"])

            trace_path = Path(traced_outputs["trace_path"])
            metadata = json.loads(trace_path.with_suffix(".json").read_text())
            with np.load(trace_path) as trace:
                self.assertEqual(trace["candidates"].shape, (3, 2, 8, 3, 2))
                self.assertEqual(trace["costs"].shape, (3, 2, 8))
                self.assertEqual(trace["elite_indices"].shape, (3, 2, 2))
                self.assertEqual(trace["predicted_emb"].shape, (3, 2, 8, 3, 1))
                self.assertEqual(trace["goal_emb"].shape, (3, 2, 3, 1))
                self.assertTrue(np.all(trace["elite_indices"] < 8))
                self.assertTrue(np.all(trace["elite_indices"] >= 0))
                for iteration in range(3):
                    expected_indices = np.argsort(trace["costs"][iteration], axis=1)[:, :2]
                    np.testing.assert_array_equal(
                        trace["elite_indices"][iteration], expected_indices
                    )
                    selected = trace["candidates"][iteration][
                        np.arange(2)[:, None], expected_indices
                    ]
                    np.testing.assert_allclose(
                        trace["mean_after"][iteration], selected.mean(axis=1)
                    )
                    np.testing.assert_allclose(
                        trace["std_after"][iteration], selected.std(axis=1, ddof=1)
                    )
            self.assertEqual(metadata["schema_version"], 1)
            self.assertEqual(metadata["cem_iterations"], 3)
            self.assertEqual(metadata["environment_batch_slices"], [[0, 1], [1, 2]])
            timings = metadata["cem_iteration_seconds_per_batch"]
            self.assertEqual(len(timings), 2)
            self.assertTrue(all(len(batch) == 3 for batch in timings))
            self.assertTrue(all(value >= 0.0 for batch in timings for value in batch))
            self.assertIn("CUDA is synchronized", metadata["cem_timing_semantics"])

            # The first action in every returned plan is reshaped directly into
            # the environment action space by WorldModelPolicy.
            for action in traced_outputs["actions"][:, 0]:
                self.assertTrue(
                    self.action_space.contains(action.numpy().reshape(1, 2).astype(np.float32))
                )

    def test_selected_plan_is_final_mean_and_does_not_change_cem(self):
        reference = CEMSolver(
            model=DummyCostModel(), batch_size=1, num_samples=8, n_steps=3,
            topk=2, device="cpu", seed=17,
        )
        reference.configure(action_space=self.action_space, n_envs=2, config=self.config)
        with tempfile.TemporaryDirectory() as directory:
            traced = TracedCEMSolver(
                model=DummyCostModel(), batch_size=1, num_samples=8, n_steps=3,
                topk=2, device="cpu", seed=17, trace_dir=directory,
                trace_enabled=False, selected_plan_enabled=True,
            )
            traced.configure(action_space=self.action_space, n_envs=2, config=self.config)
            expected = reference.solve(self.info.copy())
            actual = traced.solve(self.info.copy())
            torch.testing.assert_close(expected["actions"], actual["actions"])
            arrays, metadata = read_versioned_npz(
                Path(actual["selected_plan_path"]), SELECTED_PLAN_SCHEMA_VERSION
            )
            np.testing.assert_allclose(arrays["normalized_actions"], actual["actions"].numpy())
            self.assertEqual(arrays["predicted_emb"].shape, (2, 3, 1))
            self.assertEqual(metadata["model_rollouts_cem"], 24)
            self.assertEqual(metadata["model_rollouts_final_plan_inference"], 1)


if __name__ == "__main__":
    unittest.main()
