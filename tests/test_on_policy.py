import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from on_policy import (
    EXECUTION_SCHEMA_VERSION,
    block_end_steps,
    circular_error_radians,
    decision_schedule,
    executed_prediction_blocks,
    factual_prediction_rows,
    normalized_plan_to_blocks,
    read_versioned_npz,
    write_npz_with_metadata,
)
from run_generalization_control import select_risk_stratified_subset


class OnPolicyContractTest(unittest.TestCase):
    def test_frames_align_with_five_elementary_actions(self):
        np.testing.assert_array_equal(block_end_steps(0, 5, 5), [5, 10, 15, 20, 25])
        np.testing.assert_array_equal(block_end_steps(17, 5, 5), [22, 27, 32, 37, 42])

    def test_replanning_schedule_for_both_conditions(self):
        self.assertEqual(decision_schedule(50, 5, 5), [0, 25])
        self.assertEqual(decision_schedule(50, 1, 5), list(range(0, 50, 5)))
        np.testing.assert_array_equal(executed_prediction_blocks(5, 5), [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(executed_prediction_blocks(1, 5), [0])

    def test_normalized_blocks_preserve_elementary_action_order(self):
        normalized = np.arange(20, dtype=np.float32).reshape(2, 10)
        blocks = normalized_plan_to_blocks(normalized, action_block=5, action_dim=2)
        self.assertEqual(blocks.shape, (2, 5, 2))
        np.testing.assert_array_equal(blocks[0], normalized[0].reshape(5, 2))
        # StandardScaler inverse-transform is elementwise; it must not reorder
        # a five-action model block when it becomes PushT actions.
        mean, scale = np.array([4.0, -3.0]), np.array([2.0, 5.0])
        physical = blocks * scale + mean
        np.testing.assert_allclose((physical - mean) / scale, blocks)

    def test_schema_round_trip_and_circular_angles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.npz"
            write_npz_with_metadata(
                path,
                {"states": np.arange(6, dtype=np.float32).reshape(1, 2, 3)},
                {"schema_version": EXECUTION_SCHEMA_VERSION},
            )
            arrays, metadata = read_versioned_npz(path, EXECUTION_SCHEMA_VERSION)
            self.assertEqual(metadata["schema_version"], 1)
            np.testing.assert_array_equal(arrays["states"], np.arange(6).reshape(1, 2, 3))
        error = circular_error_radians(
            np.array([0.01, np.pi]), np.array([2 * np.pi - 0.01, 0.0])
        )
        np.testing.assert_allclose(error, [0.02, np.pi])

    def test_abandoned_branches_are_excluded(self):
        rows = [
            {"decision": 0, "latent_block": 0, "branch_executed": True},
            {"decision": 0, "latent_block": 1, "branch_executed": False},
            {"decision": 1, "latent_block": 0, "branch_executed": True},
        ]
        factual = factual_prediction_rows(rows)
        self.assertEqual([(row["decision"], row["latent_block"]) for row in factual], [(0, 0), (1, 0)])

    def test_stratified_twenty_four_case_selection_is_deterministic(self):
        rows = [{"episode": i, "terminal_latent_mse": float(i)} for i in range(128)]
        first = select_risk_stratified_subset(rows, 24)
        second = select_risk_stratified_subset(rows, 24)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)
        self.assertEqual(first[0]["episode"], 0)
        self.assertEqual(first[-1]["episode"], 127)


if __name__ == "__main__":
    unittest.main()
