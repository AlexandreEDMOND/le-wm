import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from train_visual_decoder import (  # noqa: E402
    VisualDecoder,
    make_episode_split,
    select_diverse_episodes,
)
from train_structured_decoder import (  # noqa: E402
    StructuredStateDecoder,
    decode_state,
    encode_state_target,
)
from train_transformer_decoder import TransformerVisualDecoder  # noqa: E402
from evaluate_decoder_rollouts import pack_action_blocks, rollout_indices  # noqa: E402
from evaluate_rollout_generalization import (  # noqa: E402
    transition_label,
    uniform_episode_starts,
)
from run_generalization_control import select_risk_stratified_subset  # noqa: E402


class VisualDecoderTest(unittest.TestCase):
    def test_decoder_produces_bounded_224_rgb_image(self):
        decoder = VisualDecoder(latent_dim=192, base_channels=32)
        output = decoder(torch.randn(2, 192)).detach()
        self.assertEqual(output.shape, (2, 3, 224, 224))
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_episode_splits_are_disjoint(self):
        config = {
            "train_episodes": 10,
            "validation_episodes": 4,
            "test_episodes": 5,
        }
        split = make_episode_split(30, config, seed=7)
        train = set(split.train_episodes)
        validation = set(split.validation_episodes)
        test = set(split.test_episodes)
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)

    def test_diverse_episode_selection_is_deterministic(self):
        candidates = np.arange(5)
        states = np.asarray(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.5],
            ]
        )
        first = select_diverse_episodes(candidates, states, 4)
        second = select_diverse_episodes(candidates, states, 4)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first)), 4)

    def test_structured_decoder_encodes_valid_state(self):
        decoder = StructuredStateDecoder(latent_dim=192, hidden_dim=32, depth=1)
        output = decoder(torch.randn(3, 192))
        state = decode_state(output)
        self.assertEqual(state.shape, (3, 7))
        self.assertTrue(torch.all(state[:, :4] >= 0))
        self.assertTrue(torch.all(state[:, :4] <= 512))
        self.assertTrue(torch.all(state[:, 4] >= 0))
        self.assertTrue(torch.all(state[:, 4] < 2 * torch.pi))

    def test_state_target_handles_periodic_angle(self):
        states = torch.tensor(
            [
                [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0],
                [10.0, 20.0, 30.0, 40.0, 2 * torch.pi, 0.0, 0.0],
            ]
        )
        targets = encode_state_target(states)
        torch.testing.assert_close(targets[0, 4:], targets[1, 4:], atol=1e-6, rtol=0)

    def test_transformer_decoder_produces_expected_patch_grid(self):
        decoder = TransformerVisualDecoder(
            latent_dim=192,
            hidden_dim=32,
            image_size=224,
            patch_size=16,
            depth=1,
            heads=4,
            mlp_ratio=2,
            dropout=0.0,
        )
        output = decoder(torch.randn(2, 192)).detach()
        self.assertEqual(decoder.num_queries, 196)
        self.assertEqual(output.shape, (2, 3, 224, 224))
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_rollout_indices_align_frames_and_actions(self):
        frames, actions = rollout_indices(local_start=7, action_blocks=7, block_size=5)
        self.assertEqual(frames.tolist(), [7, 12, 17, 22, 27, 32, 37, 42])
        self.assertEqual(actions.tolist(), list(range(7, 42)))
        self.assertEqual(int(actions[-1]) + 1, int(frames[-1]))

    def test_pack_action_blocks_uses_training_layout(self):
        actions = np.arange(30, dtype=np.float32).reshape(15, 2)
        packed = pack_action_blocks(
            actions,
            mean=np.zeros(2, dtype=np.float32),
            std=np.ones(2, dtype=np.float32),
            block_size=5,
        )
        self.assertEqual(packed.shape, (3, 10))
        np.testing.assert_array_equal(packed[1], actions[5:10].reshape(-1))

    def test_transition_categories_use_physical_precedence(self):
        self.assertEqual(transition_label(False, 0.0, 0.0), "free_motion")
        self.assertEqual(transition_label(True, 0.0, 0.0), "contact_no_motion")
        self.assertEqual(transition_label(True, 2.0, 0.0), "effective_push")
        self.assertEqual(transition_label(False, 0.0, 1.0), "effective_push")

    def test_uniform_starts_are_deterministic_and_valid(self):
        lengths = np.full(6, 80)
        first = uniform_episode_starts([1, 3, 5], lengths, seed=11)
        second = uniform_episode_starts([1, 3, 5], lengths, seed=11)
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= start <= 44 for start in first.values()))

    def test_control_subset_covers_full_risk_range(self):
        rows = [
            {"episode": index, "terminal_latent_mse": float(index)}
            for index in range(128)
        ]
        selected = select_risk_stratified_subset(rows, 24)
        risks = [row["terminal_latent_mse"] for row in selected]
        self.assertEqual(len(risks), 24)
        self.assertEqual(risks[0], 0.0)
        self.assertEqual(risks[-1], 127.0)
        self.assertEqual(risks, sorted(risks))


if __name__ == "__main__":
    unittest.main()
