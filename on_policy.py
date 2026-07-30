"""Compact, versioned utilities for the on-policy CEM error experiment.

The functions in this module deliberately contain no environment or model
side-effects.  They define the temporal contract shared by the evaluator, the
post-processing script and the unit tests: one latent transition represents one
block of ``action_block`` elementary PushT actions.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SELECTED_PLAN_SCHEMA_VERSION = 1
EXECUTION_SCHEMA_VERSION = 1


def circular_error_radians(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the shortest absolute angular difference in radians."""
    difference = np.abs(np.asarray(prediction) - np.asarray(target)) % (2 * np.pi)
    return np.minimum(difference, 2 * np.pi - difference)


def block_end_steps(start_step: int, blocks: int, action_block: int) -> np.ndarray:
    """Environment-frame indices after each latent/action block."""
    if start_step < 0 or blocks < 1 or action_block < 1:
        raise ValueError("start_step, blocks and action_block must be positive")
    return start_step + np.arange(1, blocks + 1, dtype=np.int64) * action_block


def executed_prediction_blocks(receding_horizon: int, horizon: int) -> np.ndarray:
    """Indices of predictions that have a matching future execution.

    With ``receding_horizon=1``, only the first block of a plan is factual. The
    remaining four branches are deliberately excluded rather than silently
    compared to a trajectory that later uses a different replan.
    """
    if not 1 <= receding_horizon <= horizon:
        raise ValueError("receding_horizon must be between one and horizon")
    return np.arange(receding_horizon, dtype=np.int64)


def normalized_plan_to_blocks(plan: np.ndarray, action_block: int, action_dim: int) -> np.ndarray:
    """Reshape flattened model actions to ``(latent_block, elementary, dim)``."""
    plan = np.asarray(plan)
    if plan.ndim != 2 or plan.shape[1] != action_block * action_dim:
        raise ValueError(
            "Expected plan shaped (horizon, action_block * action_dim), got "
            f"{plan.shape}"
        )
    return plan.reshape(plan.shape[0], action_block, action_dim)


def write_npz_with_metadata(
    path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]
) -> None:
    """Atomically persist a compact NPZ and a readable versioned sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=".npz", prefix=f".{path.stem}.", dir=path.parent,
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        np.savez_compressed(handle, **arrays)
    os.replace(temporary_path, path)
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


def read_versioned_npz(path: Path, expected_schema_version: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read an NPZ/JSON pair and reject incompatible schema versions."""
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("schema_version") != expected_schema_version:
        raise ValueError(
            f"Expected schema {expected_schema_version}, got "
            f"{metadata.get('schema_version')} in {path}"
        )
    with np.load(path) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    return arrays, metadata


def decision_schedule(total_actions: int, receding_horizon: int, action_block: int) -> list[int]:
    """Return the elementary environment steps at which MPC replans."""
    stride = receding_horizon * action_block
    if total_actions < 1 or stride < 1:
        raise ValueError("total_actions and schedule stride must be positive")
    return list(range(0, total_actions, stride))


def factual_prediction_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only predictions whose action branch was actually executed."""
    return [row for row in rows if bool(row.get("branch_executed", False))]
