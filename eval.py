import os
import json
import subprocess
import hashlib

os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

from on_policy import EXECUTION_SCHEMA_VERSION, write_npz_with_metadata


def git_version(path: Path) -> str:
    """Return the commit plus a dirty marker for reproducible evaluation logs."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        is_dirty = subprocess.run(
            ["git", "-C", str(path), "diff", "--quiet"], check=False
        ).returncode != 0
        return f"{commit}{'-dirty' if is_dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def git_commit(path: Path) -> str:
    """Return a clean commit SHA, failing rather than publishing dirty provenance."""
    version = git_version(path)
    if version == "unavailable" or version.endswith("-dirty"):
        raise RuntimeError(f"On-policy evaluation requires a clean Git tree: {path}")
    return version

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


def measure_solver(solver):
    """Record Phase 1 timing and terminal elite costs for each MPC decision."""
    planning_times: list[float] = []
    elite_costs: list[list[float]] = []
    solve = solver.solve

    def measured_solve(*args, **kwargs):
        start_time = time.perf_counter()
        outputs = solve(*args, **kwargs)
        planning_times.append(time.perf_counter() - start_time)
        elite_costs.append([float(cost) for cost in outputs["costs"]])
        return outputs

    solver.solve = measured_solve
    return planning_times, elite_costs


def measure_policy_actions(policy):
    """Record the range of actions actually sent to the PushT environment."""
    action_ranges: list[tuple[float, float]] = []
    get_action = policy.get_action

    def measured_get_action(*args, **kwargs):
        action = get_action(*args, **kwargs)
        action_ranges.append((float(np.min(action)), float(np.max(action))))
        return action

    policy.get_action = measured_get_action
    return action_ranges


def record_control_state_errors(world):
    """Record goal errors after every environment step without changing control."""
    history = []
    step = world.step

    def recorded_step(*args, **kwargs):
        result = step(*args, **kwargs)
        state = np.asarray(world.infos["state"])[:, -1].copy()
        goal_state = np.asarray(world.infos["goal_state"])[:, -1].copy()
        position_error = np.linalg.norm(state[:, :4] - goal_state[:, :4], axis=1)
        block_position_error = np.linalg.norm(
            state[:, 2:4] - goal_state[:, 2:4], axis=1
        )
        angle_difference = np.abs(state[:, 4] - goal_state[:, 4])
        angle_error = np.minimum(
            angle_difference, 2 * np.pi - angle_difference
        )
        # PushT succeeds when both ratios are strictly below one.
        normalized_goal_error = np.maximum(
            position_error / 20.0, angle_error / (np.pi / 9)
        )
        history.append(
            {
                "position_error": position_error,
                "block_position_error": block_position_error,
                "angle_error": angle_error,
                "normalized_goal_error": normalized_goal_error,
            }
        )
        return result

    world.step = recorded_step
    return history


def record_phase2_execution(policy):
    """Link every post-processed PushT action to the CEM decision that chose it."""
    if not hasattr(policy.solver, "last_trace_path") and not hasattr(
        policy.solver, "_decision_index"
    ):
        raise TypeError("Phase 2 execution recording requires TracedCEMSolver.")

    executions = {}
    get_action = policy.get_action

    def recorded_get_action(*args, **kwargs):
        action = get_action(*args, **kwargs)
        decision_index = getattr(policy.solver, "last_trace_decision_index", None)
        trace_path = getattr(policy.solver, "last_trace_path", None)
        if decision_index is not None and trace_path is not None:
            event = executions.setdefault(
                int(decision_index),
                {
                    "trace_path": Path(trace_path),
                    "policy_step_indices": [],
                    "actions_postprocessed": [],
                },
            )
            event["policy_step_indices"].append(
                sum(len(value["policy_step_indices"]) for value in executions.values())
            )
            event["actions_postprocessed"].append(np.asarray(action).tolist())
        return action

    policy.get_action = recorded_get_action
    return executions


def write_phase2_execution_metadata(
    executions, eval_episodes, eval_start_idx, eval_budget, artifact_dir
):
    """Attach exact episode/step/action provenance to every decision trace."""
    for decision_index, event in executions.items():
        trace_path = event["trace_path"]
        metadata_path = trace_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        steps = event["policy_step_indices"]
        if not steps:
            continue
        metadata["execution"] = {
            "policy_step_indices": [int(step) for step in steps],
            "rollout_frame_index": int(steps[0]),
            "episode_ids": [int(value) for value in eval_episodes],
            "episode_start_steps": [int(value) for value in eval_start_idx],
            "episode_decision_steps": [int(value + steps[0]) for value in eval_start_idx],
            "eval_budget": int(eval_budget),
            "rollout_files": [
                str(Path(artifact_dir) / f"rollout_{index}.mp4")
                for index in range(len(eval_episodes))
            ],
            # Shape: (environment step since this MPC decision, environment, 2).
            "actions_postprocessed": event["actions_postprocessed"],
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def checkpoint_sha256(policy_name: str) -> str:
    """Hash the resolved checkpoint when it is a local file, else report unavailable."""
    candidates = [
        Path(swm.data.utils.get_cache_dir()) / f"{policy_name}_object.ckpt",
        Path(swm.data.utils.get_cache_dir()) / policy_name / "weights.pt",
    ]
    for path in candidates:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
    return "unavailable"


class OnPolicyExecutionRecorder:
    """Capture only the factual PushT trajectory and selected-plan references."""

    def __init__(self, world, policy):
        self.world = world
        self.policy = policy
        self.frames: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.actions_postprocessed: list[np.ndarray] = []
        self.actions_normalized: list[np.ndarray] = []
        self.decision_indices: list[int] = []
        self.selected_plan_files: dict[int, str] = {}
        self._current_decision_index = -1
        self._wrap()

    def _snapshot(self) -> None:
        self.frames.append(np.asarray(self.world.infos["pixels"])[:, -1].copy())
        self.states.append(np.asarray(self.world.infos["state"])[:, -1].copy())

    def _wrap(self) -> None:
        original_get_action = self.policy.get_action
        original_step = self.world.step

        def get_action(*args, **kwargs):
            action = original_get_action(*args, **kwargs)
            decision = getattr(
                self.policy.solver, "last_selected_plan_decision_index", None
            )
            selected_path = getattr(self.policy.solver, "last_selected_plan_path", None)
            if decision is not None and selected_path is not None:
                self._current_decision_index = int(decision)
                self.selected_plan_files[int(decision)] = str(selected_path)
            if self._current_decision_index < 0:
                raise RuntimeError("On-policy recorder observed an action before CEM planned")
            physical = np.asarray(action).copy()
            self.actions_postprocessed.append(physical)
            if "action" in self.policy.process:
                normalized = self.policy.process["action"].transform(
                    physical.reshape(-1, physical.shape[-1])
                ).reshape(physical.shape)
            else:
                normalized = physical.copy()
            self.actions_normalized.append(np.asarray(normalized).copy())
            self.decision_indices.append(self._current_decision_index)
            return action

        def step(*args, **kwargs):
            if not self.frames:
                self._snapshot()
            result = original_step(*args, **kwargs)
            self._snapshot()
            return result

        self.policy.get_action = get_action
        self.world.step = step

    def write(
        self,
        path: Path,
        *,
        episode_ids: np.ndarray,
        start_steps: np.ndarray,
        seeds: np.ndarray | None,
        resolved_config: dict,
        code_versions: dict[str, str],
        checkpoint_hash: str,
        evaluation_results: dict,
        planning_times_seconds: list[float],
        cem_seed: int,
    ) -> None:
        if len(self.frames) != len(self.actions_postprocessed) + 1:
            raise RuntimeError("Expected exactly one more factual frame than action")
        arrays = {
            # (environment, elementary time, ...) makes per-episode extraction cheap.
            "observations": np.stack(self.frames, axis=1),
            "states": np.stack(self.states, axis=1),
            "actions_postprocessed": np.stack(self.actions_postprocessed, axis=1),
            "actions_normalized": np.stack(self.actions_normalized, axis=1),
            "decision_index_per_action": np.broadcast_to(
                np.asarray(self.decision_indices, dtype=np.int64)[None, :],
                (len(episode_ids), len(self.decision_indices)),
            ).copy(),
            "episode_ids": np.asarray(episode_ids, dtype=np.int64),
            "start_steps": np.asarray(start_steps, dtype=np.int64),
        }
        if seeds is not None:
            arrays["seeds"] = np.asarray(seeds)
        metadata = {
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "factual_only": True,
            "observation_semantics": "raw PushT RGB observations before action 0 through after the final action",
            "action_semantics": "actions_postprocessed are exactly the arrays returned by WorldModelPolicy to PushT",
            "decision_index_semantics": "selected CEM plan responsible for each executed elementary action",
            "selected_plan_files": self.selected_plan_files,
            "resolved_config": resolved_config,
            "code_versions": code_versions,
            "checkpoint_sha256": checkpoint_hash,
            "cem_seed": int(cem_seed),
            "planning_times_seconds_per_batch_mpc_call": planning_times_seconds,
            "planning_time_units": (
                "Each value is one solver.solve wall time for the whole vectorized "
                "evaluation batch, not a per-environment time."
            ),
            "evaluation_results": {
                "episode_successes": [bool(value) for value in evaluation_results["episode_successes"]],
                "success_rate": float(evaluation_results["success_rate"]),
            },
            "array_shapes": {key: list(value.shape) for key, value in arrays.items()},
        }
        write_npz_with_metadata(path, arrays, metadata)

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        # stable-worldmodel 0.0.x exposes the checkpoint loader from
        # ``policy``; newer releases moved it to ``wm.utils``.
        if hasattr(swm.wm, "utils"):
            model = swm.wm.utils.load_pretrained(cfg.policy)
        else:
            model = swm.policy.AutoCostModel(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    artifact_dir = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    episode_column = dataset.get_col_data(col_name)
    step_column = dataset.get_col_data("step_idx")
    fixed_episodes = cfg.eval.get("fixed_episode_ids")
    fixed_starts = cfg.eval.get("fixed_start_steps")
    if fixed_episodes:
        fixed_episodes = np.asarray(fixed_episodes, dtype=np.int64)
        fixed_starts = np.asarray(fixed_starts, dtype=np.int64)
        if len(fixed_episodes) != cfg.eval.num_eval or len(fixed_starts) != cfg.eval.num_eval:
            raise ValueError(
                "fixed_episode_ids and fixed_start_steps must match eval.num_eval"
            )
        selected = []
        for episode, start in zip(fixed_episodes, fixed_starts):
            matches = np.nonzero(
                (episode_column == episode) & (step_column == start)
            )[0]
            if len(matches) != 1:
                raise ValueError(
                    f"Could not resolve exactly one row for episode={episode}, step={start}"
                )
            if start > max_start_idx_dict[episode]:
                raise ValueError(
                    f"Fixed start {start} is invalid for episode {episode}"
                )
            selected.append(int(matches[0]))
        random_episode_indices = np.sort(np.asarray(selected, dtype=np.int64))
        print("Using fixed evaluation rows:", random_episode_indices)
    else:
        # remove all lines for which the requested goal would exceed the episode
        valid_mask = step_column <= max_start_per_row
        valid_indices = np.nonzero(valid_mask)[0]
        print(valid_mask.sum(), "valid starting points found for evaluation.")

        g = np.random.default_rng(cfg.seed)
        random_episode_indices = g.choice(
            len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
        )

        # sort increasingly to avoid issues with HDF5Dataset indexing
        random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    artifact_dir.mkdir(parents=True, exist_ok=True)

    planning_times, elite_costs = (
        measure_solver(solver)
        if cfg.get("phase1_metrics", False) and policy != "random"
        else ([], [])
    )
    action_ranges = (
        measure_policy_actions(policy)
        if cfg.get("phase1_metrics", False) and policy != "random"
        else []
    )
    control_state_history = (
        record_control_state_errors(world)
        if cfg.get("phase1_metrics", False) and policy != "random"
        else []
    )
    phase2_executions = (
        record_phase2_execution(policy)
        if cfg.get("phase2_trace_metadata", False) and policy != "random"
        else {}
    )
    on_policy_recorder = (
        OnPolicyExecutionRecorder(world, policy)
        if cfg.get("on_policy_recording", False) and policy != "random"
        else None
    )

    start_time = time.time()
    metrics = world.evaluate_from_dataset(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        save_video=bool(cfg.eval.get("save_video", True)),
        video_path=artifact_dir / cfg.eval.get("video_subdir", ""),
    )
    end_time = time.time()
    if phase2_executions:
        write_phase2_execution_metadata(
            phase2_executions,
            eval_episodes,
            eval_start_idx,
            cfg.eval.eval_budget,
            artifact_dir,
        )
    if on_policy_recorder is not None:
        raw_dir = Path(cfg.on_policy_artifact_dir)
        on_policy_recorder.write(
            raw_dir / cfg.get("on_policy_artifact_filename", "execution.npz"),
            episode_ids=eval_episodes,
            start_steps=eval_start_idx,
            seeds=metrics.get("seeds"),
            resolved_config=OmegaConf.to_container(cfg, resolve=True),
            code_versions={
                "lab": git_commit(Path(__file__).resolve().parents[2]),
                "lewm": git_commit(Path(__file__).resolve().parent),
            },
            checkpoint_hash=checkpoint_sha256(str(cfg.policy)),
            evaluation_results=metrics,
            planning_times_seconds=[float(value) for value in planning_times],
            cem_seed=int(cfg.seed),
        )
    
    print(metrics)

    results_path = artifact_dir / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")
        f.write(
            "code_version: "
            f"lab={git_version(Path(__file__).resolve().parents[2])}; "
            f"lewm={git_version(Path(__file__).resolve().parent)}\n"
        )

    if cfg.get("phase1_metrics", False):
        if not elite_costs:
            raise RuntimeError("Phase 1 evaluation did not record any CEM decision.")
        final_elite_costs = elite_costs[-1]
        state = np.asarray(world.infos["state"])[:, -1]
        goal_state = np.asarray(world.infos["goal_state"])[:, -1]
        block_position_error = np.linalg.norm(
            state[:, 2:4] - goal_state[:, 2:4], axis=1
        )
        block_angle_difference = np.abs(state[:, 4] - goal_state[:, 4])
        block_angle_error = np.minimum(
            block_angle_difference, 2 * np.pi - block_angle_difference
        )
        if not control_state_history:
            raise RuntimeError("Phase 1 evaluation did not record state errors.")
        normalized_history = np.stack(
            [row["normalized_goal_error"] for row in control_state_history]
        )
        best_steps = normalized_history.argmin(axis=0)
        environments = np.arange(cfg.eval.num_eval)

        def at_best_step(key):
            values = np.stack([row[key] for row in control_state_history])
            return values[best_steps, environments]

        phase1_metrics = {
            "seed": int(cfg.seed),
            "episode_rows": [int(index) for index in random_episode_indices],
            "episode_ids": [int(episode) for episode in eval_episodes],
            "start_steps": [int(step) for step in eval_start_idx],
            "success_rate": float(metrics["success_rate"]),
            "episode_successes": [bool(value) for value in metrics["episode_successes"]],
            "final_state_distance_per_episode": np.linalg.norm(
                state - goal_state, axis=1
            ).tolist(),
            "final_block_position_error_px_per_episode": block_position_error.tolist(),
            "final_block_angle_error_deg_per_episode": np.degrees(
                block_angle_error
            ).tolist(),
            "best_goal_step_per_episode": best_steps.tolist(),
            "best_normalized_goal_error_per_episode": at_best_step(
                "normalized_goal_error"
            ).tolist(),
            "best_position_error_px_per_episode": at_best_step(
                "position_error"
            ).tolist(),
            "best_block_position_error_px_per_episode": at_best_step(
                "block_position_error"
            ).tolist(),
            "best_block_angle_error_deg_per_episode": np.degrees(
                at_best_step("angle_error")
            ).tolist(),
            "repeatability_tolerance": OmegaConf.to_container(
                cfg.repeatability_tolerance, resolve=True
            ),
            "cem": {
                "horizon": int(cfg.plan_config.horizon),
                "receding_horizon": int(cfg.plan_config.receding_horizon),
                "action_block": int(cfg.plan_config.action_block),
                "population": int(cfg.solver.num_samples),
                "iterations": int(cfg.solver.n_steps),
                "elite_count": int(cfg.solver.topk),
                "elite_fraction": float(cfg.solver.topk / cfg.solver.num_samples),
                "environment_action_low": float(np.min(world.action_space.low)),
                "environment_action_high": float(np.max(world.action_space.high)),
            },
            "planning": {
                "decisions": len(planning_times),
                "wall_time_seconds": planning_times,
                "mean_wall_time_per_mpc_call_seconds": float(np.mean(planning_times)),
                "mean_wall_time_per_environment_decision_seconds": float(
                    np.mean(planning_times) / cfg.eval.num_eval
                ),
                "mean_wall_time_per_environment_step_seconds": float(
                    np.sum(planning_times) / (cfg.eval.num_eval * cfg.eval.eval_budget)
                ),
            },
            "executed_action_range": {
                "low": float(min(action_range[0] for action_range in action_ranges)),
                "high": float(max(action_range[1] for action_range in action_ranges)),
            },
            "final_elite_cost_per_episode": final_elite_costs,
            "code_version": {
                "lab": git_version(Path(__file__).resolve().parents[2]),
                "lewm": git_version(Path(__file__).resolve().parent),
            },
        }
        metrics_path = artifact_dir / cfg.output.metrics_filename
        metrics_path.write_text(json.dumps(phase1_metrics, indent=2, sort_keys=True))
        phase_label = cfg.get("phase_metrics_label", "Phase 1")
        print(f"{phase_label} metrics saved to {metrics_path}")


if __name__ == "__main__":
    run()
