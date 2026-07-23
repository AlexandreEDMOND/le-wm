import os
import json
import subprocess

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

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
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

    start_time = time.time()
    metrics = world.evaluate_from_dataset(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        save_video=True,
        video_path=artifact_dir,
    )
    end_time = time.time()
    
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
        phase1_metrics = {
            "seed": int(cfg.seed),
            "episode_rows": [int(index) for index in random_episode_indices],
            "episode_ids": [int(episode) for episode in eval_episodes],
            "start_steps": [int(step) for step in eval_start_idx],
            "success_rate": float(metrics["success_rate"]),
            "episode_successes": [bool(value) for value in metrics["episode_successes"]],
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
