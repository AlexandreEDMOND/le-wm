"""CEM solver that persists the complete optimization trace for each MPC call.

The implementation intentionally follows ``stable_worldmodel.solver.CEMSolver``
line-for-line in its optimisation loop.  Capturing happens only after the cost
and distribution update have been computed, so it does not alter the random
numbers, candidates, elite selection, or returned actions.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_worldmodel.solver import CEMSolver


TRACE_SCHEMA_VERSION = 1


def _cpu_array(value: torch.Tensor) -> np.ndarray:
    """Detach a tensor and make an independent CPU array for persistent traces."""
    return value.detach().cpu().numpy().copy()


class TracedCEMSolver(CEMSolver):
    """CEM with per-decision, per-iteration traces saved as compressed NPZ files.

    Each ``decision_*.npz`` contains arrays whose first two dimensions are
    ``(cem_iteration, environment)``.  Candidate actions, costs, elite
    selection, distribution parameters and model latent rollouts therefore stay
    aligned without requiring a replay of the optimisation.
    """

    def __init__(
        self,
        *args: Any,
        trace_dir: str | Path,
        trace_enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.trace_dir = Path(trace_dir)
        self.trace_enabled = trace_enabled
        self._decision_index = 0

    def _write_trace(self, trace: dict[str, np.ndarray], metadata: dict[str, Any]) -> Path:
        """Atomically write one decision trace and its JSON sidecar."""
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        decision = metadata["decision_index"]
        trace_path = self.trace_dir / f"decision_{decision:04d}.npz"
        metadata_path = self.trace_dir / f"decision_{decision:04d}.json"

        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".npz", prefix=f".{trace_path.stem}.",
            dir=self.trace_dir, delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            np.savez_compressed(tmp, **trace)
        os.replace(tmp_path, trace_path)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        return trace_path

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        """Solve with CEM and persist trace data, without changing CEM semantics."""
        if not self.trace_enabled:
            return super().solve(info_dict, init_action)

        start_time = time.time()
        outputs = {"costs": [], "mean": [], "var": []}
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        # One list per CEM iteration. A solver can process environments in
        # batches, so each iteration is concatenated only after all batches.
        records: list[list[dict[str, np.ndarray]]] = [[] for _ in range(self.n_steps)]

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            current_bs = end_idx - start_idx
            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            expanded_infos = {}
            for key, value in info_dict.items():
                value_batch = value[start_idx:end_idx]
                if torch.is_tensor(value):
                    value_batch = value_batch.unsqueeze(1)
                    value_batch = value_batch.expand(
                        current_bs, self.num_samples, *value_batch.shape[2:]
                    )
                elif isinstance(value, np.ndarray):
                    value_batch = np.repeat(value_batch[:, None, ...], self.num_samples, axis=1)
                expanded_infos[key] = value_batch

            final_batch_cost = None
            for step in range(self.n_steps):
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean

                current_info = expanded_infos.copy()
                costs = self.model.get_cost(current_info, candidates)
                assert isinstance(costs, torch.Tensor), (
                    f"Expected cost to be a torch.Tensor, got {type(costs)}"
                )
                assert costs.ndim == 2 and costs.shape == (current_bs, self.num_samples), (
                    f"Expected cost shape ({current_bs}, {self.num_samples}), got {costs.shape}"
                )
                if "predicted_emb" not in current_info or "goal_emb" not in current_info:
                    raise RuntimeError(
                        "TracedCEMSolver requires model.get_cost() to expose "
                        "'predicted_emb' and 'goal_emb' in its info dictionary."
                    )

                elite_costs, elite_indices = torch.topk(
                    costs, k=self.topk, dim=1, largest=False
                )
                batch_indices = torch.arange(
                    current_bs, device=self.device
                ).unsqueeze(1).expand(-1, self.topk)
                elite_candidates = candidates[batch_indices, elite_indices]
                next_mean = elite_candidates.mean(dim=1)
                next_var = elite_candidates.std(dim=1)

                records[step].append(
                    {
                        "candidates": _cpu_array(candidates),
                        "costs": _cpu_array(costs),
                        "elite_indices": _cpu_array(elite_indices),
                        "elite_costs": _cpu_array(elite_costs),
                        "mean_before": _cpu_array(batch_mean),
                        "std_before": _cpu_array(batch_var),
                        "mean_after": _cpu_array(next_mean),
                        "std_after": _cpu_array(next_var),
                        "predicted_emb": _cpu_array(current_info["predicted_emb"]),
                        "goal_emb": _cpu_array(current_info["goal_emb"]),
                    }
                )
                batch_mean = next_mean
                batch_var = next_var
                final_batch_cost = elite_costs.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            outputs["costs"].extend(final_batch_cost)

        trace = {
            key: np.stack(
                [np.concatenate([record[key] for record in iteration], axis=0)
                 for iteration in records],
                axis=0,
            )
            for key in records[0][0]
        }
        decision_index = self._decision_index
        metadata = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "decision_index": decision_index,
            "cem_iterations": self.n_steps,
            "environments": self.n_envs,
            "population": self.num_samples,
            "elite_count": self.topk,
            "horizon": self.horizon,
            "action_dim": self.action_dim,
            "trace_file": f"decision_{decision_index:04d}.npz",
            "array_shapes": {key: list(value.shape) for key, value in trace.items()},
        }
        trace_path = self._write_trace(trace, metadata)
        self._decision_index += 1
        self.last_trace_path = trace_path
        self.last_trace_decision_index = decision_index

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]
        outputs["trace_path"] = str(trace_path)
        print(f"CEM solve time: {time.time() - start_time:.4f} seconds")
        print(f"CEM trace saved to {trace_path}")
        return outputs
