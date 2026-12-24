"""Unified GRPO training telemetry, sub-metric capture (Unsloth + TRL), held-out eval, and learning-curve plotting."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import TrainerCallback


class GRPOMetricsTracker:
    """Captures verifiable environment sub-metrics (compile rate, 3D IoU, physics) even when Unsloth omits `log_metric`."""

    def __init__(self, output_dir: str | Path, env_name: str = "cad") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.env_name = env_name
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.eval_path = self.output_dir / "eval_history.jsonl"
        self.summary_path = self.output_dir / "training_summary.json"
        self.plot_path = self.output_dir / "learning_curve.png"

        self._step_submetrics: dict[str, list[float]] = defaultdict(list)
        self.history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []
        self._start_time = time.perf_counter()

    def record_submetric(self, key: str, value: float) -> None:
        self._step_submetrics[key].append(float(value))

    def drain_submetrics(self) -> dict[str, float]:
        averaged: dict[str, float] = {}
        for k, vals in self._step_submetrics.items():
            if vals:
                averaged[k] = round(float(np.mean(vals)), 4)
        self._step_submetrics.clear()
        return averaged

    def wrap_reward_fn(self, fn: Callable[..., list[float]]) -> Callable[..., list[float]]:
        """Wrap a TRL reward function so its `log_metric` calls are always captured into `metrics.jsonl`."""

        def _wrapped(*args: Any, **kwargs: Any) -> list[float]:
            orig_log = kwargs.get("log_metric")

            def _combined_log(key: str, val: float) -> None:
                self.record_submetric(key, val)
                if callable(orig_log):
                    orig_log(key, val)

            kwargs["log_metric"] = _combined_log
            rewards = fn(*args, **kwargs)
            if rewards:
                self.record_submetric(f"{self.env_name}/reward_mean", float(np.mean(rewards)))
                self.record_submetric(f"{self.env_name}/reward_max", float(np.max(rewards)))
                self.record_submetric(f"{self.env_name}/reward_std", float(np.std(rewards)))
            return rewards

        _wrapped.__name__ = getattr(fn, "__name__", "wrapped_reward_fn")
        return _wrapped

    def log_train_step(self, step: int, logs: dict[str, Any]) -> dict[str, Any]:
        sub = self.drain_submetrics()
        # Inject sub-metrics into `logs` so WandB / TensorBoard / stdout also receive them
        for k, v in sub.items():
            logs.setdefault(k, v)

        row: dict[str, Any] = {
            "step": int(step),
            "elapsed_s": round(time.perf_counter() - self._start_time, 1),
        }
        for k, v in logs.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                row[k] = round(float(v), 6)
        self.history.append(row)

        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return sub

    def log_eval(self, step: int, eval_metrics: dict[str, Any]) -> None:
        row = {
            "step": int(step),
            "elapsed_s": round(time.perf_counter() - self._start_time, 1),
            **eval_metrics,
        }
        self.eval_history.append(row)
        with self.eval_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def save_summary_and_plot(self) -> dict[str, Any]:
        reward_key = f"{self.env_name}/reward_mean"
        compile_key = f"{self.env_name}/compile_rate"

        steps = [r["step"] for r in self.history]
        rewards = [r.get(reward_key, r.get("reward", 0.0)) for r in self.history]
        compiles = [r.get(compile_key, None) for r in self.history]

        summary: dict[str, Any] = {
            "env": self.env_name,
            "total_steps": len(self.history),
            "elapsed_s": round(time.perf_counter() - self._start_time, 1),
            "metrics_jsonl": str(self.metrics_path),
            "plot_path": str(self.plot_path),
        }

        if rewards:
            k_win = max(1, min(5, len(rewards) // 3 or 1))
            early_r = float(np.mean(rewards[:k_win]))
            late_r = float(np.mean(rewards[-k_win:]))
            slope_per_10 = (
                float(np.polyfit(steps, rewards, 1)[0] * 10.0) if len(steps) >= 2 else 0.0
            )
            summary.update(
                {
                    "initial_reward_avg": round(early_r, 4),
                    "final_reward_avg": round(late_r, 4),
                    "best_step_reward": round(float(np.max(rewards)), 4),
                    "reward_delta": round(late_r - early_r, 4),
                    "improvement_rate_per_10_steps": round(slope_per_10, 4),
                }
            )

        valid_compiles = [c for c in compiles if c is not None]
        if valid_compiles:
            summary["initial_compile_rate"] = round(valid_compiles[0], 4)
            summary["final_compile_rate"] = round(valid_compiles[-1], 4)
            summary["mean_compile_rate"] = round(float(np.mean(valid_compiles)), 4)

        if self.eval_history:
            summary["eval_history"] = self.eval_history

        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if len(steps) >= 1:
            self._render_plot(steps, rewards, compiles)
        return summary

    def _render_plot(
        self,
        steps: list[int],
        rewards: list[float],
        compiles: list[Optional[float]],
    ) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=140)
        fig.suptitle(f"GRPO Rate-of-Improvement Telemetry ({self.env_name.upper()})", fontsize=12)

        # 1. Primary Verifiable Reward + Moving Average + Held-Out Eval
        ax = axes[0, 0]
        ax.plot(steps, rewards, marker="o", linewidth=1.6, label="Train verifiable reward")
        if len(rewards) >= 3:
            win = min(5, len(rewards))
            ma = np.convolve(rewards, np.ones(win) / win, mode="valid")
            ax.plot(steps[win - 1 :], ma, linewidth=2.2, linestyle="--", label=f"{win}-step MA")
        if self.eval_history:
            es = [e["step"] for e in self.eval_history]
            er = [e.get("eval_reward_mean", 0.0) for e in self.eval_history]
            ax.plot(es, er, marker="s", linewidth=2.0, color="crimson", label="Held-out eval")
        ax.set_title("Verifiable 3D / Scene Reward")
        ax.set_xlabel("Step")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 2. Compile / Execution Success Rate
        ax = axes[0, 1]
        c_pts = [(s, c) for s, c in zip(steps, compiles) if c is not None]
        if c_pts:
            ax.plot([p[0] for p in c_pts], [p[1] for p in c_pts], marker="o", color="seagreen")
        ax.set_title("Execution / Compile Rate")
        ax.set_xlabel("Step")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)

        # 3. Environment Sub-Rewards (IoU/Chamfer or Physics/Visual/Camera)
        ax = axes[1, 0]
        sub_keys = (
            ["cad/voxel_iou", "cad/r_chamfer", "cad/r_coarse"]
            if self.env_name == "cad"
            else ["blender/r_physics", "blender/r_visual", "blender/r_camera_light"]
        )
        for sk in sub_keys:
            pts = [(r["step"], r[sk]) for r in self.history if sk in r]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=".", label=sk.split("/")[-1])
        ax.set_title("Verifiable Sub-Rewards")
        ax.set_xlabel("Step")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)

        # 4. KL Divergence & Reward Zero-Std Fraction (GRPO health)
        ax = axes[1, 1]
        kl_pts = [(r["step"], r["kl"]) for r in self.history if "kl" in r]
        zstd_pts = [(r["step"], r["frac_reward_zero_std"]) for r in self.history if "frac_reward_zero_std" in r]
        if kl_pts:
            ax.plot([p[0] for p in kl_pts], [p[1] for p in kl_pts], marker=".", label="KL")
        if zstd_pts:
            ax.plot([p[0] for p in zstd_pts], [p[1] for p in zstd_pts], marker="x", label="frac_zero_std")
        ax.set_title("GRPO Health (KL & Zero-Std Groups)")
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(self.plot_path)
        plt.close(fig)


class GRPOMetricsCallback(TrainerCallback):
    """Hugging Face TrainerCallback that writes `metrics.jsonl`, prints sub-metrics, and plots learning curves."""

    def __init__(self, tracker: GRPOMetricsTracker) -> None:
        self.tracker = tracker

    def on_log(self, args, state, control, logs: Optional[dict[str, Any]] = None, **kwargs: Any) -> None:
        if not logs or "loss" not in logs:
            return
        sub = self.tracker.log_train_step(step=state.global_step, logs=logs)
        if sub:
            summary_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(sub.items()))
            print(f"[Metrics step={state.global_step}] {summary_str}")
        if state.global_step > 0 and state.global_step % 10 == 0:
            self.tracker.save_summary_and_plot()

    def on_train_end(self, args, state, control, **kwargs: Any) -> None:
        summary = self.tracker.save_summary_and_plot()
        print(
            f"[Metrics] Saved telemetry ({summary['total_steps']} steps) -> "
            f"{self.tracker.metrics_path} | plot: {self.tracker.plot_path}"
        )
        if "reward_delta" in summary:
            print(
                f"[Metrics] Improvement: early={summary['initial_reward_avg']:.4f} -> "
                f"final={summary['final_reward_avg']:.4f} "
                f"(delta={summary['reward_delta']:+.4f}, slope={summary['improvement_rate_per_10_steps']:+.4f}/10 steps)"
            )
