import argparse
import copy
import csv
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import scipy.io as sio
import torch

from dataset import setup_seed
from train_flow import (
    add_common_args,
    count_parameters,
    format_flops,
    format_params,
    measure_flops,
    measure_inference_time,
    prepare_data,
    run_single_experiment,
    setup_logger as setup_base_logger,
)


@dataclass(frozen=True)
class AblationSpec:
    name: str
    description: str
    overrides: Dict[str, object] = field(default_factory=dict)
    lambda_cd: Optional[float] = None
    lambda_dt: Optional[float] = None


VARIANTS: Dict[str, AblationSpec] = {
    "full": AblationSpec(
        name="full",
        description="Full model with L_CD, L_DT, and ODE refinement.",
    ),
    "ce_only": AblationSpec(
        name="ce_only",
        description="Supervised baseline using only L_cls.",
        lambda_cd=0.0,
        lambda_dt=0.0,
        overrides={"ode_steps": 0},
    ),
    "no_cd": AblationSpec(
        name="no_cd",
        description="Remove L_CD; disable ODE refinement because its velocity field is untrained.",
        lambda_cd=0.0,
        overrides={"ode_steps": 0},
    ),
    "cd_only_no_ode": AblationSpec(
        name="cd_only_no_ode",
        description="Keep L_CD only and disable ODE refinement to isolate the training-loss contribution of L_CD.",
        lambda_dt=0.0,
        overrides={"ode_steps": 0},
    ),
    "no_dt": AblationSpec(
        name="no_dt",
        description="Remove the distributional transition loss L_DT.",
        lambda_dt=0.0,
    ),
    "no_ode": AblationSpec(
        name="no_ode",
        description="Remove ODE refinement while retaining L_CD and L_DT during training.",
        overrides={"ode_steps": 0},
    ),
    "fixed_shared_sample": AblationSpec(
        name="fixed_shared_sample",
        description="Replace learnable alpha_i with fixed 0.5 HSI/LiDAR fusion.",
        overrides={"use_dynamic_fusion": False},
    ),
    "uniform_coupling": AblationSpec(
        name="uniform_coupling",
        description="Replace entropic OT coupling with uniform same-class coupling.",
        overrides={"use_ot_coupling": False},
    ),
    "no_spatial_cost": AblationSpec(
        name="no_spatial_cost",
        description="Remove the spatial proximity term lambda_p ||p_i-p_r||^2 from OT cost.",
        overrides={"use_spatial_cost": False, "lambda_p": 0.0},
    ),
    "no_wasserstein_margin": AblationSpec(
        name="no_wasserstein_margin",
        description="Remove the inter-class Wasserstein margin inside L_CD.",
        overrides={"use_interclass_margin": False, "beta_margin": 0.0},
    ),
    "no_topk": AblationSpec(
        name="no_topk",
        description="Remove Top-K neighbor selection: use every non-ground-truth class in L_DT.",
        overrides={"boundary_topk": 0},
    ),
}


TABLE5_ORDER = [
    "ce_only",
    "no_cd",
    "cd_only_no_ode",
    "no_ode",
    "full",
]

TABLE6_ORDER = [
    "fixed_shared_sample",
    "uniform_coupling",
    "no_spatial_cost",
    "no_wasserstein_margin",
    "no_topk",
    "no_ode",
    "full",
]

PAPER_ORDER = [
    "ce_only",
    "no_cd",
    "cd_only_no_ode",
    "fixed_shared_sample",
    "uniform_coupling",
    "no_spatial_cost",
    "no_wasserstein_margin",
    "no_topk",
    "no_ode",
    "full",
]

SUITES = {
    "core": TABLE5_ORDER,
    "table5": TABLE5_ORDER,
    "table6": TABLE6_ORDER,
    "paper": PAPER_ORDER,
    "cd": ["full", "no_cd", "uniform_coupling", "no_spatial_cost", "no_wasserstein_margin"],
    "dt": ["full", "no_dt", "no_topk"],
    "fusion": ["full", "fixed_shared_sample"],
    "ode": ["full", "no_ode"],
    "all": PAPER_ORDER,
}


def setup_logger(save_dir: str, dataset: str, timestamp: str):
    logger, _ = setup_base_logger(save_dir, dataset, timestamp)
    logger.name = "ssot_flow_ablation"
    logger.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    log_path = os.path.join(save_dir, f"{dataset}_flow_ablation_{timestamp}.log")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)
    return logger, log_path


def parse_variants(suite: str, variants_arg: str) -> List[str]:
    if variants_arg:
        names = [x.strip() for x in variants_arg.split(",") if x.strip()]
    else:
        names = SUITES[suite]
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}. Available: {', '.join(VARIANTS)}")
    return names


def load_completed_runs(log_path: str) -> set:
    completed = set()
    if not log_path:
        return completed
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"resume log not found: {log_path}")

    current = None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "[Variant]" in line:
                parts = line.split("[Variant]", 1)[1].strip().split("|")
                if len(parts) >= 2:
                    name = parts[0].strip()
                    run_text = parts[1].strip().split()[1]
                    run_no = int(run_text.split("/")[0])
                    current = (name, run_no)
            elif "[Test] OA:" in line and current is not None:
                completed.add(current)
    return completed


def args_for_spec(base_args, spec: AblationSpec):
    args = copy.copy(base_args)
    if spec.lambda_cd is not None:
        args.lambda_cd = spec.lambda_cd
    if spec.lambda_dt is not None:
        args.lambda_dt = spec.lambda_dt
    for key, value in spec.overrides.items():
        setattr(args, key, value)
    args.ablation = spec.name
    args.ablation_description = spec.description
    args.ablation_overrides = dict(spec.overrides)
    if spec.name != "full" and args.ablation_trainval_finetune_epochs >= 0:
        args.trainval_finetune_epochs = args.ablation_trainval_finetune_epochs
    return args


def measure_model_efficiency(args, data, device):
    from train_flow import build_model

    model = build_model(args, data["n_hsi"], data["n_lidar"], data["n_classes"], device)
    n_params = count_parameters(model)
    sample_hsi = torch.randn(1, data["n_hsi"], args.patch_size, args.patch_size, device=device)
    sample_lidar = torch.randn(1, data["n_lidar"], args.patch_size, args.patch_size, device=device)
    flops = measure_flops(model, sample_hsi, sample_lidar)
    infer_ms = measure_inference_time(model, sample_hsi, sample_lidar, str(device), n_runs=args.inference_runs, tta=args.tta)
    return n_params, flops, infer_ms


def run_variant(base_args, spec: AblationSpec, run_idx: int, timestamp: str, logger, save_dir: str):
    args = args_for_spec(base_args, spec)
    seed = args.seed + run_idx
    setup_seed(seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    logger.info("-" * 100)
    logger.info(f"[Variant] {spec.name} | Run {run_idx + 1}/{base_args.num_runs} | seed={seed}")
    logger.info(f"  {spec.description}")
    logger.info(f"  overrides={spec.overrides} | lambda_cd={args.lambda_cd:g} | lambda_dt={args.lambda_dt:g}")

    metrics, model, data, info = run_single_experiment(args, run_idx, timestamp, logger, save_dir)
    n_params = count_parameters(model)
    sample_hsi = torch.randn(1, data["n_hsi"], args.patch_size, args.patch_size, device=device)
    sample_lidar = torch.randn(1, data["n_lidar"], args.patch_size, args.patch_size, device=device)
    model = model.to(device)
    flops = measure_flops(model, sample_hsi, sample_lidar)
    infer_ms = measure_inference_time(model, sample_hsi, sample_lidar, str(device), n_runs=args.inference_runs, tta=args.tta)

    last_stats = info.get("last_stats") or {}
    best_val = info.get("best_val") or {}
    row = {
        "variant": spec.name,
        "run": run_idx + 1,
        "seed": seed,
        "description": spec.description,
        "overrides": str(spec.overrides),
        "lambda_cd": args.lambda_cd,
        "lambda_dt": args.lambda_dt,
        "ode_steps": args.ode_steps,
        "lambda_p": args.lambda_p,
        "beta_margin": args.beta_margin,
        "lambda0": args.lambda0,
        "ot_epsilon": args.ot_epsilon,
        "sinkhorn_iters": args.sinkhorn_iters,
        "boundary_steps": args.boundary_steps,
        "boundary_topk": args.boundary_topk,
        "use_dynamic_fusion": int(args.use_dynamic_fusion),
        "use_ot_coupling": int(args.use_ot_coupling),
        "use_spatial_cost": int(args.use_spatial_cost),
        "use_interclass_margin": int(args.use_interclass_margin),
        "best_epoch": info.get("best_epoch", 0),
        "val_OA": best_val.get("OA", np.nan),
        "val_AA": best_val.get("AA", np.nan),
        "val_Kappa": best_val.get("Kappa", np.nan),
        "train_loss": last_stats.get("loss", np.nan),
        "train_cd_loss": last_stats.get("cd_loss", np.nan),
        "train_dt_loss": last_stats.get("dt_loss", np.nan),
        "train_dt_rho": last_stats.get("dt_rho", np.nan),
        "train_alpha": last_stats.get("alpha_mean", np.nan),
        "OA": metrics["OA"],
        "AA": metrics["AA"],
        "Kappa": metrics["Kappa"],
        "params": n_params,
        "flops": flops,
        "inference_ms": infer_ms,
        "checkpoint": info.get("checkpoint", ""),
    }
    return row, metrics["per_class"]


def summarize_rows(rows: List[Dict], logger):
    logger.info("\n" + "=" * 112)
    logger.info("[Ablation Analysis]")
    logger.info("=" * 112)
    grouped: Dict[str, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)

    full_items = grouped.get("full", [])
    if full_items:
        ref_oa = np.mean([x["OA"] for x in full_items])
        ref_aa = np.mean([x["AA"] for x in full_items])
        ref_kappa = np.mean([x["Kappa"] for x in full_items])
    else:
        ref_oa = ref_aa = ref_kappa = None

    order = [name for name in PAPER_ORDER if name in grouped] + [name for name in grouped if name not in PAPER_ORDER]
    for name in order:
        items = grouped[name]
        oa = np.array([x["OA"] for x in items], dtype=np.float64)
        aa = np.array([x["AA"] for x in items], dtype=np.float64)
        kappa = np.array([x["Kappa"] for x in items], dtype=np.float64)
        drop_oa = "n/a" if ref_oa is None else f"{(ref_oa - oa.mean()) * 100:6.2f}"
        drop_aa = "n/a" if ref_aa is None else f"{(ref_aa - aa.mean()) * 100:6.2f}"
        drop_k = "n/a" if ref_kappa is None else f"{(ref_kappa - kappa.mean()):9.6f}"
        logger.info(
            f"{name:28s} | OA {oa.mean() * 100:6.2f} ± {oa.std() * 100:5.2f} | "
            f"AA {aa.mean() * 100:6.2f} ± {aa.std() * 100:5.2f} | "
            f"Kappa {kappa.mean():.6f} ± {kappa.std():.6f} | "
            f"DropOA {drop_oa} | DropAA {drop_aa} | DropKappa {drop_k}"
        )

    if ref_oa is not None:
        logger.info("-" * 112)
        logger.info("Interpretation guide:")
        logger.info("  no_cd is the L_DT-only baseline; ODE is disabled because its velocity field is untrained.")
        logger.info("  cd_only_no_ode isolates the training-loss contribution of L_CD without ODE refinement.")
        logger.info("  no_dt quantifies the contribution of distributional transition modeling while retaining ODE refinement.")
        logger.info("  fixed_shared_sample tests whether learnable alpha_i is necessary.")
        logger.info("  uniform_coupling / no_spatial_cost / no_wasserstein_margin isolate the OT design.")
        logger.info("  no_topk tests whether restricting L_DT to the Top-K nearest classes is necessary.")
        logger.info("  no_ode tests the contribution of ODE refinement at inference and training time.")
    logger.info("=" * 112)


def save_summary(save_dir: str, dataset: str, timestamp: str, rows: List[Dict], per_class_rows: List[np.ndarray]):
    csv_path = os.path.join(save_dir, f"{dataset}_flow_ablation_summary_{timestamp}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    mat_path = os.path.join(save_dir, f"{dataset}_flow_ablation_summary_{timestamp}.mat")
    sio.savemat(mat_path, {
        "variant": np.array([r["variant"] for r in rows], dtype=object),
        "run": np.array([r["run"] for r in rows]),
        "OA": np.array([r["OA"] for r in rows]),
        "AA": np.array([r["AA"] for r in rows]),
        "Kappa": np.array([r["Kappa"] for r in rows]),
        "per_class": np.stack(per_class_rows, axis=0) if per_class_rows else np.empty((0,)),
    })
    return csv_path, mat_path


def main():
    parser = argparse.ArgumentParser(description="Ablation analysis for shared-space OT Flow Matching")
    add_common_args(parser)
    parser.add_argument("--suite", type=str, default="table5", choices=list(SUITES.keys()))
    parser.add_argument("--variants", type=str, default="", help="Comma-separated variants; overrides --suite.")
    parser.add_argument("--resume_from_log", type=str, default="", help="Skip variant/run pairs already completed in this log.")
    parser.add_argument(
        "--ablation_trainval_finetune_epochs",
        type=int,
        default=0,
        help="Fine-tuning epochs for non-full variants; 0 matches the legacy protocol; -1 keeps --trainval_finetune_epochs for every variant.",
    )
    parser.add_argument("--inference_runs", type=int, default=50)
    args = parser.parse_args()

    if args.device.startswith("cuda"):
        gpu_id = args.device.split(":")[-1] if ":" in args.device else "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        args.device = "cuda:0"

    variant_names = parse_variants(args.suite, args.variants)
    completed_runs = load_completed_runs(args.resume_from_log)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result", f"{args.dataset}_flow_ablation_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    logger, log_path = setup_logger(save_dir, args.dataset, timestamp)

    logger.info("=" * 100)
    logger.info("Shared-space OT Flow Matching Ablation Configuration")
    logger.info("=" * 100)
    for k, v in vars(args).items():
        logger.info(f"  {k:30s}: {v}")
    logger.info(f"  selected_variants             : {', '.join(variant_names)}")
    if completed_runs:
        logger.info(f"  resume_completed_runs         : {len(completed_runs)}")
    logger.info("=" * 100)

    rows, per_class_rows = [], []
    start = time.time()
    for name in variant_names:
        spec = VARIANTS[name]
        for run_idx in range(args.num_runs):
            run_no = run_idx + 1
            if (name, run_no) in completed_runs:
                logger.info(f"[Resume] Skip completed {name} | Run {run_no}/{args.num_runs}")
                continue
            row, per_class = run_variant(args, spec, run_idx, timestamp, logger, save_dir)
            rows.append(row)
            per_class_rows.append(per_class)
            csv_path, mat_path = save_summary(save_dir, args.dataset, timestamp, rows, per_class_rows)
            logger.info(f"[Saved partial] CSV summary: {csv_path}")
            logger.info(f"[Saved partial] MAT summary: {mat_path}")

    if rows:
        summarize_rows(rows, logger)
        csv_path, mat_path = save_summary(save_dir, args.dataset, timestamp, rows, per_class_rows)
        logger.info(f"[Saved] CSV summary: {csv_path}")
        logger.info(f"[Saved] MAT summary: {mat_path}")
    else:
        logger.info("[Done] No new ablation runs were needed; all selected runs were completed in resume log.")
    logger.info(f"[Saved] Log: {log_path}")
    logger.info(f"[Done] Total ablation time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
