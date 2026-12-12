
import argparse
import copy
import logging
import os
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from dataset import DEFAULT_DATA_PATH, get_image_cubes, load_data, normalize, pixel_select_with_val, setup_seed
from flow_backbone import SharedSpaceOTFlowClassifier, canonical_backbone_name


ABLATION_CONFIGS = {
    "full": {
        "description": "Full CSOT-FM with L_CD, L_DT, and three-step ODE integration.",
        "overrides": {},
    },
    "ce_only": {
        "description": "Dynamic-fusion classifier trained only with cross-entropy.",
        "overrides": {"lambda_cd": 0.0, "lambda_dt": 0.0, "ode_steps": 0},
    },
    "no_cd": {
        "description": "Remove class-discriminative OT Flow Matching; disable its untrained ODE field.",
        "overrides": {"lambda_cd": 0.0, "ode_steps": 0},
    },
    "no_dt": {
        "description": "Remove the distributional transition objective in Eqs. (11)--(13).",
        "overrides": {"lambda_dt": 0.0},
    },
    "no_ode": {
        "description": "Keep both training objectives but classify without ODE integration.",
        "overrides": {"ode_steps": 0},
    },
    "fixed_fusion": {
        "description": "Replace the learnable fusion gate with equal HSI/LiDAR weights.",
        "overrides": {"use_dynamic_fusion": False},
    },
    "uniform_ot": {
        "description": "Replace Sinkhorn couplings in L_CD and L_DT with uniform couplings.",
        "overrides": {"use_ot_coupling": False},
    },
    "no_spatial_cost": {
        "description": "Remove the spatial term from the class-conditional OT ground cost.",
        "overrides": {"use_spatial_cost": False, "lambda_p": 0.0},
    },
    "no_wasserstein_margin": {
        "description": "Remove the inter-class Wasserstein margin from L_CD.",
        "overrides": {"use_interclass_margin": False, "beta_margin": 0.0},
    },
    "ode_1": {
        "description": "Full model with one ODE integration step.",
        "overrides": {"ode_steps": 1},
    },
    "ode_3": {
        "description": "Full model with three ODE integration steps.",
        "overrides": {"ode_steps": 3},
    },
    "ode_5": {
        "description": "Full model with five ODE integration steps.",
        "overrides": {"ode_steps": 5},
    },
    "ode_10": {
        "description": "Full model with ten ODE integration steps.",
        "overrides": {"ode_steps": 10},
    },
}


def apply_ablation_config(args):
    """Apply one named ablation after command-line parsing."""
    spec = ABLATION_CONFIGS[args.ablation]
    for name, value in spec["overrides"].items():
        setattr(args, name, value)
    args.ablation_description = spec["description"]
    args.ablation_overrides = dict(spec["overrides"])
    return args


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_params(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


def format_flops(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}G"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


class ModelEMA:
    """Exponential moving average of the full model for evaluation."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for name, value in model_state.items():
            ema_value = ema_state[name]
            if torch.is_floating_point(ema_value):
                ema_value.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                ema_value.copy_(value)


def setup_logger(save_dir: str, dataset: str, timestamp: str):
    logger = logging.getLogger("ssot_flow")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    log_path = os.path.join(save_dir, f"{dataset}_flow_{timestamp}.log")
    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(file_handler)
    return logger, log_path


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    per_class = np.diag(cm) / (cm.sum(axis=1) + 1e-8)
    return {
        "OA": accuracy_score(y_true, y_pred),
        "AA": np.mean(per_class),
        "Kappa": cohen_kappa_score(y_true, y_pred),
        "per_class": per_class,
    }


def _coords_from_mask(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.where(mask > 0)
    h, w = mask.shape
    denom = np.array([max(1, h - 1), max(1, w - 1)], dtype=np.float32)
    coords = np.stack([rows, cols], axis=1).astype(np.float32)
    return coords / denom


def _first_mat_value(path: str) -> np.ndarray:
    data = sio.loadmat(path)
    for key, value in data.items():
        if not key.startswith("__"):
            return value
    raise KeyError(f"No array variable found in {path}")


def _ensure_3d(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return np.expand_dims(array, axis=-1)
    return array


def parse_modalities(modalities: str) -> Tuple[str, str]:
    names = [name.strip().lower() for name in modalities.split(",") if name.strip()]
    if len(names) != 2:
        raise ValueError("--modalities must contain exactly two names, e.g. hsi,lidar or hsi,sar")
    if names[0] == names[1]:
        raise ValueError("--modalities must select two different modalities")
    valid = {"hsi", "lidar", "sar"}
    invalid = [name for name in names if name not in valid]
    if invalid:
        raise ValueError(f"Unsupported modality {invalid}; supported modalities are hsi, lidar, sar")
    return names[0], names[1]


def load_augsburg_modalities(
    data_path: str,
    modalities: Tuple[str, str],
    seed: int,
    train_per_class: int = 20,
    val_per_class: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = os.path.join(data_path, "Augsburg")
    file_map = {
        "hsi": "HSI_data.mat",
        "lidar": "LiDAR_data.mat",
        "sar": "SAR_data.mat",
    }
    arrays = {}
    for name in modalities:
        arrays[name] = _ensure_3d(_first_mat_value(os.path.join(root, file_map[name]))).astype(np.float32)

    gt = _first_mat_value(os.path.join(root, "All_Label.mat")).astype(np.int64)
    shape0 = arrays[modalities[0]].shape[:2]
    if arrays[modalities[1]].shape[:2] != shape0 or gt.shape != shape0:
        raise ValueError(
            f"Augsburg shape mismatch: {modalities[0]}={arrays[modalities[0]].shape}, "
            f"{modalities[1]}={arrays[modalities[1]].shape}, gt={gt.shape}"
        )

    setup_seed(seed)
    train_gt, val_gt, test_gt = pixel_select_with_val(
        gt, train_per_class=train_per_class, val_per_class=val_per_class
    )

    classes = np.unique(gt)
    classes = classes[classes > 0]
    print("=" * 60)
    print("[Dataset] Augsburg")
    print("=" * 60)
    for name in modalities:
        print(f"  {name.upper():7s} shape: {arrays[name].shape} (H, W, C)")
    print(f"  GT shape:    {gt.shape} (H, W)")
    print(f"  Classes:     {len(classes)} (labels: {list(classes)})")
    print("-" * 60)
    print(f"  Train samples:  {np.sum(train_gt > 0):,} ({train_per_class} per class)")
    print(f"  Val samples:    {np.sum(val_gt > 0):,} ({val_per_class} per class)")
    print(f"  Test samples:   {np.sum(test_gt > 0):,} (remaining)")
    print(f"  Total labeled:  {np.sum(gt > 0):,}")
    print("=" * 60)

    return arrays[modalities[0]], arrays[modalities[1]], train_gt, val_gt, test_gt, gt


def prepare_data(
    dataset_name: str,
    data_path: str,
    patch_size: int,
    seed: int = 42,
    modalities: str = "hsi,lidar",
    *,
    include_map_inputs: bool = False,
) -> Dict:
    modality_a, modality_b = parse_modalities(modalities)
    if dataset_name == "Augsburg":
        hsi, lidar, train_gt, val_gt, test_gt, gt = load_augsburg_modalities(
            data_path,
            (modality_a, modality_b),
            seed=seed,
        )
    else:
        if (modality_a, modality_b) != ("hsi", "lidar"):
            raise ValueError(f"{dataset_name} only supports --modalities hsi,lidar")
        hsi, lidar, train_gt, val_gt, test_gt, gt = load_data(dataset_name, data_path, seed=seed)

    hsi_norm = normalize(hsi, norm_type=1, train_mask=train_gt)
    lidar_norm = normalize(lidar, norm_type=1, train_mask=train_gt)

    x_train_hsi, x_train_lidar, y_train = get_image_cubes(hsi_norm, lidar_norm, train_gt, patch_size)
    x_val_hsi, x_val_lidar, y_val = get_image_cubes(hsi_norm, lidar_norm, val_gt, patch_size)
    x_test_hsi, x_test_lidar, y_test = get_image_cubes(hsi_norm, lidar_norm, test_gt, patch_size)
    classes = np.unique(gt)
    classes = classes[classes > 0]

    data = {
        "x_train_hsi": x_train_hsi,
        "x_train_lidar": x_train_lidar,
        "y_train": y_train,
        "train_coords": _coords_from_mask(train_gt),
        "x_val_hsi": x_val_hsi,
        "x_val_lidar": x_val_lidar,
        "y_val": y_val,
        "val_coords": _coords_from_mask(val_gt),
        "x_test_hsi": x_test_hsi,
        "x_test_lidar": x_test_lidar,
        "y_test": y_test,
        "test_coords": _coords_from_mask(test_gt),
        "n_hsi": hsi.shape[2],
        "n_lidar": lidar.shape[2],
        "n_classes": len(classes),
        "modality_a": modality_a,
        "modality_b": modality_b,
        "train_gt": train_gt,
        "val_gt": val_gt,
        "test_gt": test_gt,
    }
    if include_map_inputs:
        data["map_inputs"] = (hsi_norm, lidar_norm, gt)
    return data


def create_loaders(
    x_hsi,
    x_lidar,
    y,
    batch_size: int,
    shuffle: bool = True,
    coords: Optional[np.ndarray] = None,
):
    tensors = [
        torch.from_numpy(x_hsi).float(),
        torch.from_numpy(x_lidar).float(),
        torch.from_numpy(y).long(),
    ]
    if coords is not None:
        tensors.append(torch.from_numpy(coords).float())
    dataset = TensorDataset(*tensors)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )


def unpack_batch(batch, device):
    if len(batch) == 4:
        hsi, lidar, labels, coords = batch
        coords = coords.to(device)
    else:
        hsi, lidar, labels = batch
        coords = None
    return hsi.to(device), lidar.to(device), labels.to(device), coords


def make_class_weights(labels: np.ndarray, num_classes: int, power: float, device) -> Optional[torch.Tensor]:
    if power <= 0:
        return None
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (counts.mean() / counts) ** power
    weights = weights / weights.mean()
    return torch.from_numpy(weights).float().to(device)


def apply_spatial_augmentation(hsi: torch.Tensor, lidar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if torch.rand((), device=hsi.device) < 0.5:
        hsi = torch.flip(hsi, dims=(-1,))
        lidar = torch.flip(lidar, dims=(-1,))
    if torch.rand((), device=hsi.device) < 0.5:
        hsi = torch.flip(hsi, dims=(-2,))
        lidar = torch.flip(lidar, dims=(-2,))
    k = int(torch.randint(0, 4, (), device=hsi.device).item())
    if k:
        hsi = torch.rot90(hsi, k, dims=(-2, -1))
        lidar = torch.rot90(lidar, k, dims=(-2, -1))
    return hsi, lidar


def predict_logits(model: nn.Module, hsi: torch.Tensor, lidar: torch.Tensor, tta: bool = False) -> torch.Tensor:
    if not tta:
        return model(hsi, lidar)
    logits = None
    count = 0
    for k in range(4):
        hsi_rot = torch.rot90(hsi, k, dims=(-2, -1)) if k else hsi
        lidar_rot = torch.rot90(lidar, k, dims=(-2, -1)) if k else lidar
        for hsi_aug, lidar_aug in (
            (hsi_rot, lidar_rot),
            (torch.flip(hsi_rot, dims=(-1,)), torch.flip(lidar_rot, dims=(-1,))),
        ):
            out = model(hsi_aug, lidar_aug)
            logits = out if logits is None else logits + out
            count += 1
    return logits / max(1, count)


def measure_flops(model: nn.Module, hsi: torch.Tensor, lidar: torch.Tensor) -> int:
    flops = {"total": 0}
    handles = []

    def conv_hook(module, _inputs, output):
        batch = output.shape[0]
        out_elements = output.numel() // batch
        kernel_size = module.kernel_size
        kernel_elements = int(np.prod(kernel_size))
        kernel_ops = kernel_elements * (module.in_channels // module.groups)
        bias_ops = 1 if module.bias is not None else 0
        flops["total"] += int(batch * out_elements * (kernel_ops + bias_ops))

    def linear_hook(module, _inputs, output):
        batch = output.numel() // output.shape[-1]
        bias_ops = 1 if module.bias is not None else 0
        flops["total"] += int(batch * output.shape[-1] * (module.in_features + bias_ops))

    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(hsi, lidar)
    if was_training:
        model.train()
    for handle in handles:
        handle.remove()
    return flops["total"] // max(1, hsi.shape[0])


def measure_inference_time(
    model: nn.Module,
    hsi: torch.Tensor,
    lidar: torch.Tensor,
    device: str,
    n_runs: int = 100,
    tta: bool = False,
) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            predict_logits(model, hsi, lidar, tta=tta)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            predict_logits(model, hsi, lidar, tta=tta)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / max(1, n_runs) * 1000


def build_model(args, n_hsi: int, n_lidar: int, n_classes: int, device):
    return SharedSpaceOTFlowClassifier(
        hsi_channels=n_hsi,
        lidar_channels=n_lidar,
        num_classes=n_classes,
        semantic_dim=args.semantic_dim,
        encoder_dim=args.encoder_dim,
        hidden_dim=args.hidden_dim,
        time_dim=args.time_dim,
        modality_dim=args.modality_dim,
        ot_epsilon=args.ot_epsilon,
        sinkhorn_iters=args.sinkhorn_iters,
        lambda_p=args.lambda_p,
        beta_margin=args.beta_margin,
        margin_delta=args.margin_delta,
        lambda0=args.lambda0,
        boundary_steps=args.boundary_steps,
        boundary_topk=args.boundary_topk,
        ode_steps=args.ode_steps,
        t_min=args.t_min,
        t_max=args.t_max,
        use_dynamic_fusion=args.use_dynamic_fusion,
        use_ot_coupling=args.use_ot_coupling,
        use_spatial_cost=args.use_spatial_cost,
        use_interclass_margin=args.use_interclass_margin,
        backbone=args.backbone,
        backbone_width=args.backbone_width,
        backbone_embed_dim=args.backbone_embed_dim,
        backbone_depth=args.backbone_depth,
        backbone_heads=args.backbone_heads,
        input_patch_size=args.patch_size,
        vit_patch_size=args.vit_patch_size,
    ).to(device)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    logger,
    epoch: int,
    args,
    class_weights=None,
    spatial_aug: bool = True,
    model_ema: Optional[ModelEMA] = None,
    force_joint: bool = False,
):
    model.train()
    lambda_cd = args.lambda_cd if (force_joint or epoch > args.warmup_epochs) else 0.0
    lambda_dt = args.lambda_dt if (force_joint or epoch > args.warmup_epochs) else 0.0
    keys = [
        "loss",
        "cls_loss",
        "cd_loss",
        "dt_loss",
        "cd_fm_loss",
        "cd_margin_loss",
        "dt_transition_loss",
        "ot_cost",
        "dt_ot_cost",
        "alpha_mean",
        "flow_disp",
        "dt_rho",
        "dt_pairs",
    ]
    totals = {k: 0.0 for k in keys}
    correct = total = 0

    for batch in loader:
        hsi, lidar, labels, coords = unpack_batch(batch, device)
        if spatial_aug:
            hsi, lidar = apply_spatial_augmentation(hsi, lidar)

        optimizer.zero_grad()
        loss, loss_dict = model.training_losses(
            hsi,
            lidar,
            labels,
            positions=coords,
            lambda_cd=lambda_cd,
            lambda_dt=lambda_dt,
            class_weights=class_weights,
            label_smoothing=args.label_smoothing,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()
        if model_ema is not None:
            model_ema.update(model)

        for key in keys:
            totals[key] += float(loss_dict[key].item())
        correct += (loss_dict["logits"].argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    n = max(1, len(loader))
    stats = {k: v / n for k, v in totals.items()}
    stats["acc"] = correct / max(1, total)
    logger.info(
        f"  Epoch {epoch:03d} | Loss {stats['loss']:.6f} | CE {stats['cls_loss']:.6f} | "
        f"CD {stats['cd_loss']:.6f} x {lambda_cd:g} "
        f"(FM {stats['cd_fm_loss']:.6f}, W-margin {stats['cd_margin_loss']:.6f}) | "
        f"DT {stats['dt_loss']:.6f} x {lambda_dt:g} "
        f"(Trans {stats['dt_transition_loss']:.6f}, OT {stats['dt_ot_cost']:.4f}) | "
        f"alpha {stats['alpha_mean']:.3f} | FM-OT {stats['ot_cost']:.4f} | "
        f"rho* {stats['dt_rho']:.3f} | flow {stats['flow_disp']:.4f} | "
        f"Acc {stats['acc'] * 100:.2f}%"
    )
    return stats


@torch.no_grad()
def test_model(model, loader, device, num_classes, tta: bool = False):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        hsi, lidar, labels, _coords = unpack_batch(batch, device)
        preds = predict_logits(model, hsi, lidar, tta=tta).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    return compute_metrics(np.array(all_labels), np.array(all_preds), num_classes)


def run_single_experiment(args, run_idx, timestamp, logger, save_dir, *, include_map_inputs=False):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seed = args.seed + run_idx
    setup_seed(seed)
    data = prepare_data(
        args.dataset,
        args.data_path,
        args.patch_size,
        seed=seed,
        modalities=args.modalities,
        include_map_inputs=include_map_inputs,
    )

    train_loader = create_loaders(
        data["x_train_hsi"],
        data["x_train_lidar"],
        data["y_train"],
        args.batch_size,
        shuffle=True,
        coords=data["train_coords"],
    )
    val_loader = create_loaders(
        data["x_val_hsi"],
        data["x_val_lidar"],
        data["y_val"],
        args.batch_size,
        shuffle=False,
        coords=data["val_coords"],
    )
    test_loader = create_loaders(
        data["x_test_hsi"],
        data["x_test_lidar"],
        data["y_test"],
        args.batch_size,
        shuffle=False,
        coords=data["test_coords"],
    )

    model = build_model(args, data["n_hsi"], data["n_lidar"], data["n_classes"], device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    model_ema = ModelEMA(model, args.model_ema_decay) if args.model_ema_decay > 0 else None
    if args.warmup_epochs > 0:
        warmup = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=args.warmup_start_factor,
            total_iters=args.warmup_epochs,
        )
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs - args.warmup_epochs),
            eta_min=args.eta_min,
        )
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[args.warmup_epochs])
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.eta_min)
    class_weights = make_class_weights(data["y_train"], data["n_classes"], args.class_weight_power, device)

    logger.info(f"\n  --- Run {run_idx + 1}/{args.num_runs} (seed={seed}) ---")
    logger.info(
        f"  Train: {len(data['y_train'])}, Val: {len(data['y_val'])}, Test: {len(data['y_test'])}"
    )
    logger.info(f"  Modalities: {data['modality_a'].upper()} + {data['modality_b'].upper()}")
    logger.info(
        f"  Warm-up CE epochs: {args.warmup_epochs} | "
        f"lambda_cd={args.lambda_cd:g}, lambda_dt={args.lambda_dt:g} | "
        f"ODE steps={args.ode_steps}"
    )

    best_score = -float("inf")
    best_state = None
    best_val_metrics = None
    best_epoch = 0
    last_stats = None
    for epoch in range(1, args.epochs + 1):
        last_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            logger,
            epoch,
            args,
            class_weights=class_weights,
            spatial_aug=args.spatial_aug,
            model_ema=model_ema,
        )
        scheduler.step()
        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            eval_model = model_ema.module if model_ema is not None else model
            val_metrics = test_model(eval_model, val_loader, device, data["n_classes"], tta=args.tta)
            logger.info(
                f"[Val]  OA: {val_metrics['OA'] * 100:.2f}%, "
                f"AA: {val_metrics['AA'] * 100:.2f}%, Kappa: {val_metrics['Kappa']:.6f}"
            )
            score = val_metrics[args.selection_metric]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in eval_model.state_dict().items()}
                best_val_metrics = val_metrics.copy()
                logger.info(f"    New best Val {args.selection_metric}: {best_score:.6f} @ epoch {best_epoch}")

    selected_model = model
    if best_state is not None:
        selected_model.load_state_dict(best_state)

    if args.trainval_finetune_epochs > 0:
        logger.info(
            f"    [Train+Val Finetune] epochs={args.trainval_finetune_epochs}, "
            f"lr={args.lr * args.trainval_finetune_lr_scale:.2e}"
        )
        x_tv_hsi = np.concatenate([data["x_train_hsi"], data["x_val_hsi"]], axis=0)
        x_tv_lidar = np.concatenate([data["x_train_lidar"], data["x_val_lidar"]], axis=0)
        y_tv = np.concatenate([data["y_train"], data["y_val"]], axis=0)
        coords_tv = np.concatenate([data["train_coords"], data["val_coords"]], axis=0)
        trainval_loader = create_loaders(x_tv_hsi, x_tv_lidar, y_tv, args.batch_size, shuffle=True, coords=coords_tv)
        trainval_weights = make_class_weights(y_tv, data["n_classes"], args.class_weight_power, device)
        ft_optimizer = optim.AdamW(
            selected_model.parameters(),
            lr=args.lr * args.trainval_finetune_lr_scale,
            weight_decay=args.weight_decay,
        )
        ft_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            ft_optimizer,
            T_max=max(1, args.trainval_finetune_epochs),
            eta_min=max(1e-7, args.lr * args.trainval_finetune_lr_scale * 0.05),
        )
        for ft_epoch in range(1, args.trainval_finetune_epochs + 1):
            last_stats = train_epoch(
                selected_model,
                trainval_loader,
                ft_optimizer,
                device,
                logger,
                ft_epoch,
                args,
                class_weights=trainval_weights,
                spatial_aug=args.spatial_aug,
                model_ema=None,
                force_joint=True,
            )
            ft_scheduler.step()

    final = test_model(selected_model, test_loader, device, data["n_classes"], tta=args.tta)
    if best_val_metrics is not None:
        logger.info(
            f"    [Selected] epoch {best_epoch} | Val OA: {best_val_metrics['OA'] * 100:.2f}%, "
            f"Val AA: {best_val_metrics['AA'] * 100:.2f}%, Val Kappa: {best_val_metrics['Kappa']:.6f}"
        )
    logger.info(f"    [Test] OA: {final['OA'] * 100:.2f}%, AA: {final['AA'] * 100:.2f}%, Kappa: {final['Kappa']:.6f}")
    for i, acc in enumerate(final["per_class"]):
        logger.info(f"      Class {i + 1:02d}: {acc * 100:.2f}%")

    ckpt_path = ""
    if args.save_checkpoints:
        ckpt_path = os.path.join(
            save_dir,
            f"{args.dataset}_flow_{args.backbone}_{args.ablation}_run{run_idx + 1}_{timestamp}.pth",
        )
        torch.save(selected_model.state_dict(), ckpt_path)

    run_info = {
        "best_epoch": best_epoch,
        "best_val": best_val_metrics,
        "last_stats": last_stats,
        "checkpoint": ckpt_path,
    }
    return final, selected_model, data, run_info


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dataset", type=str, default="MUUFL", choices=["Houston", "Trento", "MUUFL", "Augsburg"])
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=tuple(ABLATION_CONFIGS),
        help="Named ablation configuration. The selected configuration overrides its relevant flags.",
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default="hsi,lidar",
        help="Two modalities for the two Flow branches. Augsburg supports hsi,lidar, hsi,sar, or lidar,sar; other datasets use hsi,lidar.",
    )
    parser.add_argument("--patch_size", type=int, default=7)
    parser.add_argument("--semantic_dim", type=int, default=128)
    parser.add_argument("--encoder_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument(
        "--backbone",
        type=canonical_backbone_name,
        default="ours",
        choices=("ours", "unet", "resnet", "vit", "vision_mamba"),
        help=(
            "Patch encoder used for both modalities. 'ours' is the original two-convolution "
            "encoder; aliases U-Net, ResNet, ViT, and Vision-Mamba are also accepted."
        ),
    )
    parser.add_argument(
        "--backbone_width",
        type=int,
        default=32,
        help="Base channel width of U-Net and ResNet. Does not affect --backbone ours.",
    )
    parser.add_argument(
        "--backbone_embed_dim",
        type=int,
        default=128,
        help="Token/state dimension of ViT and Vision Mamba. Does not affect CNN backbones.",
    )
    parser.add_argument(
        "--backbone_depth",
        type=int,
        default=2,
        help="Blocks per stage for ResNet, or number of blocks for ViT/Vision Mamba.",
    )
    parser.add_argument(
        "--backbone_heads",
        type=int,
        default=4,
        help="Number of ViT attention heads; backbone_embed_dim must be divisible by this value.",
    )
    parser.add_argument(
        "--vit_patch_size",
        type=int,
        default=1,
        help="Spatial token size for ViT; 1 preserves all pixels in a small input patch.",
    )
    parser.add_argument("--time_dim", type=int, default=128)
    parser.add_argument("--modality_dim", type=int, default=32)
    parser.add_argument("--ot_epsilon", type=float, default=0.05)
    parser.add_argument("--sinkhorn_iters", type=int, default=10)
    parser.add_argument("--lambda_p", type=float, default=0.05)
    parser.add_argument("--beta_margin", type=float, default=0.1)
    parser.add_argument("--margin_delta", type=float, default=1.0)
    parser.add_argument("--lambda0", type=float, default=0.35)
    parser.add_argument("--boundary_steps", type=int, default=10)
    parser.add_argument("--boundary_topk", type=int, default=4)
    parser.add_argument(
        "--ode_steps",
        type=int,
        default=3,
        help="Number of fixed-step midpoint ODE updates used by each modality branch.",
    )
    parser.add_argument("--t_min", type=float, default=0.0)
    parser.add_argument("--t_max", type=float, default=1.0)
    parser.add_argument("--lambda_cd", type=float, default=1.0)
    parser.add_argument(
        "--lambda_dt",
        "--lambda_bg",
        dest="lambda_dt",
        type=float,
        default=0.5,
        help="Weight of the distributional transition loss; --lambda_bg is a deprecated alias.",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--warmup_epochs", type=int, default=20, help="CE-only warm-up epochs before joint Flow Matching training")
    parser.add_argument("--warmup_start_factor", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--class_weight_power", type=float, default=0.25)
    parser.add_argument("--trainval_finetune_epochs", type=int, default=40)
    parser.add_argument("--trainval_finetune_lr_scale", type=float, default=0.1)
    parser.add_argument("--model_ema_decay", type=float, default=0.0)

    parser.add_argument("--no_spatial_aug", action="store_false", dest="spatial_aug")
    parser.add_argument("--no_tta", action="store_false", dest="tta")
    parser.add_argument("--disable_dynamic_fusion", action="store_false", dest="use_dynamic_fusion")
    parser.add_argument("--disable_ot_coupling", action="store_false", dest="use_ot_coupling")
    parser.add_argument("--disable_spatial_cost", action="store_false", dest="use_spatial_cost")
    parser.add_argument("--disable_interclass_margin", action="store_false", dest="use_interclass_margin")
    parser.set_defaults(
        spatial_aug=True,
        tta=True,
        use_dynamic_fusion=True,
        use_ot_coupling=True,
        use_spatial_cost=True,
        use_interclass_margin=True,
    )

    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--selection_metric", type=str, default="OA", choices=["OA", "AA", "Kappa"])
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=255)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--save_checkpoints", action="store_true", default=True)
    return parser


def validate_backbone_args(parser: argparse.ArgumentParser, args) -> None:
    """Fail early for invalid architecture settings instead of during training."""
    if args.backbone_width < 1:
        parser.error("--backbone_width must be a positive integer.")
    if args.backbone_embed_dim < 1:
        parser.error("--backbone_embed_dim must be a positive integer.")
    if args.backbone_depth < 1:
        parser.error("--backbone_depth must be a positive integer.")
    if args.backbone_heads < 1:
        parser.error("--backbone_heads must be a positive integer.")
    if args.vit_patch_size < 1:
        parser.error("--vit_patch_size must be a positive integer.")
    if args.backbone == "vit":
        if args.vit_patch_size > args.patch_size:
            parser.error("--vit_patch_size cannot exceed --patch_size when --backbone vit is used.")
        if args.backbone_embed_dim % args.backbone_heads != 0:
            parser.error("--backbone_embed_dim must be divisible by --backbone_heads for ViT.")


def main():
    parser = argparse.ArgumentParser(
        description="Class-Structured OT Flow Matching for HSI-LiDAR classification"
    )
    add_common_args(parser)
    parser.add_argument("--gen_map", action="store_true", help="Save a classification map from the best run.")
    args = parser.parse_args()
    validate_backbone_args(parser, args)
    apply_ablation_config(args)
    selected_modalities = parse_modalities(args.modalities)
    args.modalities = ",".join(selected_modalities)

    if args.device.startswith("cuda"):
        gpu_id = args.device.split(":")[-1] if ":" in args.device else "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        args.device = "cuda:0"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.dataset}_flow_{args.backbone}_{args.ablation}_{timestamp}"
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result", run_name)
    os.makedirs(save_dir, exist_ok=True)
    logger, log_path = setup_logger(save_dir, f"{args.dataset}_{args.backbone}_{args.ablation}", timestamp)

    logger.info("=" * 72)
    logger.info("Class-Structured OT Flow Matching Configuration")
    logger.info("=" * 72)
    logger.info(f"  Backbone:                    {args.backbone}")
    logger.info(f"  Ablation:                    {args.ablation}")
    logger.info(f"  Ablation description:        {args.ablation_description}")
    logger.info(f"  Ablation overrides:          {args.ablation_overrides}")
    for k, v in vars(args).items():
        if k in {"ablation_description", "ablation_overrides"}:
            continue
        logger.info(f"  {k:28s}: {v}")
    logger.info("=" * 72)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tmp_data = prepare_data(args.dataset, args.data_path, args.patch_size, seed=args.seed, modalities=args.modalities)
    temp_model = build_model(args, tmp_data["n_hsi"], tmp_data["n_lidar"], tmp_data["n_classes"], device)
    n_params = count_parameters(temp_model)
    sample_hsi = torch.randn(1, tmp_data["n_hsi"], args.patch_size, args.patch_size, device=device)
    sample_lidar = torch.randn(1, tmp_data["n_lidar"], args.patch_size, args.patch_size, device=device)
    flops = measure_flops(temp_model, sample_hsi, sample_lidar)
    inf_time = measure_inference_time(temp_model, sample_hsi, sample_lidar, str(device), tta=args.tta)
    logger.info(f"  Trainable Params: {format_params(n_params)} ({n_params:,})")
    logger.info(f"  FLOPs:            {format_flops(flops)} ({flops:,})")
    logger.info(f"  Inference Time:   {inf_time:.2f} ms")
    logger.info("=" * 72)
    del temp_model, tmp_data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    start = time.time()
    all_oa, all_aa, all_kappa, all_per_class = [], [], [], []
    best_model, best_oa = None, -1.0
    best_map_inputs = None
    for run in range(args.num_runs):
        metrics, model, data, _info = run_single_experiment(
            args, run, timestamp, logger, save_dir, include_map_inputs=args.gen_map
        )
        all_oa.append(metrics["OA"])
        all_aa.append(metrics["AA"])
        all_kappa.append(metrics["Kappa"])
        all_per_class.append(metrics["per_class"])
        if metrics["OA"] > best_oa:
            best_oa = metrics["OA"]
            best_model = copy.deepcopy(model).cpu()
            best_map_inputs = data.get("map_inputs")

    oa_mean, oa_std = np.mean(all_oa), np.std(all_oa)
    aa_mean, aa_std = np.mean(all_aa), np.std(all_aa)
    kappa_mean, kappa_std = np.mean(all_kappa), np.std(all_kappa)
    pc_mean = np.mean(all_per_class, axis=0)
    pc_std = np.std(all_per_class, axis=0)

    logger.info("\n" + "=" * 72)
    logger.info(
        f"[Final Results] {args.dataset} | backbone={args.backbone} | ablation={args.ablation} "
        f"({args.num_runs} runs)"
    )
    logger.info("=" * 72)
    logger.info(f"  OA:    {oa_mean * 100:.2f}% ± {oa_std * 100:.2f}%")
    logger.info(f"  AA:    {aa_mean * 100:.2f}% ± {aa_std * 100:.2f}%")
    logger.info(f"  Kappa: {kappa_mean:.6f} ± {kappa_std:.6f}")
    logger.info("-" * 72)
    for i in range(len(pc_mean)):
        logger.info(f"  Class {i + 1:02d}: {pc_mean[i] * 100:.2f}% ± {pc_std[i] * 100:.2f}%")
    logger.info(f"  Total Time: {time.time() - start:.1f}s")
    logger.info("=" * 72)

    result_path = os.path.join(
        save_dir,
        f"{args.dataset}_flow_{args.backbone}_{args.ablation}_result_{timestamp}.mat",
    )
    sio.savemat(result_path, {
        "oa_mean": oa_mean,
        "oa_std": oa_std,
        "aa_mean": aa_mean,
        "aa_std": aa_std,
        "kappa_mean": kappa_mean,
        "kappa_std": kappa_std,
        "per_class_mean": pc_mean,
        "per_class_std": pc_std,
        "all_oa": np.array(all_oa),
        "all_aa": np.array(all_aa),
        "all_kappa": np.array(all_kappa),
        "params": n_params,
        "flops": flops,
        "inference_ms": inf_time,
        "modalities": np.array(selected_modalities, dtype="U16"),
        "backbone": np.array(args.backbone, dtype="U32"),
        "backbone_width": args.backbone_width,
        "backbone_embed_dim": args.backbone_embed_dim,
        "backbone_depth": args.backbone_depth,
        "backbone_heads": args.backbone_heads,
        "vit_patch_size": args.vit_patch_size,
        "ablation": np.array(args.ablation, dtype="U32"),
        "lambda_cd": args.lambda_cd,
        "lambda_dt": args.lambda_dt,
        "ode_steps": args.ode_steps,
        "use_dynamic_fusion": int(args.use_dynamic_fusion),
        "use_ot_coupling": int(args.use_ot_coupling),
        "use_spatial_cost": int(args.use_spatial_cost),
        "use_interclass_margin": int(args.use_interclass_margin),
    })
    logger.info(f"[Saved] MAT result: {result_path}")

    if best_model is not None:
        best_path = os.path.join(
            save_dir,
            f"{args.dataset}_flow_{args.backbone}_{args.ablation}_best_{timestamp}.pth",
        )
        torch.save(best_model.state_dict(), best_path)
        logger.info(f"[Saved] Best model: {best_path}")
        if best_map_inputs is not None:
            from visual import generate_classification_map

            map_path = os.path.join(save_dir, f"{args.dataset}_flow_{args.backbone}_{args.ablation}_map_{timestamp}.png")
            generate_classification_map(
                best_model.to(device),
                *best_map_inputs,
                dataset_name=args.dataset,
                patch_size=args.patch_size,
                save_path=map_path,
                device=device,
            )
            logger.info(f"[Saved] Classification map: {map_path}")

    logger.info(f"[Saved] Log: {log_path}")
    logger.info("[Done] Flow Matching experiments completed.")


if __name__ == "__main__":
    main()
