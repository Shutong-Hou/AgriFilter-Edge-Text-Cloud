"""SAF/CSC 图像模型推理（批量预测 + u 输出）。"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..models.saf import SAF
from ..models.csc import CSC
from ..data.datasets import PlantDataset, default_eval_transform
from ..utils.io import project_path


def resolve_ckpt(ckpt: Path | str) -> Path:
    """定位检查点：优先给定路径（如训练产出的 results/train_*/），
    缺失时回退到仓库随附的部署检查点 models/<同名文件>。"""
    p = Path(ckpt)
    if p.exists():
        return p
    alt = project_path("models", p.name)
    return alt if alt.exists() else p


@torch.no_grad()
def saf_infer(model: SAF, loader: DataLoader) -> dict:
    """返回 {probs, u, pred_class(病害/健康), pred_binary, paths, targets}。"""
    device = next(model.parameters()).device
    model.eval()
    probs, u, pred_bin = [], [], []
    paths, targets = [], []
    for x, y, p in loader:
        x = x.to(device)
        out = model(x)
        probs.append(out["probs"].cpu())
        u.append(out["u"].cpu())
        pred_bin.append(out["probs"].argmax(-1).cpu())
        paths.extend(p)
        targets.extend(y.tolist())
    return {
        "probs": torch.cat(probs),
        "u": torch.cat(u),
        "pred_binary": torch.cat(pred_bin),
        "paths": paths,
        "targets": targets,
    }


@torch.no_grad()
def csc_infer(model: CSC, loader: DataLoader, topk: int = 5) -> dict:
    """返回 {probs, topk_idx, top1, paths, targets}。"""
    device = next(model.parameters()).device
    model.eval()
    probs_list, paths, targets = [], [], []
    for x, y, p in loader:
        x = x.to(device)
        out = model.predict_dict(x)
        probs_list.append(out["probs"].cpu())
        paths.extend(p)
        targets.extend(y.tolist())
    probs = torch.cat(probs_list)
    topk_idx = torch.topk(probs, k=min(topk, probs.shape[1]), dim=-1).indices
    return {
        "probs": probs,
        "topk_idx": topk_idx,
        "top1": topk_idx[:, 0],
        "paths": paths,
        "targets": targets,
    }


def load_saf_ckpt(ckpt: Path, **kwargs) -> SAF:
    """加载 SAF 检查点。权重全部来自 ckpt，故默认不下载 ImageNet 预训练权重。"""
    kwargs.setdefault("pretrained", False)
    m = SAF(**kwargs)
    m.load_state_dict(torch.load(resolve_ckpt(ckpt), map_location="cpu"))
    return m


def load_csc_ckpt(ckpt: Path, n_classes: int = 38, **kwargs) -> CSC:
    """加载 CSC 检查点。权重全部来自 ckpt，故默认不下载 ImageNet 预训练权重。"""
    kwargs.setdefault("pretrained", False)
    m = CSC(n_classes=n_classes, **kwargs)
    m.load_state_dict(torch.load(resolve_ckpt(ckpt), map_location="cpu"))
    return m


def make_loader(sample_paths: list[str], class_to_idx: dict, batch_size: int = 64):
    ds = PlantDataset(Path(sample_paths[0]).parent.parent if sample_paths else ".",
                      transform=default_eval_transform(),
                      sample_paths=[Path(p) for p in sample_paths],
                      class_to_idx=class_to_idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)