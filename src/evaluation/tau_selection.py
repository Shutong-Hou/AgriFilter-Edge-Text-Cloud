"""τ* 冻结协议（论文 Eq. tau）。dev 集扫描 τ∈[0,1]（步长 0.01），
按"漏检率≤1% 选最大 τ"冻结。

决策分是 SAF 的病害概率 p=probs[:,1]（非 EDL 的 u；u 仅作 L3/L4 载荷元数据，不参与门控）。
p>τ* → 判病害放行上传云端；p≤τ* → 判健康本地拦截。漏检率 = 实际病害但 p≤τ* 的比例。
选满足漏检率≤cap 的最大 τ：在保证不漏检≥99% 的前提下尽量少放行健康样本。
红线12：τ* 只能由 dev 集产生并全局冻结；验证/跨域集只应用不调优；报 τ*±0.05 领域敏感性。
"""
from __future__ import annotations

import numpy as np

from ..utils.io import load_yaml, project_path

CFG = load_yaml(project_path("configs", "eval_config.yaml"))["tau"]


def select_tau(
    dev_p: np.ndarray,
    dev_y: np.ndarray,   # 二分类标签：1=病害(放行)，0=健康
    miss_rate_cap: float | None = None,
    step: float | None = None,
) -> dict:
    """按漏检率≤cap 选最大 τ 冻结。

    dev_p 为 SAF 病害概率 p=probs[:,1]（越大越可能病害）。
    漏检率 = 被 p≤τ 判为健康但实际为病害的比例（在病害样本上计算）。
    返回 {"tau_star", "miss_rate_at_tau", "working_curve"}。

    选"最大 τ"：在保证漏检率≤cap 的前提下尽可能少放行（τ 越大被判病害越少）。
    """
    cap = miss_rate_cap if miss_rate_cap is not None else CFG["miss_rate_cap"]
    step = step if step is not None else CFG["search_step"]
    p = np.asarray(dev_p)
    y = np.asarray(dev_y)
    curve = []
    tau_star = None
    for tau in np.arange(0.0, 1.0 + 1e-9, step):
        pred_diseased = p > tau          # p>τ 判为病害(放行上传)
        # 漏检：实际病害但被判为健康
        miss_idx = (y == 1) & (~pred_diseased)
        miss_rate = miss_idx.sum() / max(1, (y == 1).sum())
        curve.append({"tau": float(tau), "miss_rate": float(miss_rate)})
        if miss_rate <= cap:
            tau_star = float(tau)  # 保留最后一个（最大）满足约束的 τ
    if tau_star is None:
        tau_star = 1.0  # 无法满足，取上限（如实报）
    return {
        "tau_star": tau_star,
        "miss_rate_cap": cap,
        "miss_rate_at_tau_star": next(c["miss_rate"] for c in curve if abs(c["tau"] - tau_star) < step / 2),
        "working_curve": curve,
    }


def apply_tau(p: np.ndarray, tau_star: float) -> np.ndarray:
    """应用冻结 τ*：返回是否判为病害/放行（p>τ* → True）。"""
    return np.asarray(p) > tau_star


def sensitivity_neighborhood(p: np.ndarray, y: np.ndarray, tau_star: float, window: float | None = None) -> dict:
    """τ*±window 邻域敏感性。"""
    w = window if window is not None else CFG["sensitivity_window"]
    out = {}
    for tau in [tau_star - w, tau_star, tau_star + w]:
        pred = apply_tau(p, tau)
        miss = ((y == 1) & (~pred)).sum() / max(1, (y == 1).sum())
        out[round(float(tau), 3)] = float(miss)
    return out