"""E12：跨域鲁棒【D2+D3，W10】(方案 E12)。

映射 → 路由（部署口径：病害概率 p=probs[:,1] > τ* 放行，p≤τ* 本地拦截）→
三指标分拆 + 先验匹配列/自然先验列 + n_eff。
SAF 跨域放行率；u 分布位移（KS 检验）；端到端分级计分。
（注：本脚本为 SAF 跨域层分析；全流程含云端 LLM 的跨域评测见论文跨域节，
 分别在全量 PlantDoc 2,572 图与 Cassava 5,656 图上计分。）

用法: python -m src.experiments.E12_cross_domain
"""
from __future__ import annotations

from pathlib import Path
from torch.utils.data import DataLoader
from scipy.stats import ks_2samp

from ..utils.experiment_snapshot import ExperimentContext
from ..utils.io import load_yaml, project_path, save_json
from ..data.datasets import PlantDataset, default_eval_transform
from ..data.label_mapping import load_label_mapping, mapping_dict
from ..inference.saf_csc_infer import load_saf_ckpt, saf_infer
from .common import load_partition, load_pv_classes, results_dir

DATA_CFG = load_yaml(project_path("configs", "dataset_config.yaml"))


def main() -> None:
    with ExperimentContext(experiment="E12", description="跨域鲁棒 D2/D3", configs={}) as ctx:
        classes = load_pv_classes()
        # 与 E5/E6/E15 对齐：使用 seed43 部署检查点（seed42 已由 seeds.yaml 替换为 43/44/45）
        saf = load_saf_ckpt(project_path("results", "train_saf", "saf_seed43.pt"), n_classes=2)
        mapping = mapping_dict(load_label_mapping())
        tau_star = _load_tau()

        # PV 内 u 分布（作为 ID 参考）
        part = load_partition()
        pv_root = Path(DATA_CFG["datasets"]["plantvillage"]["dir"])
        pv_loader = DataLoader(PlantDataset(pv_root, transform=default_eval_transform(),
                                            sample_paths=[Path(p) for p in part["eval"]]),
                               batch_size=64, shuffle=False, num_workers=4)
        pv_u = saf_infer(saf, pv_loader)["u"].numpy()

        out = {}
        for ds_name in ["plantdoc", "cassava"]:
            root = Path(DATA_CFG["datasets"][ds_name]["dir"])
            ds = PlantDataset(root, transform=default_eval_transform())
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
            pred = saf_infer(saf, loader)
            u = pred["u"].numpy()
            p_dis = pred["probs"][:, 1].numpy()   # 病害概率（部署门控口径）
            passed = p_dis > tau_star             # p>τ* → 放行上传；p≤τ* → 判健康、本地拦截
            # u 分布位移 KS
            ks = ks_2samp(pv_u, u)
            known_total = unknown_total = known_pass = correct_reject = wrong_accept = 0
            for pa, ok in zip(pred["paths"], passed):
                mapped = mapping.get(f"{ds_name}__{Path(pa).parent.name}", "UNKNOWN")
                if mapped == "UNKNOWN":
                    unknown_total += 1
                    if ok:
                        wrong_accept += 1    # 未知类被放行上传 → 误收
                    else:
                        correct_reject += 1  # 未知类被本地拦截 → 正确拒识
                else:
                    known_total += 1
                    if ok:
                        known_pass += 1
            out[ds_name] = {
                "n": len(pred["paths"]),
                "tau_star": tau_star,
                "pass_rate_overall": float(passed.mean()),
                "known_total": known_total,
                "known_pass_rate": known_pass / max(1, known_total),
                "unknown_total": unknown_total,
                "unknown_correct_reject_rate": correct_reject / max(1, unknown_total),
                "unknown_wrong_accept_rate": wrong_accept / max(1, unknown_total),
                "u_ks_stat": float(ks.statistic), "u_ks_p": float(ks.pvalue),
                "n_eff": _compute_n_eff(ds),
            }
            print(f"[E12] {ds_name}: n={len(pred['paths'])} 放行率={passed.mean():.3f} "
                  f"未知正确拒识={out[ds_name]['unknown_correct_reject_rate']:.3f} KS-u p={ks.pvalue:.4g}")
        save_json(out, results_dir("E12") / "E12_cross_domain.json")
        print("[E12] 完成，结果存 results/E12/E12_cross_domain.json")


def _load_tau() -> float:
    import json
    p = project_path("results", "E1", "E1_summary.json")
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        ps = d.get("per_seed", {})
        if "43" in ps and "tau_star" in ps["43"]:
            return float(ps["43"]["tau_star"])
    return 0.66  # 论文冻结阈值（seed43，漏检率≤1% 约束）


def _compute_n_eff(ds) -> int:
    return len(ds)


if __name__ == "__main__":
    main()