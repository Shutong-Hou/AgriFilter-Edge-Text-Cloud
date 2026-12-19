"""reproduce_minimal 端到端 Demo（S2，CPU 可跑）。

加载若干 PV 图 → SAF 过滤 → CSC 分类 → 构建 L4 载荷 →（可选）云端 LLM 诊断。
CPU 5 分钟跑通。LLM 部分可选（无 GPU/vLLM 时跳过，仅输出压缩载荷）。

过滤口径与论文一致：SAF 以病害概率 p=probs[:,1] > τ*=0.66 放行上传，
p≤τ* 判健康、本地拦截不上传；u 仅作为载荷元数据（不作门控）。

用法: python -m src.experiments.reproduce_minimal_demo --images data/minimal --csc ... --saf ... --kg ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from ..utils.io import project_path
from ..data.datasets import PlantDataset, default_eval_transform
from ..inference.saf_csc_infer import load_saf_ckpt, load_csc_ckpt, saf_infer, csc_infer
from ..inference.pipeline import build_prompt
from ..kg.kg import KG
from .common import load_pv_classes

# dev 集扫描冻结的 SAF 阈值：满足漏检率≤1% 的最大 τ（与论文 τ*=0.66 一致）
TAU_STAR = 0.66


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/minimal")
    ap.add_argument("--csc", default="models/csc_seed43.pt")
    ap.add_argument("--saf", default="models/saf_seed43.pt")
    ap.add_argument("--kg", default="configs/kg/kg.json")
    ap.add_argument("--llm", default=None, help="可选：LLM 模型目录")
    args = ap.parse_args()

    classes = load_pv_classes()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    img_dir = Path(args.images)
    n_imgs = sum(1 for p in img_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if n_imgs == 0:
        print(f"[reproduce] data 目录为空（{img_dir}）：请按 data/README.txt 放入自己的 PlantVillage 图像后再运行。")
        return
    print(f"[reproduce] 读取 {n_imgs} 张图")
    ds = PlantDataset(img_dir, transform=default_eval_transform(), class_to_idx=class_to_idx)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)

    saf = load_saf_ckpt(Path(args.saf), n_classes=2)
    csc = load_csc_ckpt(Path(args.csc), n_classes=len(classes))
    kg_path = Path(args.kg)
    if not kg_path.is_absolute() and not kg_path.exists():
        kg_path = project_path(args.kg)
    kg = KG.load(kg_path)
    kg_desc = kg.descriptions_map()

    sp = saf_infer(saf, loader)
    cp = csc_infer(csc, loader, topk=5)
    print("=" * 60)
    released = []
    for i in range(len(sp["paths"])):
        p_disease = sp["probs"][i, 1].item()   # 病害概率 probs[:,1]（E1 过滤口径）
        u = sp["u"][i].item()                  # 不确定性 u：仅作载荷元数据
        passed = p_disease > TAU_STAR
        routed = "放行上传云端" if passed else "本地拦截（判健康，不上传）"
        print(f"[{Path(sp['paths'][i]).name}] p(病害)={p_disease:.3f}  u={u:.3f}  → {routed}  (τ*={TAU_STAR})")
        if passed:
            top3 = [(classes[cp["topk_idx"][i][k].item()], cp["probs"][i][cp["topk_idx"][i][k]].item()) for k in range(3)]
            print(f"    Top-3: {[(c, round(p,3)) for c,p in top3]}")
            print(f"    L4 载荷 token 数: {len(build_prompt('L4', classes, top3, u, kg_desc).split())}")
            released.append((top3, u))
    print("=" * 60)
    if args.llm and released:
        from ..inference.llm_client import get_llm_client
        client = get_llm_client(args.llm).load()
        prompts = [build_prompt("L4", classes, top3, u, kg_desc) for top3, u in released]
        items = client.generate(prompts, temperature=0.0, guided=True)
        for it in items:
            print("LLM 诊断:", (it.parsed or {}).get("diagnosis"))


if __name__ == "__main__":
    main()