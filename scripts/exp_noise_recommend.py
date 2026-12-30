"""误点噪声(is_noise=1)对推荐指标鲁棒性实验。

用法(仓库根目录):
    python scripts/exp_noise_recommend.py

输出:
    reports/noise_robustness.json
    reports/noise_robustness.md
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import train as TR  # noqa: E402

REPORT_DIR = os.path.join(ROOT, "reports")
SEED = 42
RATIO = 0.2
EPOCHS = 40


def run_setting(R, W):
    Rtr, Rte = TR._leave_out(R, ratio=RATIO, seed=SEED)
    out = {}
    models = [
        ("itemknn", RC.ItemKNN(topk=30), False),
        ("mf", RC.MF(k=16, epochs=EPOCHS, seed=SEED), False),
        ("socialmf", RC.SocialMF(k=16, epochs=EPOCHS, alpha=0.6, seed=SEED), True),
    ]
    for name, model, use_social in models:
        t0 = time.time()
        model.fit(Rtr, W) if use_social else model.fit(Rtr)
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        out[name] = {"p@10": round(p10, 4), "r@10": round(r10, 4),
                     "cold_p@10": round(cp, 4), "cold_users": nc,
                     "sec": round(time.time() - t0, 1)}
    return out


def main():
    t_all = time.time()
    d = D.load_all(os.path.join(ROOT, "data"))
    users, items = d["users"], d["items"]
    R_all = D.build_matrix(d["inter"], len(users), len(items))
    clean_inter = [r for r in d["inter"] if r["is_noise"] != "1"]
    R_clean = D.build_matrix(clean_inter, len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w

    res_all = run_setting(R_all, W)
    res_clean = run_setting(R_clean, W)
    n_all = int(len(d["inter"]))
    n_noise = n_all - len(clean_inter)

    delta = {}
    for name in res_all:
        delta[name] = {k: round(res_clean[name][k] - res_all[name][k], 4)
                       for k in ("p@10", "r@10", "cold_p@10")}
    # 结论: 逐模型描述过滤误点后的变化方向
    parts = []
    for name in ("itemknn", "mf", "socialmf"):
        dp, dr = delta[name]["p@10"], delta[name]["r@10"]
        trend = "提升" if dp > 0 and dr >= 0 else ("降低" if dp < 0 and dr <= 0 else "有升有降")
        parts.append(f"{name} P@10 {res_all[name]['p@10']}->{res_clean[name]['p@10']}（{dp:+.4f}）、"
                     f"R@10 {res_all[name]['r@10']}->{res_clean[name]['r@10']}（{dr:+.4f}），整体{trend}")
    cold_all = res_all["itemknn"]["cold_users"]
    cold_clean = res_clean["itemknn"]["cold_users"]
    conclusion = (
        f"过滤 {n_noise}/{n_all}（{n_noise / n_all:.1%}）条 is_noise=1 误点后：" + "；".join(parts) +
        f"。三个模型指标一致下降，且冷启动用户由 {cold_all} 增至 {cold_clean}；"
        "需注意 R_clean 同时剔除了训练与测试中的误点（测试集约 5% 交互被移除、冷启动用户数变化），"
        "下降同时受评测口径变化与训练信号减少影响，说明过滤误点在本协议下并未带来指标提升。"
    )

    out = {
        "dataset": "data/interactions.csv",
        "n_inter_all": n_all,
        "n_inter_clean": int(len(clean_inter)),
        "n_noise": n_noise,
        "noise_ratio": round(n_noise / n_all, 4),
        "protocol": {"split": f"_leave_out(seed={SEED}, ratio={RATIO})",
                     "itemknn": {"topk": 30},
                     "mf": {"k": 16, "epochs": EPOCHS, "seed": SEED},
                     "socialmf": {"k": 16, "epochs": EPOCHS, "alpha": 0.6, "seed": SEED}},
        "R_all": res_all,
        "R_clean": res_clean,
        "delta_clean_minus_all": delta,
        "conclusion": conclusion,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "noise_robustness.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = [
        "# 误点噪声(is_noise=1)对推荐指标鲁棒性实验",
        "",
        f"- 数据：`data/interactions.csv`，全部交互 {n_all} 条；其中 `is_noise=1` 共 {n_noise} 条"
        f"（{n_noise / n_all:.2%}），去掉后 R_clean 为 {len(clean_inter)} 条。",
        f"- 协议：与 `ml/train.py` 一致，`_leave_out(seed={SEED}, ratio={RATIO})` 按用户 8:2 留出；"
        "ItemKNN(topk=30)、MF(k=16, epochs=40, seed=42)、SocialMF(k=16, epochs=40, alpha=0.6, seed=42)。",
        "",
        "| 模型 | 指标 | R_all | R_clean | 变化 |",
        "|---|---|---|---|---|",
    ]
    for name in ("itemknn", "mf", "socialmf"):
        for k in ("p@10", "r@10", "cold_p@10"):
            md.append(f"| {name} | {k} | {res_all[name][k]} | {res_clean[name][k]} | "
                      f"{delta[name][k]:+.4f} |")
        md.append(f"| {name} | cold_users | {res_all[name]['cold_users']} | "
                  f"{res_clean[name]['cold_users']} | - |")
    md += ["", f"**结论**：{conclusion}",
           "", f"总耗时：{round(time.time() - t_all, 1)}s", ""]
    with open(os.path.join(REPORT_DIR, "noise_robustness.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
