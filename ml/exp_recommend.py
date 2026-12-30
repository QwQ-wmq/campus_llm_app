"""推荐算法多种子重复评测: 检验各模型指标在不同数据留出划分下的稳定性。

用法:
  python ml/exp_recommend.py

对每个随机种子, 用 train._leave_out 重新划分训练/测试交互, 复用 recommend.py 的
P@10 / R@10 / 冷启动 P@10 指标函数; 模型参数(除初始化种子跟随当前种子外)与
train.run_recommend 保持一致。结果写入 reports/recommend_multi.json 与 .md。
"""
import json
import os
import time

import numpy as np

import data as D
import recommend as RC
import train as T

SEEDS = (42, 1, 2)
EPOCHS = 40
REPORT_DIR = "reports"


def _build_data():
    d = D.load_all("data")
    n_users, n_items = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_users, n_items)
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_users):
        W[a, b] = W[b, a] = w
    return R, W


def _eval_once(R, W, seed):
    """在给定种子划分上评测四个模型, 返回 {model: {metric: value}}。"""
    Rtr, Rte = T._leave_out(R, seed=seed)
    # 模型超参与 train.run_recommend 对齐; MF/SocialMF 的初始化种子随评测种子变化
    models = [
        ("popularity", RC.Popularity()),
        ("itemknn", RC.ItemKNN(topk=30)),
        ("mf", RC.MF(k=16, epochs=EPOCHS, seed=seed)),
        ("socialmf", RC.SocialMF(k=16, epochs=EPOCHS, alpha=0.6, seed=seed)),
    ]
    out = {}
    for name, model in models:
        model.fit(Rtr) if name != "socialmf" else model.fit(Rtr, W)
        S = model.score(Rtr)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        out[name] = {
            "p@10": RC.precision_at_k(Rtr, Rte, S, 10),
            "r@10": RC.recall_at_k(Rtr, Rte, S, 10),
            "cold_p@10": cp,
            "cold_users": nc,
        }
    return out


def main():
    t0 = time.time()
    R, W = _build_data()
    per_seed = []
    for s in SEEDS:
        res = _eval_once(R, W, s)
        per_seed.append({"seed": s, "results": res})
        print(f"seed={s} done")
    names = ["popularity", "itemknn", "mf", "socialmf"]
    summary = {}
    for name in names:
        entry = {"metrics": {}}
        for metric in ("p@10", "r@10", "cold_p@10"):
            vals = np.array([ps["results"][name][metric] for ps in per_seed], dtype=float)
            entry["metrics"][metric] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=1)), 4),
            }
        entry["cold_users"] = int(per_seed[0]["results"][name]["cold_users"])
        summary[name] = entry
    total_sec = round(time.time() - t0, 1)
    out = {
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "std_ddof": 1,
        "note": ("每个种子用 train._leave_out(seed=seed) 重新按用户 8:2 留出交互, "
                 "MF/SocialMF 的初始化种子同步设为该种子; 表中均值/标准差为 3 个种子的"
                 "均值与样本标准差(ddof=1); 冷启动指训练集交互数 < 3 的用户。"),
        "total_sec": total_sec,
        "summary": summary,
        "per_seed": per_seed,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/recommend_multi.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = [
        "# 推荐算法多种子对比(按用户 8:2 留出)",
        "",
        f"- 随机种子: {', '.join(str(s) for s in SEEDS)}（共 {len(SEEDS)} 个）",
        "- 每个种子用 `train._leave_out(seed=seed)` 重新划分训练/测试集，"
        "MF/SocialMF 初始化种子同步取该种子，其余超参与 `train.run_recommend` 一致"
        f"（k=16, epochs={EPOCHS}, alpha=0.6）",
        "- 表中数值为 3 个种子的均值 ± 样本标准差(ddof=1)，指标由 `recommend.py` 的 "
        "`precision_at_k` / `recall_at_k` / `cold_start_users` 计算",
        "- 冷启动用户：训练集交互数 < 3 的用户",
        "",
        "| 算法 | P@10 (mean±std) | R@10 (mean±std) | 冷启动 P@10 (mean±std) | 冷启动用户数 |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        m = summary[name]["metrics"]
        md.append(
            f"| {name} "
            f"| {m['p@10']['mean']:.4f} ± {m['p@10']['std']:.4f} "
            f"| {m['r@10']['mean']:.4f} ± {m['r@10']['std']:.4f} "
            f"| {m['cold_p@10']['mean']:.4f} ± {m['cold_p@10']['std']:.4f} "
            f"| {summary[name]['cold_users']} |"
        )
    md += ["", "## 各种子明细", "",
           "| 种子 | 算法 | P@10 | R@10 | 冷启动 P@10 |",
           "|---|---|---|---|---|"]
    for ps in per_seed:
        for name in names:
            r = ps["results"][name]
            md.append(f"| {ps['seed']} | {name} | {r['p@10']:.4f} | {r['r@10']:.4f} "
                      f"| {r['cold_p@10']:.4f} |")
    md += ["", f"- 总耗时: {total_sec}s"]
    with open(f"{REPORT_DIR}/recommend_multi.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"done -> {REPORT_DIR}/recommend_multi.json ({total_sec}s)")


if __name__ == "__main__":
    main()
