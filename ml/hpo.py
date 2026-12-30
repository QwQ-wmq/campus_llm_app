"""超参数搜索实验: 逻辑回归(网格) + K-Means(多随机种子网格), 输出搜索日志与收敛曲线数据。

用法:
  python ml/hpo.py
输出:
  reports/hpo_logreg.json / .md
  reports/hpo_kmeans.json / .md
"""
import json
import os
import time

import numpy as np

import cluster
import data as D
import supervised as SV

REPORT_DIR = "reports"
SEED_SPLIT = 7


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def macro_f1(y, p):
    f1s = []
    for c in sorted(set(y)):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def run_logreg(d):
    X, y, _, _ = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=SEED_SPLIT)
    tr, va = D.train_test_split(tr, 0.2, seed=SEED_SPLIT)
    rows = []
    for lr in (0.05, 0.2, 0.5):
        for l2 in (0.001, 0.01, 0.1, 1.0):
            for epochs in (100, 400):
                t0 = time.time()
                m = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2).fit(X[tr], y[tr])
                hist = m.loss_history_
                pts = [round(hist[i], 6) for i in range(0, len(hist), 10)]
                conv = next((i + 1 for i in range(10, len(hist))
                             if abs(hist[i] - hist[i - 10]) < 1e-4), len(hist))
                rows.append({
                    "lr": lr, "l2": l2, "epochs": epochs,
                    "train_f1": round(macro_f1(y[tr], m.predict(X[tr])), 4),
                    "val_f1": round(macro_f1(y[va], m.predict(X[va])), 4),
                    "test_f1": round(macro_f1(y[te], m.predict(X[te])), 4),
                    "final_loss": round(hist[-1], 6),
                    "converge_epoch": int(conv),
                    "sec": round(time.time() - t0, 2),
                    "loss_curve": pts,
                })
    by_val = sorted(rows, key=lambda r: (-r["val_f1"], r["sec"]))
    by_test = sorted(rows, key=lambda r: -r["test_f1"])
    best = by_val[0]
    out = {"split": {"train": len(tr), "val": len(va), "test": len(te)},
           "seed_split": SEED_SPLIT,
           "best_by_val": {k: best[k] for k in ("lr", "l2", "epochs", "val_f1", "test_f1")},
           "best_by_test": {k: by_test[0][k] for k in ("lr", "l2", "epochs", "val_f1", "test_f1")},
           "grid": sorted(rows, key=lambda r: (r["epochs"], r["lr"], r["l2"]))}
    _dump("hpo_logreg", out)
    lines = ["# 逻辑回归超参数搜索(网格)", "",
             f"划分: train {len(tr)} / val {len(va)} / test {len(te)}, seed={SEED_SPLIT}", "",
             "| lr | l2 | epochs | train_f1 | val_f1 | test_f1 | final_loss | converge_epoch | sec |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in by_val[:12]:
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['train_f1']} | {r['val_f1']} "
                     f"| {r['test_f1']} | {r['final_loss']} | {r['converge_epoch']} | {r['sec']} |")
    b = out["best_by_val"]
    lines += ["", f"按验证集选参: lr={b['lr']}, l2={b['l2']}, epochs={b['epochs']} "
                  f"(val_f1={b['val_f1']}, test_f1={b['test_f1']})", ""]
    _md("hpo_logreg", lines)
    return out


def run_kmeans(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    rows = []
    for k in (2, 3, 4, 5, 6, 8):
        for seed in (42, 1, 2):
            labels, _, inertia, hist = cluster.kmeans(X, k, seed, return_history=True)
            rows.append({
                "k": k, "seed": seed,
                "silhouette": round(cluster.silhouette(X, labels), 4),
                "inertia": round(float(inertia), 2),
                "iters": len(hist),
                "inertia_curve": [round(v, 2) for v in hist],
            })
    summary = []
    for k in (2, 3, 4, 5, 6, 8):
        grp = [r for r in rows if r["k"] == k]
        sil = [r["silhouette"] for r in grp]
        summary.append({"k": k, "sil_mean": round(float(np.mean(sil)), 4),
                        "sil_std": round(float(np.std(sil)), 4),
                        "inertia_mean": round(float(np.mean([r["inertia"] for r in grp])), 2),
                        "iters_mean": round(float(np.mean([r["iters"] for r in grp])), 1)})
    best = max(summary, key=lambda s: (s["sil_mean"], -s["sil_std"]))
    out = {"summary": summary, "best_k": best["k"], "best_sil_mean": best["sil_mean"],
           "trials": rows}
    _dump("hpo_kmeans", out)
    _md("hpo_kmeans", ["# K-Means 超参数搜索(多种子)", "",
                       "| k | silhouette(mean) | silhouette(std) | inertia(mean) | iters(mean) |",
                       "|---|---|---|---|---|"] +
        [f"| {s['k']} | {s['sil_mean']} | {s['sil_std']} | {s['inertia_mean']} | {s['iters_mean']} |"
         for s in summary] +
        ["", f"最优 k={best['k']} (silhouette={best['sil_mean']}, std={best['sil_std']})", ""])
    return out


def main():
    d = D.load_all("data")
    run_logreg(d)
    run_kmeans(d)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()
