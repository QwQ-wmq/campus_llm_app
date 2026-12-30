"""一键复现全部基线实验, 结果写入 reports/。

用法:
  python ml/train.py --all            # 跑全部
  python ml/train.py --supervised     # 只跑有监督网格搜索
  python ml/train.py --recommend      # 只跑推荐对比
"""
import argparse
import json
import os
import time

import numpy as np

import cluster
import data as D
import llm_client
import recommend as RC
import supervised as SV

REPORT_DIR = "reports"


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(f"{REPORT_DIR}/{name}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def metrics(y, p):
    acc = float((y == p).mean())
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def run_supervised(d):
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    rows = []
    for name, kw_grid in [("logreg", {"lr": [0.2, 0.5], "l2": [0.001, 0.01, 0.1]}),
                          ("knn", {"k": [3, 5, 9]}),
                          ("nb", {}),
                          ("tree", {"max_depth": [3, 6, 10]})]:
        keys = list(kw_grid)
        for combo in _grid(kw_grid):
            kw = dict(zip(keys, combo))
            t0 = time.time()
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            mt = metrics(yte, m.predict(Xte))
            rows.append({"model": name, **kw, **mt, "sec": round(time.time() - t0, 2)})
    rows.sort(key=lambda r: -r["macro_f1"])
    _dump("supervised", {"labels": labels, "n_train": len(tr), "n_test": len(te),
                         "results": rows})
    _md("supervised", ["# 有监督模型基线", "",
                       f"训练 {len(tr)} 条 / 测试 {len(te)} 条, 标签 {labels}", "",
                       "| 模型 | 参数 | Accuracy | Macro-F1 | 耗时(s) |",
                       "|---|---|---|---|---|"] +
                      [f"| {r['model']} | {({k: v for k, v in r.items() if k not in ('model','accuracy','macro_f1','sec')})} "
                       f"| {r['accuracy']} | {r['macro_f1']} | {r['sec']} |" for r in rows])
    return rows


def _grid(spec):
    if not spec:
        return [()]
    out = [()]
    for v in spec.values():
        out = [c + (x,) for c in out for x in v]
    return out


def run_cluster(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    res = cluster.choose_k(X, ks=(2, 3, 4, 5, 6, 8))
    best = max(res, key=lambda r: r[1])
    _dump("cluster", {"grid": [{"k": k, "silhouette": round(s, 4), "inertia": round(i, 1)}
                               for k, s, i in res],
                      "best_k": best[0], "best_silhouette": round(best[1], 4)})
    _md("cluster", ["# K-Means 用户分群", "", "| k | silhouette | inertia |", "|---|---|---|"] +
                   [f"| {k} | {round(s, 4)} | {round(i, 1)} |" for k, s, i in res] +
                   ["", f"最优 k = {best[0]} (silhouette={round(best[1], 4)})"])


def _leave_out(R, ratio=0.2, seed=42):
    """按用户留出一部分交互作为测试集, 返回 (R_train, R_test)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def run_recommend(d, epochs=40):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R)
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    out = {}
    for name, model in [("popularity", RC.Popularity()),
                        ("itemknn", RC.ItemKNN(topk=30)),
                        ("mf", RC.MF(k=16, epochs=epochs, seed=42)),
                        ("socialmf", RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42))]:
        t0 = time.time()
        model.fit(Rtr) if name != "socialmf" else model.fit(Rtr, W)
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        out[name] = {"p@10": round(p10, 4), "r@10": round(r10, 4),
                     "cold_p@10": round(cp, 4), "cold_users": nc,
                     "sec": round(time.time() - t0, 1)}
    _dump("recommend", out)
    _md("recommend", ["# 推荐算法对比(按用户 8:2 留出)", "",
                      "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |",
                      "|---|---|---|---|---|---|"] +
                     [f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | {v['cold_users']} | {v['sec']} |"
                      for k, v in out.items()])


def _stratified_sample(texts, per_class=50, seed=7):
    """按标签分层抽样, 每类取 per_class 条, 固定随机种子保证可复现。"""
    rng = np.random.default_rng(seed)
    picked = []
    for lb in sorted({t["label"] for t in texts}):
        pool = [t for t in texts if t["label"] == lb]
        k = min(per_class, len(pool))
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        picked.extend(pool[i] for i in idx)
    return picked


def run_llm(d):
    cli = llm_client.LLMClient()
    texts = _stratified_sample(d["texts"], per_class=50, seed=7)
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = metrics(y, p)
    ev_ok = sum(1 for t, r in zip(texts, preds)
                if r["evidence"] and r["evidence"] in t["text"])
    non_normal = [(t, r) for t, r in zip(texts, preds) if r["label"] != "normal"]
    kw_ok = sum(1 for t, r in non_normal
                if r["evidence"] and r["evidence"] in t["text"]
                and any(k in r["evidence"]
                        for k in llm_client.LABEL_KEYWORDS.get(r["label"], ())))
    kw_cov = round(kw_ok / len(non_normal), 4) if non_normal else 0.0
    degraded_rate = round(sum(1 for r in preds if r.get("degraded")) / len(preds), 4) \
        if preds else 0.0
    labels = sorted(set(y.tolist()) | set(p.tolist()))
    cm = [[int(((y == a) & (p == b)).sum()) for b in labels] for a in labels]
    per_class = {}
    for c in labels:
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        per_class[c] = {"precision": round(precision, 4),
                        "recall": round(recall, 4),
                        "f1": round(f1, 4),
                        "support": int((y == c).sum())}
    out = {"backend": cli.backend, "model": cli.model,
           "n_samples": len(texts), "sampling": "stratified seed=7, 50/class",
           **mt,
           "evidence_in_text": f"{ev_ok}/{len(texts)}",
           "evidence_keyword_coverage": f"{kw_ok}/{len(non_normal)}",
           "evidence_keyword_coverage_rate": kw_cov,
           "degraded_rate": degraded_rate,
           "labels": labels, "confusion_matrix": cm, "per_class": per_class,
           "sec": round(time.time() - t0, 1)}
    _dump("llm", out)
    md = ["# 大模型审核模块基线", "",
          f"- 后端: {cli.backend} / 模型: {cli.model}",
          f"- 抽样: 固定随机种子 seed=7 分层抽样, 每类 50 条, 共 {len(texts)} 条",
          f"- Accuracy: {mt['accuracy']}, Macro-F1: {mt['macro_f1']}",
          f"- 证据片段可在原文中回溯: {ev_ok}/{len(texts)}",
          f"- 命中词覆盖率(预测非 normal 样本): {kw_ok}/{len(non_normal)} ({kw_cov})",
          f"- 降级率: {degraded_rate}",
          "", "## 混淆矩阵(行=真实, 列=预测)", "",
          "| 真实 \\ 预测 | " + " | ".join(labels) + " |",
          "|---|" + "---|" * len(labels)]
    for lb, row in zip(labels, cm):
        md.append(f"| {lb} | " + " | ".join(str(v) for v in row) + " |")
    md += ["", "## 每类指标", "",
           "| 类别 | Precision | Recall | F1 | Support |",
           "|---|---|---|---|---|"]
    for c in labels:
        r = per_class[c]
        md.append(f"| {c} | {r['precision']} | {r['recall']} | {r['f1']} | {r['support']} |")
    md.append(f"\n- {len(texts)} 条耗时: {out['sec']}s")
    _md("llm", md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all("data")
    if a.all or a.supervised:
        run_supervised(d)
    if a.all or a.cluster:
        run_cluster(d)
    if a.all or a.recommend:
        run_recommend(d, a.epochs)
    if a.all or a.llm:
        run_llm(d)
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()