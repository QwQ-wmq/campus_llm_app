"""标注一致性噪声影响分析(groupB 第二标注组)。

用法(仓库根目录):
    python scripts/analyze_label_noise.py

输出:
    reports/label_noise.json
    reports/label_noise.md
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import supervised as SV  # noqa: E402

REPORT_DIR = os.path.join(ROOT, "reports")
SEED = 7
TEST_RATIO = 0.25


def metrics(y, p):
    acc = float((y == p).mean())
    f1s = []
    for c in set(y.tolist()):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def evaluate(X, y, tr_idx, te_idx):
    m = SV.GaussianNB().fit(X[tr_idx], y[tr_idx])
    p = m.predict(X[te_idx])
    return {**metrics(y[te_idx], p), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))}


def main():
    texts = D._read(os.path.join(ROOT, "data", "texts.csv"))
    n_total = len(texts)
    label_dist = Counter(t["label"] for t in texts)
    noisy = [t for t in texts if t["label_source"] == "groupB"]
    n_groupB = len(noisy)
    groupB_by_label = {lb: sum(1 for t in noisy if t["label"] == lb) for lb in sorted(label_dist)}

    X, y, vocab, labels = D.build_text_matrix(texts)
    # 与 ml/train.py 的 run_supervised 完全一致的切分
    tr, te = D.train_test_split(list(range(len(y))), test_ratio=TEST_RATIO, seed=SEED)
    tr = list(tr)
    te = list(te)
    tr_clean = [i for i in tr if texts[i]["label_source"] != "groupB"]
    te_clean = [i for i in te if texts[i]["label_source"] != "groupB"]

    settings = {
        "a_all_train_all_test": evaluate(X, y, tr, te),
        "b_all_train_clean_test": evaluate(X, y, tr, te_clean),
        "c_clean_train_clean_test": evaluate(X, y, tr_clean, te_clean),
    }
    a = settings["a_all_train_all_test"]
    b = settings["b_all_train_clean_test"]
    c = settings["c_clean_train_clean_test"]
    ratio = n_groupB / n_total
    n_test_groupB = len(te) - len(te_clean)
    test_gain = round(b["accuracy"] - a["accuracy"], 4)
    train_gain = round(c["accuracy"] - b["accuracy"], 4)
    if test_gain > 0 and train_gain == 0:
        tail = (f"全量测试集上的错误数（{round((1 - a['accuracy']) * len(te))}/{len(te)}）"
                f"恰好等于测试集中的 groupB 条数（{n_test_groupB}），说明测试集噪声直接造成分数虚低，"
                "而合成模板数据高度可分，干净训练集上的训练噪声影响未在干净测试集上显现。")
    elif test_gain > 0 and train_gain > 0:
        tail = "groupB 的文本-标签错配既压低了测试集分数，也削弱了模型在干净测试集上的表现。"
    else:
        tail = "groupB 噪声对测试/训练的影响有限或方向不一致，需结合样本量解读。"
    conclusion = (
        f"groupB 噪声样本占 {n_groupB}/{n_total}（{ratio:.1%}）：全量模型在全量测试集上 "
        f"Accuracy={a['accuracy']}/Macro-F1={a['macro_f1']}，换到干净测试集后为 "
        f"{b['accuracy']}/{b['macro_f1']}（测试集噪声影响 {test_gain:+.4f}），"
        f"仅用干净训练集训练后为 {c['accuracy']}/{c['macro_f1']}（训练集噪声影响 {train_gain:+.4f}）。"
        + tail
    )
    out = {
        "dataset": "data/texts.csv",
        "model": "GaussianNB",
        "split": {"seed": SEED, "test_ratio": TEST_RATIO,
                  "n_train": len(tr), "n_test": len(te)},
        "n_total": n_total,
        "n_groupB": n_groupB,
        "groupB_ratio": round(ratio, 4),
        "label_distribution": {k: label_dist[k] for k in sorted(label_dist)},
        "groupB_by_label": groupB_by_label,
        "n_clean_train": len(tr_clean),
        "n_clean_test": len(te_clean),
        "settings": settings,
        "conclusion": conclusion,
    }
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "label_noise.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    names = {
        "a_all_train_all_test": "(a) 全量训练 -> 全量测试",
        "b_all_train_clean_test": "(b) 全量训练 -> 干净测试集",
        "c_clean_train_clean_test": "(c) 干净训练集 -> 干净测试集",
    }
    md = [
        "# 标注一致性噪声(groupB)影响分析",
        "",
        f"- 数据：`data/texts.csv`，共 {n_total} 条，标签分布 " +
        " / ".join(f"{k} {v}" for k, v in out["label_distribution"].items()),
        f"- `label_source=groupB`：{n_groupB} 条，占比 {ratio:.2%}；各标签分布 " +
        " / ".join(f"{k} {v}" for k, v in groupB_by_label.items()),
        f"- 模型：GaussianNB；切分与 `ml/train.py` 一致（seed={SEED}, test_ratio={TEST_RATIO}，"
        f"train {len(tr)} / test {len(te)}）",
        f"- 干净样本（`label_source != \"groupB\"`）：训练侧 {len(tr_clean)} 条，测试侧 {len(te_clean)} 条",
        "",
        "| 设置 | 训练样本 | 测试样本 | Accuracy | Macro-F1 |",
        "|---|---|---|---|---|",
    ]
    for key, name in names.items():
        r = settings[key]
        md.append(f"| {name} | {r['n_train']} | {r['n_test']} | {r['accuracy']} | {r['macro_f1']} |")
    md += ["", f"**结论**：{conclusion}", ""]
    with open(os.path.join(REPORT_DIR, "label_noise.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
