#!/usr/bin/env bash
# 只读校验脚本：编译检查 + 单元测试 + 数据/报告关键数字核对。
# 不重新生成 data/ 或 reports/，不会改动工作区文件。
#
# 用法（仓库根目录）：
#   bash scripts/verify_all.sh
#   PYTHON=C:/Users/user/AppData/Local/Programs/Python/Python314/python.exe bash scripts/verify_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"

echo "[1/3] 编译检查"
"$PY" -m compileall -q app ml scripts tests

echo "[2/3] 单元测试"
"$PY" -m unittest discover -s tests -v

echo "[3/3] 数据与报告关键数字核对"
"$PY" - <<'PY'
import csv
import json
import os

root = os.getcwd()

def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))

expected_rows = {
    "data/users.csv": 320,
    "data/items.csv": 60,
    "data/interactions.csv": 5290,
    "data/social.csv": 971,
    "data/texts.csv": 900,
    "data/context.csv": 5290,
}
for rel, n in expected_rows.items():
    got = len(rows(rel))
    assert got == n, f"{rel}: expected {n}, got {got}"

def load(rel):
    with open(rel, encoding="utf-8") as f:
        return json.load(f)

rec = load("reports/recommend.json")
assert rec["itemknn"]["p@10"] == 0.2153, rec["itemknn"]
assert rec["socialmf"]["p@10"] == 0.1916, rec["socialmf"]
assert rec["socialmf"]["r@10"] == 0.632, rec["socialmf"]
assert rec["socialmf"]["cold_p@10"] == 0.02, rec["socialmf"]

multi = load("reports/recommend_multi.json")
assert multi["seeds"] == [42, 1, 2], multi["seeds"]
sm = multi["summary"]["socialmf"]["metrics"]
assert sm["p@10"]["mean"] == 0.1877, sm
assert sm["cold_p@10"]["mean"] == 0.0217, sm

hpo = load("reports/hpo_kmeans.json")
assert hpo["summary"][0]["k"] == 2, hpo["summary"][0]
assert hpo["summary"][0]["sil_mean"] == 0.1432, hpo["summary"][0]

llm = load("reports/llm.json")
assert llm["accuracy"] == 0.75, llm
assert llm["macro_f1"] == 0.7549, llm
assert llm["evidence_in_text"] == "123/200", llm

print("数据规模与 reports/ 关键指标核对通过")
PY

echo "verify_all: OK"
