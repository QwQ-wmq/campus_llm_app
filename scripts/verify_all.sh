#!/usr/bin/env bash
# 一键验收脚本：单元测试 + 全量基线实验 + 超参数搜索 + 接口冒烟检查。
# 注意：会重跑 ml/train.py --all 与 ml/hpo.py，reports/ 下对应结果文件会被重写
#（数值确定，耗时字段可能变化）；不会改动 data/ 下的 CSV。
#
# 用法（仓库根目录执行）：
#   bash scripts/verify_all.sh
#   PY="C:/Users/user/AppData/Local/Programs/Python/Python314/python.exe" bash scripts/verify_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"

echo "== Python: $("$PY" --version 2>&1) =="

echo "== [1/4] 单元测试 =="
"$PY" -m unittest discover -s tests -v

echo "== [2/4] 基线实验 ml/train.py --all =="
"$PY" ml/train.py --all

echo "== [3/4] 超参数搜索 ml/hpo.py =="
"$PY" ml/hpo.py

echo "== [4/4] 接口冒烟检查（uvicorn 子进程） =="
"$PY" - <<'PY'
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.getcwd()
HOST = "127.0.0.1"


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


PORT = free_port()
BASE = f"http://{HOST}:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(method, path, payload=None, timeout=10):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with OPENER.open(req, timeout=timeout) as r:
        body = r.read().decode("utf-8")
        return r.status, (json.loads(body) if body else None)


proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app.main:app",
     "--host", HOST, "--port", str(PORT), "--log-level", "warning"],
    cwd=ROOT,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    deadline = time.time() + 60
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn 提前退出，returncode={proc.returncode}")
        try:
            status, _ = request("GET", "/api/stats", timeout=1)
            if status == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.3)
    if not ready:
        raise RuntimeError("uvicorn 在 60s 内未就绪")

    results = []

    status, stats = request("GET", "/api/stats")
    assert status == 200, status
    assert stats["users"] == 320 and stats["items"] >= 60 and stats["interactions"] == 5290, stats
    results.append(("/api/stats", status, {
        "users": stats["users"], "items": stats["items"],
        "interactions": stats["interactions"],
        "llm_backend": stats["llm_backend"], "llm_model": stats["llm_model"],
    }))

    status, login = request("POST", "/api/login", {"user_id": "u0001"})
    assert status == 200 and login["user_id"] == "u0001", login
    results.append(("/api/login", status, login))

    text = "今天下午三点在图书馆三楼自习室一起复习高数吧"
    status, pub = request("POST", "/api/publish", {"user_id": "u0250", "text": text})
    assert status == 200, pub
    label = pub["audit"]["label"]
    assert label in ("normal", "ad", "abuse", "privacy"), pub
    assert pub["published"] == (label == "normal"), pub
    results.append(("/api/publish", status, {
        "label": label, "published": pub["published"],
        "item_id": pub.get("item_id"), "evidence": pub["audit"].get("evidence", ""),
    }))

    status, recs = request("GET", "/api/recommend?user_id=u0250&k=5")
    assert status == 200 and isinstance(recs, list) and len(recs) == 5, recs
    assert all({"item_id", "title", "reason", "basis"} <= set(r) for r in recs), recs
    results.append(("/api/recommend", status, {
        "count": len(recs), "top1": recs[0]["item_id"],
        "top1_category": recs[0]["category"],
        "basis_type": recs[0]["basis"].get("type"),
    }))

    status, audit = request("GET", "/api/audit?limit=5")
    assert status == 200 and isinstance(audit, list) and len(audit) >= 1, audit
    results.append(("/api/audit", status, {
        "count": len(audit), "last_label": audit[-1].get("label"),
    }))

    for path, code, info in results:
        print(f"[smoke] {path} -> {code} {json.dumps(info, ensure_ascii=False)}")
    print(f"[smoke] 5 个接口全部通过 (127.0.0.1:{PORT})")
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
PY

echo "ALL CHECKS PASSED"
