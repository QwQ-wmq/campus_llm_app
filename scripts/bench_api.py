"""推荐接口性能基准: HTTP 冷/热请求 P50/P95 + 进程内分阶段耗时。

用法(仓库根目录):
    python scripts/bench_api.py

输出:
    reports/bench.json
    reports/bench.md
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = "127.0.0.1"
PORT = 8012
BASE_URL = f"http://{HOST}:{PORT}"
K = 10
# 非头部用户: 交互数适中(0~9), 跳过已交互全满的 u0001; 含冷启动用户 u0320
BENCH_USERS = [f"u{n:04d}" for n in range(250, 269)] + ["u0320"]
STAGE_REPS = 50
FULL_SCORE_REPS = 20


def pct(values, p):
    return float(np.percentile(np.asarray(values, dtype=float), p))


def summarize(values):
    """延迟统计, 单位 ms。"""
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "p50_ms": round(pct(arr, 50), 3),
        "p95_ms": round(pct(arr, 95), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def wait_ready(proc, timeout=60.0):
    """轮询 /api/stats 直到服务就绪。"""
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
        try:
            r = requests.get(f"{BASE_URL}/api/stats", timeout=1.0)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException as e:
            last_err = e
        time.sleep(0.1)
    raise TimeoutError(f"server not ready within {timeout}s: {last_err}")


def bench_http():
    """子进程起服务, 对每个用户各发一次冷请求与一次热请求。"""
    cmd = [sys.executable, "-m", "uvicorn", "app.main:app",
           "--port", str(PORT), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        stats_before = wait_ready(proc)
        sess = requests.Session()
        cold_ms, hot_ms = [], []
        for uid in BENCH_USERS:
            url = f"{BASE_URL}/api/recommend"
            params = {"user_id": uid, "k": K}
            # 冷请求: 该用户首次访问, cache miss
            t0 = time.perf_counter()
            r = sess.get(url, params=params, timeout=10.0)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
            r.raise_for_status()
            body = r.json()
            if not isinstance(body, list) or len(body) != K:
                raise AssertionError(f"unexpected cold response for {uid}: {len(body)}")
            # 热请求: 同参数再次访问, cache hit
            t0 = time.perf_counter()
            r = sess.get(url, params=params, timeout=10.0)
            hot_ms.append((time.perf_counter() - t0) * 1000.0)
            r.raise_for_status()
            if r.json() != body:
                raise AssertionError(f"hot response differs from cold for {uid}")
        stats_after = requests.get(f"{BASE_URL}/api/stats", timeout=5.0).json()
        return {
            "users": BENCH_USERS,
            "k": K,
            "requests": len(cold_ms) + len(hot_ms),
            "cold": summarize(cold_ms),
            "hot": summarize(hot_ms),
            "cold_raw_ms": [round(v, 3) for v in cold_ms],
            "hot_raw_ms": [round(v, 3) for v in hot_ms],
            "stats_before": stats_before,
            "stats_after": stats_after,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def bench_stages():
    """进程内分阶段计时: 预计算得分切片 vs 全量 score(R), 排序过滤/理由生成/序列化。"""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import app.main as M  # noqa: E402

    t0 = time.perf_counter()
    M._warm()
    warm_sec = time.perf_counter() - t0
    S = M.ENGINE["S"]
    rec = M.ENGINE["rec"]
    R = M.R
    items = {it["item_id"]: it for it in M.DATA["items"]}
    llm = M.ENGINE["llm"]
    uid = "u0250"
    i = int(uid[1:]) - 1

    # 分阶段重复计时
    t_slice, t_full, t_rank, t_explain, t_json = [], [], [], [], []
    out = None
    for _ in range(STAGE_REPS):
        t0 = time.perf_counter()
        scores = S[i]
        t_slice.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        cand = [j for j in np.argsort(scores)[::-1] if R[i, j] == 0][:K]
        t_rank.append((time.perf_counter() - t0) * 1000.0)

        sim = rec.S_
        seen = np.where(R[i] > 0)[0]
        t0 = time.perf_counter()
        out = []
        for j in cand:
            it = items[f"i{j + 1:04d}"]
            if len(seen):
                top = seen[np.argsort(sim[j, seen])[::-1][:2]]
                top = [t for t in top if sim[j, t] > 0] or [seen[0]]
                titles = [items[f"i{t + 1:04d}"]["title"] for t in top]
                basis = {"type": "similar_interacted",
                         "items": [f"i{t + 1:04d}" for t in top], "titles": titles,
                         "similarity": [round(float(sim[j, t]), 4) for t in top]}
                reason = f"你读过《{titles[0]}》等 {len(seen)} 篇内容，本内容与其中 {len(top)} 篇相似"
            else:
                basis = {"type": "cold_start_fallback", "items": [], "titles": [], "similarity": []}
                reason = f"暂无历史交互，按热门与《{it['category']}》类别推荐"
            out.append({"item_id": it["item_id"], "title": it["title"],
                        "category": it["category"], "score": round(float(S[i, j]), 4),
                        "reason": llm.explain(uid, it["title"], reason),
                        "basis": basis})
        t_explain.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        payload = json.dumps(out, ensure_ascii=False).encode("utf-8")
        t_json.append((time.perf_counter() - t0) * 1000.0)

    # 优化前基线: 每次请求重新对全量用户-物品打分 rec.score(R)
    for _ in range(FULL_SCORE_REPS):
        t0 = time.perf_counter()
        _ = rec.score(R)
        t_full.append((time.perf_counter() - t0) * 1000.0)

    cache_entry_bytes = len(json.dumps(out, ensure_ascii=False).encode("utf-8"))
    return {
        "warm_sec": round(warm_sec, 4),
        "warm_sec_module": M.ENGINE.get("warm_sec"),
        "score_shape": list(S.shape),
        "score_dtype": str(S.dtype),
        "score_nbytes": int(S.nbytes),
        "score_matrix_mb": round(S.nbytes / (1024 * 1024), 4),
        "stage_reps": STAGE_REPS,
        "full_score_reps": FULL_SCORE_REPS,
        "stages": {
            "score_slice": summarize(t_slice),
            "score_full": summarize(t_full),
            "argsort_filter": summarize(t_rank),
            "explain": summarize(t_explain),
            "json_serialize": summarize(t_json),
        },
        "cache_entry_bytes": cache_entry_bytes,
        "user": uid,
    }


def render_md(res):
    http = res["http"]
    st = res["stages"]
    after = http["stats_after"]
    before = http["stats_before"]
    hits = after.get("cache_hits", 0) - before.get("cache_hits", 0)
    misses = after.get("cache_misses", 0) - before.get("cache_misses", 0)
    calls = hits + misses
    hit_rate = hits / calls if calls else 0.0
    stage = st["stages"]
    lines = [
        "# 推荐接口性能基准",
        "",
        f"- 运行时间戳(本地): {res['timestamp']}",
        f"- Python: {res['python']}",
        f"- 服务: uvicorn app.main:app @ {BASE_URL}",
        f"- LLM backend: {after.get('llm_backend')} / {after.get('llm_model')}",
        f"- 启动预热(模块内): {st['warm_sec']} s (应用记录 warm_sec={st['warm_sec_module']} s)",
        f"- 测试用户数: {len(http['users'])} ({http['users'][0]} ~ {http['users'][-1]}, 含冷启动用户 u0320)",
        f"- 请求总数: {http['requests']} (冷 {http['cold']['n']} + 热 {http['hot']['n']}, k={http['k']})",
        "",
        "## 接口延迟 (HTTP, ms)",
        "",
        "| 请求类型 | 次数 | P50 | P95 | 均值 | 最小 | 最大 |",
        "|---|---|---|---|---|---|---|",
        f"| 冷请求 (cache miss) | {http['cold']['n']} | {http['cold']['p50_ms']} | {http['cold']['p95_ms']} | {http['cold']['mean_ms']} | {http['cold']['min_ms']} | {http['cold']['max_ms']} |",
        f"| 热请求 (cache hit) | {http['hot']['n']} | {http['hot']['p50_ms']} | {http['hot']['p95_ms']} | {http['hot']['mean_ms']} | {http['hot']['min_ms']} | {http['hot']['max_ms']} |",
        "",
        "## 进程内分阶段耗时 (用户 u0250, k=10, ms)",
        "",
        "| 阶段 | 重复次数 | 均值 | P50 | P95 |",
        "|---|---|---|---|---|",
        f"| 得分获取: 预计算矩阵切片 S[i] | {stage['score_slice']['n']} | {stage['score_slice']['mean_ms']} | {stage['score_slice']['p50_ms']} | {stage['score_slice']['p95_ms']} |",
        f"| 得分获取: 全量打分 score(R) (优化前基线) | {stage['score_full']['n']} | {stage['score_full']['mean_ms']} | {stage['score_full']['p50_ms']} | {stage['score_full']['p95_ms']} |",
        f"| argsort + 过滤已读 | {stage['argsort_filter']['n']} | {stage['argsort_filter']['mean_ms']} | {stage['argsort_filter']['p50_ms']} | {stage['argsort_filter']['p95_ms']} |",
        f"| 理由生成 explain (10 条) | {stage['explain']['n']} | {stage['explain']['mean_ms']} | {stage['explain']['p50_ms']} | {stage['explain']['p95_ms']} |",
        f"| JSON 序列化 | {stage['json_serialize']['n']} | {stage['json_serialize']['mean_ms']} | {stage['json_serialize']['p50_ms']} | {stage['json_serialize']['p95_ms']} |",
        "",
        "## 缓存与内存",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 本轮缓存命中 (hits) | {hits} |",
        f"| 本轮缓存未命中 (misses) | {misses} |",
        f"| 缓存命中率 (hits / calls) | {hit_rate:.4f} ({hit_rate * 100:.2f}%) |",
        f"| /api/stats cache_hit_rate | {after.get('cache_hit_rate')} |",
        f"| 服务端缓存条目数 cache_size | {after.get('cache_size')} |",
        f"| 服务端 avg_recommend_ms | {after.get('avg_recommend_ms')} ms |",
        f"| 得分矩阵 S 形状 / dtype | {st['score_shape']} / {st['score_dtype']} |",
        f"| 得分矩阵 S 占用 | {st['score_nbytes']} bytes ({st['score_matrix_mb']} MiB) |",
        f"| 单条推荐结果 JSON 大小 (k={http['k']}) | {st['cache_entry_bytes']} bytes |",
        "",
        "## 复现",
        "",
        "```bash",
        "python scripts/bench_api.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    http = bench_http()
    stages = bench_stages()
    res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "http": http,
        "stages": stages,
    }
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = render_md(res)
    with open(os.path.join(ROOT, "reports", "bench.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
