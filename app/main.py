"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": [],
          "cache_hits": 0, "cache_misses": 0, "recommend_ms_total": 0.0}
START_TS = time.time()  # 进程启动时间, 用于 /api/health 的 uptime_sec


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["S"] = ENGINE["rec"].score(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    global R, N_I
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    item_id = None
    if res["label"] == "normal":
        item_id = f"i{len(DATA['items']) + 1:04d}"
        DATA["items"].append({
            "item_id": item_id,
            "title": text[:20],
            "category": "动态",
            "owner_id": body.get("user_id") or "u0000",
            "created_ts": str(int(time.time())),
        })
        R = np.hstack([R, np.zeros((R.shape[0], 1), dtype=np.float32)])
        N_I += 1
        ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
        ENGINE["S"] = ENGINE["rec"].score(R)
        ENGINE["cache"].clear()
    out = {"audit": res, "published": res["label"] == "normal"}
    if item_id is not None:
        out["item_id"] = item_id
    return out


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    t0 = time.perf_counter()
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        ENGINE["cache_hits"] += 1
        ENGINE["recommend_ms_total"] += (time.perf_counter() - t0) * 1000.0
        return JSONResponse(ENGINE["cache"][ck])
    i = int(user_id[1:]) - 1
    S = ENGINE["S"]
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    items = {it["item_id"]: it for it in DATA["items"]}
    sim = ENGINE["rec"].S_
    seen = np.where(R[i] > 0)[0]
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        if len(seen):
            top = seen[np.argsort(sim[j, seen])[::-1][:2]]
            top = [t for t in top if sim[j, t] > 0] or [seen[0]]
            titles = [items[f"i{t + 1:04d}"]["title"] for t in top]
            basis = {"type": "similar_interacted", "items": [f"i{t + 1:04d}" for t in top],
                     "titles": titles, "similarity": [round(float(sim[j, t]), 4) for t in top]}
            reason = f"你读过《{titles[0]}》等 {len(seen)} 篇内容，本内容与其中 {len(top)} 篇相似"
        else:
            basis = {"type": "cold_start_fallback", "items": [], "titles": [], "similarity": []}
            reason = f"暂无历史交互，按热门与《{it['category']}》类别推荐"
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason),
                    "basis": basis})
    ENGINE["cache"][ck] = out
    ENGINE["cache_misses"] += 1
    ENGINE["recommend_ms_total"] += (time.perf_counter() - t0) * 1000.0
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20, label: str = ""):
    rows = ENGINE["audit"]
    if label:
        rows = [r for r in rows if r.get("label") == label]
    return rows[-limit:]


@app.get("/api/stats")
def stats():
    hits, misses = ENGINE["cache_hits"], ENGINE["cache_misses"]
    calls = hits + misses
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "cache_hits": hits, "cache_misses": misses,
            "cache_hit_rate": round(hits / calls, 4) if calls else 0.0,
            "avg_recommend_ms": round(ENGINE["recommend_ms_total"] / calls, 4) if calls else 0.0}


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_backend": ENGINE["llm"].backend,
            "cache_size": len(ENGINE["cache"]),
            "uptime_sec": round(time.time() - START_TS, 3)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)