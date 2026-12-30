"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈

性能优化说明(对应任务书 3.1-4):
  1) 启动时一次性拟合推荐模型并预计算全量打分矩阵 S, 预先生成每个用户的
     稳定排序候选序列 rankings; 请求时不再重复 score(R);
  2) 推荐结果按 (user_id, k) 做 LRU 缓存, LLM 解释按 (user_id, item_id, reason)
     单独缓存, 缓存命中直接返回; 发布新内容通过审核后清空缓存;
  3) 提供 /api/recommend_batch 批量接口, 一次请求批量预热/返回多个用户结果;
  4) /api/stats 暴露各阶段耗时与缓存命中计数, 供 benchmark 脚本核对。
"""
import os
import sys
import time
from collections import Counter, OrderedDict
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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

USER_IDS = [u["user_id"] for u in DATA["users"]]
USER_ID_SET = set(USER_IDS)
USER_INDEX = {uid: i for i, uid in enumerate(USER_IDS)}
ITEM_INDEX = {it["item_id"]: j for j, it in enumerate(DATA["items"])}
ITEM_CATEGORY = [it["category"] for it in DATA["items"]]
ITEM_OWNER = [it["owner_id"] for it in DATA["items"]]
USER_INTERACTIONS = [np.where(R[i] > 0)[0] for i in range(N_U)]
FRIENDS = [np.where(W[i] > 0)[0] for i in range(N_U)]

MAX_K = 50
MAX_CACHE = 4096
MAX_EXPLAIN_CACHE = 8192

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")

ENGINE = {
    "rec": None, "model": None, "S": None, "rankings": None,
    "llm": llm_client.LLMClient(), "cache": OrderedDict(),
    "explain_cache": OrderedDict(), "audit": [], "published": [],
    "lock": Lock(), "cache_hits": 0, "cache_misses": 0,
    "batch_requests": 0, "single_requests": 0,
    "warm_sec": None, "fit_sec": None, "rank_sec": None,
}


def _cache_get(key):
    with ENGINE["lock"]:
        cache = ENGINE["cache"]
        if key in cache:
            cache.move_to_end(key)
            ENGINE["cache_hits"] += 1
            return cache[key]
        ENGINE["cache_misses"] += 1
        return None


def _cache_put(key, value):
    with ENGINE["lock"]:
        cache = ENGINE["cache"]
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > MAX_CACHE:
            cache.popitem(last=False)


def _explain_cache_get(key):
    with ENGINE["lock"]:
        cache = ENGINE["explain_cache"]
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        return None


def _explain_cache_put(key, value):
    with ENGINE["lock"]:
        cache = ENGINE["explain_cache"]
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > MAX_EXPLAIN_CACHE:
            cache.popitem(last=False)


def _clear_cache():
    with ENGINE["lock"]:
        ENGINE["cache"].clear()


@app.on_event("startup")
def _warm():
    t0 = time.time()
    model = RC.SocialColdStartHybrid().fit(R, W, DATA["users"], DATA["items"])
    t1 = time.time()
    S = model.score(R)
    t2 = time.time()
    rankings = [RC.topk_candidates(S[i], R[i], MAX_K) for i in range(N_U)]
    t3 = time.time()
    ENGINE.update({
        "rec": model.knn_, "model": model, "S": S, "rankings": rankings,
        "fit_sec": round(t1 - t0, 4), "score_sec": round(t2 - t1, 4),
        "rank_sec": round(t3 - t2, 4), "warm_sec": round(t3 - t0, 4),
    })


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = str(body.get("user_id", "")).strip()
    if uid not in USER_ID_SET:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


def _fresh_item_payload(item):
    return {
        "item_id": item["item_id"], "title": item["title"],
        "category": item["category"], "score": 0.0,
        "reason": "新发布内容：已通过内容审核并进入推荐池",
        "evidence": [{"type": "fresh_published", "item_id": item["item_id"],
                      "detail": "该内容审核标签为 normal，发布后进入推荐池"}],
        "explain": "这是刚刚通过审核的新内容，推荐给你尝鲜。",
        "reason_source": "template",
    }


def _build_recommendation(i, j):
    """为 (用户 i, 物品 j) 生成可核验的推荐理由与证据链。

    理由只引用数据中可核对的事实: 用户历史交互过的同类内容、好友发布者、
    好友交互行为、相似物品贡献。每条证据都能在 users/items/social/
    interactions 数据中复核。
    """
    uid = USER_IDS[i]
    item = DATA["items"][j]
    title, category = item["title"], item["category"]
    interacted = USER_INTERACTIONS[i]
    evidence = []

    same_cat = [k for k in interacted if ITEM_CATEGORY[k] == category]
    if same_cat:
        src = same_cat[-1]
        src_title = DATA["items"][src]["title"]
        reason = f"你互动过同类内容《{src_title}》（{category}）"
        evidence.append({"type": "interaction", "item_id": f"i{src + 1:04d}",
                         "title": src_title, "category": category,
                         "detail": f"你在 interactions.csv 中与《{src_title}》有过交互"})
    else:
        reason = ""

    # 好友发布者
    owner_idx = USER_INDEX.get(item["owner_id"])
    if owner_idx is not None and W[i, owner_idx] > 0:
        weight = round(float(W[i, owner_idx]), 3)
        evidence.append({"type": "friend_publisher", "user_id": item["owner_id"],
                         "weight": weight,
                         "detail": f"发布者 {item['owner_id']} 是你的好友，关系权重 {weight}"})
        if not reason:
            reason = f"你的好友 {item['owner_id']} 发布了这篇内容"

    # 好友交互过该内容
    nbrs = np.where((W[i] > 0) & (R[:, j] > 0))[0]
    if len(nbrs):
        order = sorted(nbrs.tolist(), key=lambda t: -float(W[i, t]))
        names = [USER_IDS[t] for t in order[:2]]
        evidence.append({"type": "social_neighbor", "user_ids": names,
                         "count": int(len(nbrs)),
                         "detail": f"你的 {len(nbrs)} 位好友互动过该内容（如 {'、'.join(names)}）"})
        if not reason:
            reason = f"你的好友 {names[0]} 互动过这篇内容"

    # ItemKNN 相似物品贡献
    knn = ENGINE["model"].knn_
    if len(interacted) and knn is not None:
        contrib = R[i, interacted] * knn.S_[interacted, j]
        pos = int(np.argmax(contrib))
        if contrib[pos] > 0:
            src = int(interacted[pos])
            sim = float(knn.S_[src, j])
            src_title = DATA["items"][src]["title"]
            evidence.append({"type": "similar_item", "item_id": f"i{src + 1:04d}",
                             "title": src_title, "similarity": round(sim, 4),
                             "detail": f"你互动过的《{src_title}》与《{title}》物品余弦相似度 {sim:.3f}"})
            if not reason:
                reason = f"你互动过的《{src_title}》与这篇物品相似"

    if not reason and len(interacted):
        src = int(interacted[-1])
        src_title = DATA["items"][src]["title"]
        reason = f"根据你互动过的《{src_title}》等历史兴趣推荐"

    if not reason:
        pop = int((R > 0).sum(axis=0)[j])
        reason = "新用户冷启动：参考全站热门与好友行为推荐"
        evidence.append({"type": "popularity", "count": pop,
                         "detail": f"训练集中共有 {pop} 位用户互动过该内容"})
        same = [k for k in range(N_I) if ITEM_CATEGORY[k] == category]
        top_in_cat = max(same, key=lambda k: int((R[:, k] > 0).sum()))
        evidence.append({"type": "category_popularity", "item_id": f"i{top_in_cat + 1:04d}",
                         "detail": f"该内容属于「{category}」，该类别热门内容为《{DATA['items'][top_in_cat]['title']}》"})

    explain_key = (uid, item["item_id"], reason)
    paraphrase = _explain_cache_get(explain_key)
    if paraphrase is None:
        paraphrase = ENGINE["llm"].explain(uid, title, reason)
        _explain_cache_put(explain_key, paraphrase)

    return {
        "item_id": item["item_id"], "title": title, "category": category,
        "score": round(float(ENGINE["S"][i, j]), 4),
        "reason": reason, "evidence": evidence,
        "explain": paraphrase, "reason_source": "template+evidence",
    }


def _get_recommendations(user_id, k=10):
    if user_id not in USER_ID_SET:
        raise HTTPException(404, "user not found")
    if k < 1 or k > MAX_K:
        raise HTTPException(400, f"k must be in [1, {MAX_K}]")
    key = (user_id, k, len(ENGINE["published"]))
    cached = _cache_get(key)
    if cached is not None:
        return cached
    i = USER_INDEX[user_id]
    recs = []
    fresh = ENGINE["published"][-1:] if ENGINE["published"] else []
    for it in fresh[:k]:
        recs.append(_fresh_item_payload(it))
    remain = k - len(recs)
    if remain > 0:
        for j in ENGINE["rankings"][i][:remain]:
            recs.append(_build_recommendation(i, j))
    _cache_put(key, recs)
    return recs


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = str(body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > 1000:
        raise HTTPException(400, "text too long")
    author = str(body.get("user_id") or "").strip()
    res = ENGINE["llm"].moderate(text)
    item_id = None
    published = res["label"] == "normal"
    if published:
        with ENGINE["lock"]:
            item_id = f"p{len(ENGINE['published']) + 1:04d}"
            ENGINE["published"].append({
                "item_id": item_id, "title": text[:40],
                "category": "用户发布", "owner_id": author or "anonymous",
                "created_ts": int(time.time()),
            })
        _clear_cache()
    record = {"id": len(ENGINE["audit"]) + 1, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
              "text": text, "published": bool(published), "item_id": item_id, **res}
    with ENGINE["lock"]:
        ENGINE["audit"].append(record)
    return {"audit": res, "published": bool(published), "item_id": item_id}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由与证据。"""
    with ENGINE["lock"]:
        ENGINE["single_requests"] += 1
    return _get_recommendations(user_id, k)


@app.post("/api/recommend_batch")
def recommend_batch(body: dict):
    """批量推荐: body={"user_ids": [...], "k": 10}, 已缓存用户直接命中。"""
    user_ids = body.get("user_ids") or []
    if not isinstance(user_ids, list) or not user_ids:
        raise HTTPException(400, "user_ids must be a non-empty list")
    if len(user_ids) > 100:
        raise HTTPException(400, "at most 100 user_ids per batch")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        raise HTTPException(400, "k must be integer")
    with ENGINE["lock"]:
        ENGINE["batch_requests"] += 1
    results = {}
    for uid in user_ids:
        results[str(uid)] = _get_recommendations(str(uid), k)
    return {"results": results, "k": k, "users": len(results),
            "cache_size": len(ENGINE["cache"]),
            "cache_hits": ENGINE["cache_hits"], "cache_misses": ENGINE["cache_misses"]}


@app.get("/api/audit")
def audit(limit: int = 20):
    limit = max(1, min(int(limit), 100))
    with ENGINE["lock"]:
        return list(ENGINE["audit"][-limit:])


@app.get("/api/stats")
def stats():
    with ENGINE["lock"]:
        cache_size = len(ENGINE["cache"])
        hits, misses = ENGINE["cache_hits"], ENGINE["cache_misses"]
        audit_n = len(ENGINE["audit"])
        published_n = len(ENGINE["published"])
    total = hits + misses
    return {
        "users": N_U, "items": N_I + published_n, "base_items": N_I,
        "interactions": len(DATA["inter"]), "audit_records": audit_n,
        "published_items": published_n,
        "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
        "warm_sec": ENGINE.get("warm_sec"), "fit_sec": ENGINE.get("fit_sec"),
        "score_sec": ENGINE.get("score_sec"), "rank_sec": ENGINE.get("rank_sec"),
        "cache_size": cache_size, "cache_hits": hits, "cache_misses": misses,
        "cache_hit_rate": round(hits / total, 4) if total else 0.0,
        "single_requests": ENGINE["single_requests"],
        "batch_requests": ENGINE["batch_requests"],
        "llm_stats": ENGINE["llm"].stats(),
        "recommender": type(ENGINE["model"]).__name__,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
