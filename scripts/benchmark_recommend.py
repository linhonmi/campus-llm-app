"""推荐接口性能基准: 优化前(每次重算、无缓存) vs 优化后(预计算+缓存+批处理)。

用法: python scripts/benchmark_recommend.py
输出: reports/performance.json 与 reports/performance.md

说明:
  - 所有延迟均为本机实测(in-process perf_counter), 单位 ms;
  - 优化前路径按基线 recommend() 的计算方式复刻(每请求 score(R)、排序过滤、
    每条推荐调用一次 LLM explain), 但过滤方向已改为只保留未读内容, 保证对比公平;
  - 优化后路径直接调用 app.main._get_recommendations / recommend_batch;
  - bench_users 取 u0100..u0159 共 60 位有未读内容的用户, k=10。
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import recommend as RC  # noqa: E402

spec = importlib.util.spec_from_file_location("campus_app_main", os.path.join(ROOT, "app", "main.py"))
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)

K = 10
N = 60
USERS = [f"u{i:04d}" for i in range(100, 100 + N)]


def pct(values, q):
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 4)


def summary(values):
    return {"mean": round(float(np.mean(values)), 4), "p50": pct(values, 50),
            "p95": pct(values, 95), "max": round(float(np.max(values)), 4)}


def legacy_recommend(uid):
    """基线推荐路径(无缓存, 每请求重算 S, 每条推荐调用一次解释生成)。"""
    i = main.USER_INDEX[uid]
    t0 = time.perf_counter()
    S = main.ENGINE["rec"].score(main.R)          # 每次请求重新计算打分矩阵
    t1 = time.perf_counter()
    order = np.argsort(S[i])[::-1]
    cand = [j for j in order if main.R[i, j] == 0][:K]
    t2 = time.perf_counter()
    out = []
    for j in cand:
        it = main.DATA["items"][j]
        reason = f"与你关注方向相近的《{it['category']}》内容"
        explain = main.ENGINE["llm"].explain(uid, it["title"], reason)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": reason, "explain": explain})
    t3 = time.perf_counter()
    return out, (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t3 - t0) * 1000


def main_bench():
    from fastapi.testclient import TestClient
    with TestClient(main.app) as client:
        engine = main.ENGINE
        # ---------------- 优化前 ----------------
        legacy_total, legacy_score, legacy_rank, legacy_explain = [], [], [], []
        for uid in USERS:
            _, s_ms, r_ms, e_ms, tot_ms = legacy_recommend(uid)
            legacy_score.append(s_ms)
            legacy_rank.append(r_ms)
            legacy_explain.append(e_ms)
            legacy_total.append(tot_ms)

        # ---------------- 优化后: 冷缓存(首次请求) ----------------
        main._clear_cache()
        cold_total = []
        build_ms = [0.0]
        orig_build = main._build_recommendation

        def timed_build(i, j):
            t = time.perf_counter()
            r = orig_build(i, j)
            build_ms[0] += (time.perf_counter() - t) * 1000
            return r

        main._build_recommendation = timed_build
        try:
            for uid in USERS:
                t = time.perf_counter()
                recs = main._get_recommendations(uid, K)
                cold_total.append((time.perf_counter() - t) * 1000)
                assert len(recs) == K
        finally:
            main._build_recommendation = orig_build
        cold_build = build_ms[0]
        cold_lookup = sum(cold_total) - cold_build

        # ---------------- 优化后: 热缓存(第二次请求) ----------------
        warm_total = []
        for uid in USERS:
            t = time.perf_counter()
            main._get_recommendations(uid, K)
            warm_total.append((time.perf_counter() - t) * 1000)

        # ---------------- 批处理(清缓存后一次返回 60 人) ----------------
        main._clear_cache()
        t = time.perf_counter()
        resp = main.recommend_batch({"user_ids": USERS, "k": K})
        batch_total = (time.perf_counter() - t) * 1000
        assert resp["users"] == N

        # ---------------- HTTP 层: 30 次单独请求 vs 1 次批量请求 ----------------
        http_users = USERS[:30]
        main._clear_cache()
        t = time.perf_counter()
        for uid in http_users:
            r = client.get("/api/recommend", params={"user_id": uid, "k": K})
            assert r.status_code == 200
        http_single_total = (time.perf_counter() - t) * 1000
        main._clear_cache()
        t = time.perf_counter()
        rb = client.post("/api/recommend_batch", json={"user_ids": http_users, "k": K})
        assert rb.status_code == 200
        http_batch_total = (time.perf_counter() - t) * 1000

        # ---------------- 模拟线上 LLM 延迟: explain 每次 20ms ----------------
        orig_explain = engine["llm"].explain

        def slow_explain(*a, **kw):
            time.sleep(0.02)
            return orig_explain(*a, **kw)

        engine["llm"].explain = slow_explain
        try:
            legacy_sim = []
            for uid in USERS[:10]:
                t = time.perf_counter()
                legacy_recommend(uid)
                legacy_sim.append((time.perf_counter() - t) * 1000)
            main._clear_cache()
            with main.ENGINE["lock"]:
                main.ENGINE["explain_cache"].clear()
            cold_sim = []
            for uid in USERS[:10]:
                t = time.perf_counter()
                main._get_recommendations(uid, K)
                cold_sim.append((time.perf_counter() - t) * 1000)
            warm_sim = []
            for uid in USERS[:10]:
                t = time.perf_counter()
                main._get_recommendations(uid, K)
                warm_sim.append((time.perf_counter() - t) * 1000)
        finally:
            engine["llm"].explain = orig_explain

        result = {
            "settings": {"k": K, "n_users": N, "users": [USERS[0], USERS[-1]],
                         "python": sys.version.split()[0], "numpy": np.__version__,
                         "note": "本机实测, 单位 ms; 模拟场景为每条 explain 额外 sleep 20ms(10 用户)"},
            "startup": {"warm_sec": engine.get("warm_sec"), "fit_sec": engine.get("fit_sec"),
                        "score_sec": engine.get("score_sec"), "rank_sec": engine.get("rank_sec")},
            "before": {
                "total": summary(legacy_total),
                "stages": {"score_matrix": summary(legacy_score),
                           "rank_and_filter": summary(legacy_rank),
                           "llm_explain_10_items": summary(legacy_explain)},
            },
            "after_cold": {
                "total": summary(cold_total),
                "stages": {"cache_lookup_total": round(cold_lookup, 4),
                           "build_reason_evidence_mock_llm_total": round(cold_build, 4)},
            },
            "after_warm": {"total": summary(warm_total)},
            "batch": {"total_ms_for_60_users": round(batch_total, 4),
                      "per_user_ms": round(batch_total / N, 4)},
            "http": {"30_single_requests_ms": round(http_single_total, 4),
                     "1_batch_request_ms": round(http_batch_total, 4),
                     "single_per_user_ms": round(http_single_total / 30, 4),
                     "batch_per_user_ms": round(http_batch_total / 30, 4)},
            "simulated_llm_20ms": {
                "before_p95": pct(legacy_sim, 95), "after_cold_p95": pct(cold_sim, 95),
                "after_warm_p95": pct(warm_sim, 95),
            },
        }
        os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
        with open(os.path.join(ROOT, "reports", "performance.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        lines = [
            "# 推荐接口性能基准(P95 耗时与分解)", "",
            f"设置: 用户 u0100–u0159 共 {N} 人, k={K}, 本机实测(in-process, ms)。", "",
            "| 场景 | mean | P50 | P95 | max |", "|---|---|---|---|---|",
            f"| 优化前(每请求重算+无缓存) | {result['before']['total']['mean']} | {result['before']['total']['p50']} | {result['before']['total']['p95']} | {result['before']['total']['max']} |",
            f"| 优化后-冷缓存(首次) | {result['after_cold']['total']['mean']} | {result['after_cold']['total']['p50']} | {result['after_cold']['total']['p95']} | {result['after_cold']['total']['max']} |",
            f"| 优化后-热缓存(命中) | {result['after_warm']['total']['mean']} | {result['after_warm']['total']['p50']} | {result['after_warm']['total']['p95']} | {result['after_warm']['total']['max']} |",
            "", "## 优化前 P95 分解(按阶段累加)", "",
            f"- 打分矩阵 score(R): mean {result['before']['stages']['score_matrix']['mean']} ms, P95 {result['before']['stages']['score_matrix']['p95']} ms",
            f"- 排序与过滤: mean {result['before']['stages']['rank_and_filter']['mean']} ms, P95 {result['before']['stages']['rank_and_filter']['p95']} ms",
            f"- 10 条推荐的 LLM 解释(离线 mock): mean {result['before']['stages']['llm_explain_10_items']['mean']} ms, P95 {result['before']['stages']['llm_explain_10_items']['p95']} ms",
            "", "## 优化后说明", "",
            f"- 启动一次性预计算(模型拟合+全量打分+排序): warm_sec={engine.get('warm_sec')} s, 其中 fit={engine.get('fit_sec')} s, score={engine.get('score_sec')} s, rank={engine.get('rank_sec')} s",
            f"- 冷缓存 60 请求总耗时中, 构建理由/证据+解释合计 {result['after_cold']['stages']['build_reason_evidence_mock_llm_total']} ms, 缓存查找 {result['after_cold']['stages']['cache_lookup_total']} ms",
            f"- 批处理一次返回 60 位用户: 总 {result['batch']['total_ms_for_60_users']} ms, 人均 {result['batch']['per_user_ms']} ms",
            f"- HTTP 层 30 次单独请求 {result['http']['30_single_requests_ms']} ms vs 1 次批量 {result['http']['1_batch_request_ms']} ms",
            f"- 模拟线上解释生成 20ms/条: 优化前 P95 {result['simulated_llm_20ms']['before_p95']} ms, "
            f"优化后热缓存 P95 {result['simulated_llm_20ms']['after_warm_p95']} ms",
        ]
        with open(os.path.join(ROOT, "reports", "performance.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main_bench()
