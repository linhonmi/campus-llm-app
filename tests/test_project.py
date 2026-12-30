"""项目自动化回归测试: python -m unittest discover -s tests -v"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))

import cluster as C  # noqa: E402
import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


class TestDataAndModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = D.load_all(os.path.join(ROOT, "data"))
        cls.X, cls.y, cls.vocab, cls.labels = D.build_text_matrix(cls.d["texts"])

    def test_bigram_features_exist(self):
        self.assertIn("微信", self.vocab)      # 二元特征
        self.assertIn("微", self.vocab)        # 单字特征
        unigram_vocab = {c for t in self.d["texts"] for c in t["text"]}
        self.assertGreater(self.X.shape[1], len(unigram_vocab))
        row = self.X[0].sum()
        self.assertEqual(int(row), len(self.d["texts"][0]["text"]) * 2 - 1)

    def test_logreg_loss_decreases_and_history(self):
        X, y = self.X, self.y
        tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
        m = SV.LogisticRegression(lr=5.0, epochs=200, l2=0.01).fit(X[tr], y[tr])
        self.assertEqual(len(m.loss_history_), 200)
        self.assertLess(m.loss_history_[-1], m.loss_history_[0])
        acc = float((m.predict(X[te]) == y[te]).mean())
        self.assertGreater(acc, 0.85)

    def test_kmeans_history_monotone_and_no_empty_cluster(self):
        rng = np.random.default_rng(0)
        X = np.r_[rng.normal(0, 0.2, (30, 2)), rng.normal(4, 0.2, (30, 2)),
                  rng.normal(8, 0.2, (30, 2))]
        labels, centers, inertia, history = C.kmeans_trace(X, 3, seed=42)
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertGreaterEqual(len(history), 1)
        self.assertEqual(len(labels), 90)
        for a, b in zip(history, history[1:]):
            self.assertLessEqual(b, a + 1e-9)
        self.assertAlmostEqual(history[-1], inertia, places=6)

    def test_mf_socialmf_consistency_and_social_shrink(self):
        R = np.zeros((6, 5))
        R[0, 0] = R[1, 1] = R[2, 2] = 1.0
        W = np.zeros((6, 6))
        W[0, 1] = W[1, 0] = 1.0
        mf = RC.MF(k=3, epochs=5, seed=42).fit(R)
        smf0 = RC.SocialMF(k=3, epochs=5, alpha=0.0, seed=42).fit(R, W)
        np.testing.assert_allclose(mf.P_, smf0.P_)
        np.testing.assert_allclose(mf.Q_, smf0.Q_)
        # 纯社交正则: 无交互时 P 只受社交项驱动, 相邻用户向量距离应缩小
        R0 = np.zeros((6, 5))
        smf = RC.SocialMF(k=3, epochs=20, lr=0.05, alpha=0.6, seed=42).fit(R0, W)
        rng = np.random.default_rng(42)
        p0 = rng.normal(0, 0.1, (6, 3))
        d0 = np.linalg.norm(p0[0] - p0[1])
        d1 = np.linalg.norm(smf.P_[0] - smf.P_[1])
        self.assertLess(d1, d0)
        self.assertEqual(len(smf.loss_history_), 20)

    def test_evidence_substring_for_all_corpus(self):
        cli = llm_client.LLMClient(backend="mock")
        for t in self.d["texts"]:
            r = cli.moderate(t["text"])
            self.assertEqual(r["attempts"], 1)
            self.assertFalse(r["degraded"])
            self.assertIn(r["label"], llm_client.ALLOWED_LABELS)
            if r["label"] == "normal":
                self.assertEqual(r["evidence"], "")
            else:
                self.assertTrue(r["evidence"])
                self.assertIn(r["evidence"], t["text"])
                # 仅在原文确实含该标签触发词时要求证据覆盖命中词
                if llm_client.TRIGGER_PATTERNS[r["label"]].search(t["text"]):
                    self.assertIsNotNone(llm_client.TRIGGER_PATTERNS[r["label"]].search(r["evidence"]))

    def test_retry_and_fallback(self):
        text = "专业代写，课程资料免费领，加微信"
        good = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "x"}, ensure_ascii=False)

        class Scripted(llm_client.LLMClient):
            def __init__(self, outputs, **kw):
                super().__init__(backend="mock", **kw)
                self.outputs = list(outputs)

            def chat(self, messages, temperature=0.2, max_tokens=512):
                self.calls += 1
                self.last_chat_degraded = False
                return self.outputs.pop(0) if self.outputs else "not json"

        c1 = Scripted(["不是 JSON", good], max_retries=1)
        r1 = c1.moderate(text)
        self.assertEqual(r1["attempts"], 2)
        self.assertEqual(r1["label"], "ad")
        self.assertEqual(c1.retry_count, 1)
        self.assertEqual(c1.fallback_count, 0)
        self.assertIn(r1["evidence"], text)

        c2 = Scripted(["bad", "still bad"], max_retries=1)
        r2 = c2.moderate(text)
        self.assertTrue(r2["degraded"])
        self.assertEqual(r2["fallback"], "offline_rule")
        self.assertEqual(c2.fallback_count, 1)
        self.assertEqual(r2["attempts"], 2)
        self.assertIn(r2["evidence"], text)

        # 置信度越界被截断
        c3 = Scripted([json.dumps({"label": "ad", "confidence": 9})])
        r3 = c3.moderate(text)
        self.assertEqual(r3["confidence"], 1.0)


class TestRecommendAndApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = D.load_all(os.path.join(ROOT, "data"))
        cls.R = D.build_matrix(cls.d["inter"], len(cls.d["users"]), len(cls.d["items"]))
        cls.W = np.zeros((len(cls.d["users"]), len(cls.d["users"])))
        for a, b, w in D.social_edges(cls.d["social"], len(cls.d["users"])):
            cls.W[a, b] = cls.W[b, a] = w

    def test_hybrid_shape_and_stable_ranking(self):
        m = RC.SocialColdStartHybrid().fit(self.R, self.W, self.d["users"], self.d["items"])
        S = m.score(self.R)
        self.assertEqual(S.shape, self.R.shape)
        self.assertTrue(np.isfinite(S).all())
        row = S[0].copy()
        top = RC.topk_candidates(row, self.R[0], 10)
        self.assertEqual(top, RC.topk_candidates(row, self.R[0], 10))
        self.assertTrue(all(self.R[0, j] == 0 for j in top))

    def test_app_closed_loop(self):
        from fastapi.testclient import TestClient
        import main
        with TestClient(main.app) as c:
            self.assertEqual(c.post("/api/login", json={"user_id": "u0100"}).status_code, 200)
            self.assertEqual(c.post("/api/login", json={"user_id": "u9999"}).status_code, 404)
            r = c.get("/api/recommend", params={"user_id": "u0100", "k": 10})
            self.assertEqual(r.status_code, 200)
            recs = r.json()
            self.assertEqual(len(recs), 10)
            for rec in recs:
                self.assertTrue(rec["reason"])
                self.assertIn("evidence", rec)
                if rec["item_id"].startswith("i"):
                    self.assertEqual(self.R[99, main.ITEM_INDEX[rec["item_id"]]], 0)
            self.assertEqual(c.get("/api/recommend", params={"user_id": "bad"}).status_code, 404)
            self.assertEqual(c.get("/api/recommend", params={"user_id": "u0100", "k": 0}).status_code, 400)
            # 命中缓存
            stats0 = c.get("/api/stats").json()
            c.get("/api/recommend", params={"user_id": "u0100", "k": 10})
            stats1 = c.get("/api/stats").json()
            self.assertEqual(stats1["cache_hits"], stats0["cache_hits"] + 1)
            # 违规内容被拦截且不进入推荐池
            before = c.get("/api/stats").json()["published_items"]
            p_bad = c.post("/api/publish", json={"text": "专业代写，课程资料免费领，加微信", "user_id": "u0100"}).json()
            self.assertFalse(p_bad["published"])
            self.assertIn(p_bad["audit"]["evidence"], "专业代写，课程资料免费领，加微信")
            self.assertEqual(c.get("/api/stats").json()["published_items"], before)
            # 正常内容通过审核进入推荐池
            p_ok = c.post("/api/publish", json={"text": "今晚七点图书馆自习，有人一起吗", "user_id": "u0100"}).json()
            self.assertTrue(p_ok["published"])
            recs2 = c.get("/api/recommend", params={"user_id": "u0100", "k": 3}).json()
            self.assertEqual(recs2[0]["item_id"], p_ok["item_id"])
            self.assertEqual(c.get("/api/stats").json()["published_items"], before + 1)
            # 批量接口
            b = c.post("/api/recommend_batch", json={"user_ids": ["u0100", "u0101", "u0102"], "k": 5})
            self.assertEqual(b.status_code, 200)
            self.assertEqual(len(b.json()["results"]), 3)
            audit = c.get("/api/audit").json()
            self.assertGreaterEqual(len(audit), 2)
            self.assertIn("evidence", audit[-1])


if __name__ == "__main__":
    unittest.main()
