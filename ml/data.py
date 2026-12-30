"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def build_text_matrix(texts):
    """词袋(单字) + 二元特征(相邻两字), 返回 X, y, vocab。

    修复说明: 基线只统计了单字词袋, 与"词袋 + 二元特征"的说明不符。
    二元特征能区分"资料""代写""手机号"等跨字线索, 对审核类短文本尤为重要。
    """
    docs = []
    for t in texts:
        s = t["text"]
        feats = list(s) + [s[i:i + 2] for i in range(len(s) - 1)]
        docs.append(feats)
    vocab = {w: i for i, w in enumerate(
        sorted({f for fs in docs for f in fs}))}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, feats in enumerate(docs):
        for f in feats:
            X[i, vocab[f]] += 1.0
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)
