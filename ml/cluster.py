"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _sqdist(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def _kmeans_once(X, k, seed=42, iters=100, record_history=False):
    """一次 K-Means 运行: 随机选点初始化 + 最近质心分配 + 质心更新。

    修复说明:
      1) 基线把 labels 初始化为全 0 并在更新质心前判断收敛, 首轮若恰好全部
         落到第 0 簇会直接退出且质心仍是初始点; 这里用 -1 初始化;
      2) 出现空簇时把离自身质心最远的样本改派给空簇, 避免除零/NaN;
      3) 增加 record_history 选项记录每轮 inertia, 供收敛曲线实验使用。
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    C = X[rng.choice(n, k, replace=False)].copy()
    labels = np.full(n, -1, dtype=int)
    history = []
    for _ in range(iters):
        d = _sqdist(X, C)
        new = d.argmin(axis=1)
        # 空簇处理: 把离当前质心最远的样本改派给空簇
        for j in range(k):
            if not (new == j).any():
                new[int(d.min(axis=1).argmax())] = j
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            C[j] = X[labels == j].mean(axis=0)
        if record_history:
            history.append(float(((X - C[labels]) ** 2).sum()))
    inertia = float(((X - C[labels]) ** 2).sum())
    if record_history and (not history or history[-1] != inertia):
        history.append(inertia)
    return labels, C, inertia, history


def kmeans(X, k, seed=42, iters=100, n_init=1):
    """标准 K-Means; n_init>1 时多次随机初始化并保留 inertia 最小的一次。"""
    best = None
    for run in range(n_init):
        labels, C, inertia, _ = _kmeans_once(X, k, seed + run * 1000, iters)
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    return best


def kmeans_trace(X, k, seed=42, iters=100):
    """返回 (labels, centers, inertia, 每轮 inertia 历史), 用于收敛曲线。"""
    return _kmeans_once(X, k, seed, iters, record_history=True)


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels.tolist()) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, iters=100, n_init=1):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed, iters, n_init)
        out.append((k, silhouette(X, labels), inertia))
    return out
