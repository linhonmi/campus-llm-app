"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF,
以及针对冷启动的社交邻居行为转移改进模型 SocialMFHybrid。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


def _stable_desc_order(scores):
    """按分数降序、分数相同按物品编号升序的稳定排序(跨 numpy 版本可复现)。"""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def topk_candidates(scores_row, train_row, k):
    """稳定排序后排除训练集已交互物品, 取前 k 个候选物品下标。"""
    order = _stable_desc_order(scores_row)
    return [int(j) for j in order if train_row[j] == 0][:k]


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(-S[j], kind="stable")[:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。

    修复说明: 基线先原地更新 P[i] 再用"新 P[i]"更新 Q[j], 与对目标函数做
    SGD 的梯度定义不符; 这里保存旧向量 P_i/Q_j 后同步更新。loss_history_
    记录每个 epoch 结束时的观测项目标值, 供收敛性检查。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def _loss(self, R, social_W=None, alpha=0.0):
        P, Q = self.P_, self.Q_
        pred = P @ Q.T
        obs = R > 0
        loss = float(((R[obs] - pred[obs]) ** 2).sum())
        loss += self.lam * float((P ** 2).sum() + (Q ** 2).sum())
        if social_W is not None and alpha:
            diff = P[:, None, :] - P[None, :, :]
            loss += alpha * float((social_W[:, :, None] * diff ** 2).sum())
        return loss

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        self.loss_history_ = []
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    pi = self.P_[i].copy()
                    qj = self.Q_[j].copy()
                    err = R[i, j] - pi @ qj
                    self.P_[i] = pi + self.lr * (err * qj - self.lam * pi)
                    self.Q_[j] = qj + self.lr * (err * pi - self.lam * qj)
            self.loss_history_.append(self._loss(R))
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    修复说明: 目标函数对 P_i 的梯度为 2*alpha*sum_j W_ij*(P_i-P_j), 下降
    方向应为"减去"该项; 基线却用 += 更新, 实际把关系紧密的用户推远, 与
    注释"让关系紧密的用户向量彼此靠近"相反。这里修正为 -= 2*alpha*diff。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        self.W_ = np.asarray(W, dtype=np.float64)
        self.loss_history_ = []
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    pi = self.P_[i].copy()
                    qj = self.Q_[j].copy()
                    err = R[i, j] - pi @ qj
                    self.P_[i] = pi + self.lr * (err * qj - self.lam * pi)
                    self.Q_[j] = qj + self.lr * (err * pi - self.lam * qj)
                # 社交正则: 让关系紧密的用户向量彼此靠近
                if self.W_[i].sum() > 0:
                    pi = self.P_[i].copy()
                    diff = (self.W_[i][:, None] * (pi - self.P_)).sum(axis=0)
                    self.P_[i] = pi - self.lr * 2.0 * self.alpha * diff
            self.loss_history_.append(self._loss(R, self.W_, self.alpha))
        return self

    def _loss(self, R, W, alpha):
        P, Q = self.P_, self.Q_
        pred = P @ Q.T
        obs = R > 0
        loss = float(((R[obs] - pred[obs]) ** 2).sum())
        loss += self.lam * float((P ** 2).sum() + (Q ** 2).sum())
        diff = P[:, None, :] - P[None, :, :]
        loss += alpha * float((W[:, :, None] * diff ** 2).sum())
        return loss

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialPopularity:
    """冷启动基线: 用社交邻居的历史交互做加权行为转移。

    neighbor(i, j) = sum_f W_if * R_fj / sum_f W_if, 再叠加全站热度先验。
    与 SocialMF 的隐向量正则不同, 它直接复用邻居"点过什么"的显式信号。
    """

    def __init__(self, pop_weight=0.2):
        self.pop_weight = pop_weight

    def fit(self, R, W):
        R = np.asarray(R, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        deg = W.sum(axis=1)
        self.Wn_ = W / np.maximum(deg, 1e-12)[:, None]
        self.neighbor_profile_ = self.Wn_ @ R
        pop = R.sum(axis=0)
        self.pop_ = pop / max(float(pop.max()), 1e-12)
        return self

    def score(self, R):
        return self.neighbor_profile_ + self.pop_weight * self.pop_[None, :]


def _minmax_rows(S):
    lo = S.min(axis=1, keepdims=True)
    hi = S.max(axis=1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-12)


class SocialColdStartHybrid:
    """冷启动改进方案: 协同信号 + 类别偏好 + 社交邻居行为 + 好友内容 + 热度。

    各分量(均为逐用户归一化后的 0~1 分数):
      knn       ItemKNN 协同过滤分数
      cat_own   用户已交互内容的类别偏好 × 类内热门内容
      cat_nbr   社交邻居的类别偏好 × 类内热门内容
      nbr_item  社交邻居交互过的内容画像(sum_f W_if R_fj)
      owner     好友发布的内容(物品 owner_id 是否在用户好友集中, 按关系权重加权)
      pop       全站内容热度
    默认权重来自验证集搜索(见 reports/recommend_tuning.json), 不使用测试集调参。
    """

    DEFAULT_WEIGHTS = {"knn": 0.5, "cat_own": 1.0, "cat_nbr": 0.0,
                       "nbr_item": 0.2, "owner": 1.0, "pop": 0.0}

    def __init__(self, weights=None, topk=30):
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.topk = topk

    def fit(self, R, W, users=None, items=None):
        R = np.asarray(R, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        n, m = R.shape
        self.R_ = R
        self.parts_ = {}
        self.knn_ = ItemKNN(self.topk).fit(R)
        self.parts_["knn"] = _minmax_rows(self.knn_.score(R))
        deg = W.sum(axis=1)
        Wn = W / np.maximum(deg, 1e-12)[:, None]
        self.parts_["nbr_item"] = _minmax_rows(Wn @ R)
        pop = (R > 0).sum(axis=0).astype(np.float64)   # 训练集内二值交互次数
        self.parts_["pop"] = np.tile(pop / max(float(pop.max()), 1e-12), (n, 1))
        self.parts_["cat_own"] = np.zeros((n, m))
        self.parts_["cat_nbr"] = np.zeros((n, m))
        self.parts_["owner"] = np.zeros((n, m))
        if users is not None and items is not None:
            uid = {u["user_id"]: i for i, u in enumerate(users)}
            cats = sorted({it["category"] for it in items})
            cidx = {c: k for k, c in enumerate(cats)}
            item_cat = np.array([cidx[it["category"]] for it in items])
            onehot = np.eye(len(cats))[item_cat]
            # 类内热门内容(用训练集二值交互次数, 类内归一化)
            cat_item = np.zeros((len(cats), m))
            for c in range(len(cats)):
                mask = item_cat == c
                vals = pop[mask]
                cat_item[c, mask] = vals / max(float(vals.max()), 1e-12)
            own_cat = R @ onehot
            own_cat = own_cat / np.maximum(own_cat.sum(axis=1, keepdims=True), 1e-12)
            nbr_cat = (Wn @ R) @ onehot
            nbr_cat = nbr_cat / np.maximum(nbr_cat.sum(axis=1, keepdims=True), 1e-12)
            self.parts_["cat_own"] = own_cat @ cat_item
            self.parts_["cat_nbr"] = nbr_cat @ cat_item
            owner_idx = np.array([uid[it["owner_id"]] for it in items])
            owner_aff = W[:, owner_idx]
            self.parts_["owner"] = _minmax_rows(owner_aff)
        return self

    def score(self, R):
        S = np.zeros_like(self.R_, dtype=np.float64)
        for name, w in self.weights.items():
            if w:
                S = S + w * self.parts_[name]
        return S


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = topk_candidates(S[i], R_train[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = topk_candidates(S[i], R_train[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = topk_candidates(S[i], R_train[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))
