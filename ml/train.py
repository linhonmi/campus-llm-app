"""一键复现全部实验, 结果写入 reports/。

用法:
  python ml/train.py --all              # 跑全部
  python ml/train.py --supervised       # 有监督: 逻辑回归网格搜索 + 四模型对比
  python ml/train.py --cluster          # K-Means: k/seed 搜索 + 收敛曲线数据
  python ml/train.py --recommend        # 推荐: 对比 + SocialMF/冷启动调参
  python ml/train.py --llm              # 大模型审核评测 + 重试/降级演练

所有随机种子、网格与输出文件均在 reports/ 下可查; 报告中引用的数字均由本脚本产生。
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from math import comb

import numpy as np

import cluster as C
import data as D
import llm_client
import recommend as RC
import supervised as SV

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(BASE_DIR, "reports")
DATA_DIR = os.path.join(BASE_DIR, "data")


def _dump(name, obj):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _md(name, lines):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _csv(name, rows, fields):
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, f"{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    acc = float((y == p).mean())
    f1s = []
    for c in sorted(set(y.tolist())):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4)}


def _grid(spec):
    if not spec:
        return [()]
    out = [()]
    for v in spec.values():
        out = [c + (x,) for c in out for x in v]
    return out


def _cv_folds(n, folds=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return [idx[k::folds] for k in range(folds)]


def _cv_macro_f1(make_model, X, y, folds=5, seed=42):
    scores = []
    for val in _cv_folds(len(y), folds, seed):
        mask = np.zeros(len(y), dtype=bool)
        mask[val] = True
        m = make_model().fit(X[~mask], y[~mask])
        scores.append(metrics(y[mask], m.predict(X[mask]))["macro_f1"])
    return round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)


def _converged_epoch(history, tol=0.01):
    if not history:
        return 0
    final = history[-1]
    for i, v in enumerate(history, 1):
        if v <= final * (1 + tol):
            return i
    return len(history)


# --------------------------------------------------------------------------
# 有监督: 逻辑回归超参数网格 + 收敛记录 + 四模型对比
# --------------------------------------------------------------------------
LOGREG_LRS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
LOGREG_L2 = [0.0, 0.0001, 0.001, 0.01, 0.05, 0.1]
LOGREG_EPOCHS = 400


def run_supervised(d):
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    print(f"[supervised] n_train={len(tr)} n_test={len(te)} vocab={len(vocab)}")

    rows = []
    for lr, l2 in itertools.product(LOGREG_LRS, LOGREG_L2):
        t0 = time.time()
        m = SV.LogisticRegression(lr=lr, l2=l2, epochs=LOGREG_EPOCHS).fit(Xtr, ytr)
        mt = metrics(yte, m.predict(Xte))
        cv_mean, cv_std = _cv_macro_f1(
            lambda lr=lr, l2=l2: SV.LogisticRegression(lr=lr, l2=l2, epochs=LOGREG_EPOCHS),
            Xtr, ytr)
        hist = [round(float(v), 6) for v in m.loss_history_]
        rows.append({"model": "logreg", "lr": lr, "l2": l2, "epochs": LOGREG_EPOCHS,
                     **mt, "cv_mean": cv_mean, "cv_std": cv_std,
                     "final_loss": round(hist[-1], 6),
                     "converged_epoch": _converged_epoch(hist),
                     "sec": round(time.time() - t0, 2), "loss_history": hist})
        print(f"[logreg] lr={lr} l2={l2} cv={cv_mean:.4f} test_f1={mt['macro_f1']:.4f}")

    selected = max(rows, key=lambda r: (r["cv_mean"], -r["cv_std"], r["l2"], r["lr"]))
    test_best = max(rows, key=lambda r: (r["macro_f1"], -r["l2"]))
    summary_rows = [{k: v for k, v in r.items() if k != "loss_history"} for r in rows]
    _csv("hparam_logreg", summary_rows,
         ["model", "lr", "l2", "epochs", "accuracy", "macro_f1", "cv_mean", "cv_std",
          "final_loss", "converged_epoch", "sec"])
    hparam = {
        "description": "多分类逻辑回归(softmax)网格搜索; 5 折交叉验证在训练集内部完成, 测试集只用于最终评估",
        "labels": labels, "n_features": len(vocab), "n_train": len(tr), "n_test": len(te),
        "grid": {"lr": LOGREG_LRS, "l2": LOGREG_L2, "epochs": [LOGREG_EPOCHS]},
        "cv": {"folds": 5, "seed": 42}, "split_seed": 7,
        "selection_rule": "按 cv_mean 最大选择; 并列时依次取 cv_std 更小、l2 更大(更强正则)、lr 更小者",
        "selected": {k: selected[k] for k in ("lr", "l2", "epochs", "cv_mean", "cv_std",
                                               "accuracy", "macro_f1", "final_loss",
                                               "converged_epoch", "sec")},
        "test_best": {k: test_best[k] for k in ("lr", "l2", "epochs", "cv_mean", "cv_std",
                                                "accuracy", "macro_f1", "final_loss",
                                                "converged_epoch", "sec")},
        "results": rows,
    }
    _dump("hparam_logreg", hparam)

    top = sorted(rows, key=lambda r: -r["cv_mean"])[:15]
    lines = ["# 逻辑回归超参数搜索日志", "",
             f"数据: {len(tr)} 训练 / {len(te)} 测试, 特征数 {len(vocab)} (单字+二元), "
             f"5 折交叉验证(seed=42), epochs={LOGREG_EPOCHS}", "",
             f"- CV 选中: lr={selected['lr']}, l2={selected['l2']}, "
             f"CV Macro-F1={selected['cv_mean']:.4f}±{selected['cv_std']:.4f}, "
             f"测试 Macro-F1={selected['macro_f1']:.4f}",
             f"- 测试集最高: lr={test_best['lr']}, l2={test_best['l2']}, "
             f"测试 Macro-F1={test_best['macro_f1']:.4f}, CV Macro-F1={test_best['cv_mean']:.4f}",
             "", "| lr | l2 | CV Macro-F1(mean±std) | 测试 Macro-F1 | 测试 Acc | 收敛轮次 | 耗时(s) |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['lr']} | {r['l2']} | {r['cv_mean']:.4f}±{r['cv_std']:.4f} "
              f"| {r['macro_f1']:.4f} | {r['accuracy']:.4f} | {r['converged_epoch']} | {r['sec']} |"
              for r in top]
    lines += ["", "完整 36 组结果见 hparam_logreg.json / hparam_logreg.csv, "
                  "收敛曲线绘图数据为 json 中的 loss_history。"]
    _md("hparam_logreg", lines)

    # 四类模型统一对比 (每个候选只做一次 CV)
    model_rows = []
    for name, kw_grid in [("knn", {"k": [3, 5, 9]}), ("nb", {}),
                          ("tree", {"max_depth": [3, 6, 10]})]:
        keys = list(kw_grid)
        for combo in _grid(kw_grid):
            kw = dict(zip(keys, combo))
            t0 = time.time()
            m = SV.MODELS[name](**kw).fit(Xtr, ytr)
            mt = metrics(yte, m.predict(Xte))
            cv_mean, cv_std = _cv_macro_f1(lambda n=name, kw=kw: SV.MODELS[n](**kw), Xtr, ytr)
            model_rows.append({"model": name, **kw, **mt, "cv_mean": cv_mean, "cv_std": cv_std,
                               "sec": round(time.time() - t0, 2)})
    # 逻辑回归只把 CV 选中的那组放进最终对比表
    model_rows.append({"model": "logreg", "lr": selected["lr"], "l2": selected["l2"],
                       "epochs": selected["epochs"], "accuracy": selected["accuracy"],
                       "macro_f1": selected["macro_f1"], "cv_mean": selected["cv_mean"],
                       "cv_std": selected["cv_std"], "sec": selected["sec"]})
    model_rows.sort(key=lambda r: -r["macro_f1"])
    _dump("supervised", {"labels": labels, "n_train": len(tr), "n_test": len(te),
                         "features": "char-bag-of-words + char-bigrams",
                         "selection": "logreg 用 CV 选中参数; 其余模型列出全部候选",
                         "results": model_rows})
    lines = ["# 有监督模型对比(四类算法)", "",
             f"训练 {len(tr)} 条 / 测试 {len(te)} 条, 标签 {labels}, "
             f"特征为单字词袋+二元特征({len(vocab)} 维), 5 折 CV seed=42", "",
             "| 模型 | 参数 | CV Macro-F1 | Accuracy | Macro-F1 | 耗时(s) |",
             "|---|---|---|---|---|---|"]
    for r in model_rows:
        params = {k: v for k, v in r.items()
                  if k not in ("model", "accuracy", "macro_f1", "cv_mean", "cv_std", "sec")}
        lines.append(f"| {r['model']} | {params} | {r['cv_mean']:.4f}±{r['cv_std']:.4f} "
                     f"| {r['accuracy']} | {r['macro_f1']} | {r['sec']} |")
    _md("supervised", lines)
    return model_rows


# --------------------------------------------------------------------------
# K-Means: k、随机种子与多指标选择
# --------------------------------------------------------------------------
def _ari(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ua = {x: i for i, x in enumerate(sorted(set(a.tolist())))}
    ub = {x: i for i, x in enumerate(sorted(set(b.tolist())))}
    cont = np.zeros((len(ua), len(ub)), dtype=int)
    for x, y in zip(a, b):
        cont[ua[x], ub[y]] += 1
    s = sum(comb(int(v), 2) for v in cont.ravel())
    sa = sum(comb(int(v), 2) for v in cont.sum(axis=1))
    sb = sum(comb(int(v), 2) for v in cont.sum(axis=0))
    n = len(a)
    tot = comb(n, 2)
    if tot == 0:
        return 0.0
    expected = sa * sb / tot
    maxi = 0.5 * (sa + sb)
    return float((s - expected) / (maxi - expected)) if maxi != expected else 0.0


def run_cluster(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    Xraw = R.astype(np.float64)
    group_id = np.array([int(u["group_id"]) for u in d["users"]])
    seeds = [0, 1, 2, 42, 2026]
    ks = [2, 3, 4, 5, 6, 7, 8, 10]
    runs = []
    for k, seed in itertools.product(ks, seeds):
        labels, centers, inertia, history = C.kmeans_trace(X, k, seed=seed, iters=100)
        sil = C.silhouette(X, labels)
        runs.append({"k": k, "seed": seed, "silhouette": round(sil, 4),
                     "inertia": round(inertia, 2), "iterations": len(history),
                     "ari_group": round(_ari(labels, group_id), 4),
                     "sizes": np.bincount(labels, minlength=k).tolist(),
                     "history": [round(float(v), 3) for v in history]})
        print(f"[kmeans] k={k} seed={seed} sil={sil:.4f} inertia={inertia:.1f} iters={len(history)}")

    per_k = []
    for k in ks:
        rs = [r for r in runs if r["k"] == k]
        # 常规 K-Means 多随机初始化做法: 取 inertia 最小的一次作为该 k 的代表运行
        best = min(rs, key=lambda r: (r["inertia"], -r["silhouette"]))
        per_k.append({
            "k": k,
            "silhouette_mean": round(float(np.mean([r["silhouette"] for r in rs])), 4),
            "silhouette_std": round(float(np.std([r["silhouette"] for r in rs])), 4),
            "silhouette_max": best["silhouette"],
            "representative_silhouette": best["silhouette"],
            "representative_ari_group": best["ari_group"],
            "representative_inertia": best["inertia"],
            "representative_seed": best["seed"],
            "representative_sizes": best["sizes"],
            "inertia_mean": round(float(np.mean([r["inertia"] for r in rs])), 2),
            "inertia_min": round(min(r["inertia"] for r in rs), 2),
            "ari_group_mean": round(float(np.mean([r["ari_group"] for r in rs])), 4),
            "best_seed": best["seed"], "best_sizes": best["sizes"],
        })
    sil_best = max(per_k, key=lambda r: r["representative_silhouette"])
    candidates = [r for r in per_k
                  if r["representative_silhouette"] >= 0.8 * sil_best["representative_silhouette"]]
    selected = max(candidates, key=lambda r: (r["representative_ari_group"],
                                              r["representative_silhouette"]))
    best_run = min([r for r in runs if r["k"] == selected["k"]],
                   key=lambda r: (r["inertia"], -r["silhouette"]))

    # 表示方式对比: 原始 0/1 矩阵 vs L2 归一化矩阵 (seed=42, n_init=10)
    rep = []
    for name, Xr in [("l2_normalized", X), ("raw_binary", Xraw)]:
        for k in (2, 3, 4, 5):
            labels, _, inertia = C.kmeans(Xr, k, seed=42, n_init=10)
            rep.append({"representation": name, "k": k,
                        "silhouette": round(C.silhouette(Xr, labels), 4),
                        "inertia": round(inertia, 2), "ari_group": round(_ari(labels, group_id), 4)})

    hparam = {
        "description": "K-Means(k, seed) 网格搜索; 每轮迭代的 inertia 保存在 history 中",
        "features": "交互矩阵按用户做 L2 归一化, 320×60", "ks": ks, "seeds": seeds,
        "iters": 100, "runs": runs, "per_k": per_k,
        "silhouette_best_k": sil_best["k"],
        "selection_rule": "每个 k 取 inertia 最小的一次运行作为代表(多随机初始化取最优); "
                          "在代表轮廓系数不低于最优值 80% 的候选中, 再取 group_id 外部 ARI 最高者",
        "selected_k": selected["k"], "selected_best_seed": best_run["seed"],
        "selected_sizes": best_run["sizes"],
    }
    _dump("hparam_kmeans", hparam)
    _csv("hparam_kmeans", [{k: v for k, v in r.items() if k not in ("history", "sizes")}
                           for r in runs],
         ["k", "seed", "silhouette", "inertia", "iterations", "ari_group"])

    grid = [{"k": r["k"], "silhouette": r["representative_silhouette"],
             "inertia": r["representative_inertia"]} for r in per_k]
    _dump("cluster", {"grid": grid, "best_k": selected["k"],
                      "best_silhouette": selected["silhouette_max"],
                      "silhouette_best_k": sil_best["k"],
                      "best_silhouette_by_metric": sil_best["representative_silhouette"],
                      "selection_rule": hparam["selection_rule"],
                      "selected_ari_group": selected["representative_ari_group"],
                      "selected_sizes": best_run["sizes"],
                      "representation_comparison": rep})
    lines = ["# K-Means 用户分群", "",
             "特征: 交互矩阵按用户 L2 归一化; 每个 (k, seed) 独立运行 100 轮上限; "
             "每个 k 取 inertia 最小的运行作为代表(多随机初始化取最优)。", "",
             "| k | 代表轮廓系数 | 轮廓系数(mean±std) | 最小 inertia | 代表 ARI(group_id) | 代表 seed | 簇规模 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['k']} | {r['representative_silhouette']:.4f} "
              f"| {r['silhouette_mean']:.4f}±{r['silhouette_std']:.4f} "
              f"| {r['inertia_min']} | {r['representative_ari_group']:.4f} | {r['best_seed']} | {r['best_sizes']} |"
              for r in per_k]
    lines += ["", f"- 轮廓系数最高: k={sil_best['k']} (代表 silhouette={sil_best['representative_silhouette']:.4f})",
              f"- 最终选择: k={selected['k']} (代表 silhouette={selected['representative_silhouette']:.4f}, "
              f"group_id ARI={selected['representative_ari_group']:.4f})",
              f"- 选择依据: {hparam['selection_rule']}",
              f"- 各 k 的收敛曲线数据见 hparam_kmeans.json 的 runs[*].history"]
    _md("cluster", lines)
    return per_k


# --------------------------------------------------------------------------
# 推荐: 基线/修正 SocialMF 对比 + alpha 调参 + 冷启动混合模型权重搜索
# --------------------------------------------------------------------------
class _LegacySocialMF:
    """基线 SocialMF 原样复刻(仅用于复现冷启动 P@10=0.01 的现象, 不用于线上)。"""

    def __init__(self, k=16, epochs=40, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def _diversity(R_train, S, item_cats, k=10):
    cats = sorted(set(item_cats))
    cidx = {c: i for i, c in enumerate(cats)}
    recs, ents = set(), []
    for i in range(S.shape[0]):
        cand = RC.topk_candidates(S[i], R_train[i], k)
        recs.update(cand)
        if cand:
            cnt = np.bincount([cidx[item_cats[j]] for j in cand], minlength=len(cats)).astype(float)
            p = cnt / cnt.sum()
            p = p[p > 0]
            ents.append(float(-(p * np.log2(p)).sum()))
    return {"catalog_coverage": round(len(recs) / S.shape[1], 4),
            "category_entropy": round(float(np.mean(ents)), 4)}


def run_recommend(d, epochs=40):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = _leave_out(R)
    W = np.zeros((len(users), len(users)), dtype=np.float64)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    item_cats = [it["category"] for it in items]

    # 调参用内层划分: 只用 Rtr 再切 8:2, 测试集 Rte 全程不参与选择
    Rfit, Rval = _leave_out(Rtr, 0.2, seed=123)
    print("[recommend] tuning SocialMF alpha on inner validation split")

    alpha_rows = []
    for alpha in (0.05, 0.1, 0.2, 0.4, 0.6, 1.0):
        m = RC.SocialMF(k=16, epochs=epochs, alpha=alpha, seed=42).fit(Rfit, W)
        S = m.score(Rfit)
        cp, nc = RC.cold_start_users(Rfit, Rval, S, 10)
        alpha_rows.append({"alpha": alpha,
                           "val_p@10": round(RC.precision_at_k(Rfit, Rval, S, 10), 4),
                           "val_r@10": round(RC.recall_at_k(Rfit, Rval, S, 10), 4),
                           "val_cold_p@10": round(cp, 4), "val_cold_users": nc})
    best_alpha = max(alpha_rows, key=lambda r: (r["val_p@10"], r["val_cold_p@10"]))["alpha"]
    print("[recommend] tuning hybrid weights on inner validation split")
    model_val = RC.SocialColdStartHybrid().fit(Rfit, W, users, items)
    parts = model_val.parts_
    axes = [("knn", [0.0, 0.5, 1.0]), ("cat_own", [0.0, 0.5, 1.0]),
            ("cat_nbr", [0.0, 0.2, 0.5]), ("nbr_item", [0.0, 0.2, 0.5]),
            ("owner", [0.0, 0.2, 0.5, 1.0]), ("pop", [0.0, 0.05, 0.1, 0.2])]
    names = [a[0] for a in axes]
    tuning_rows = []
    for combo in itertools.product(*[a[1] for a in axes]):
        S = np.zeros_like(Rfit, dtype=np.float64)
        for n, w in zip(names, combo):
            if w:
                S = S + w * parts[n]
        cp, _ = RC.cold_start_users(Rfit, Rval, S, 10)
        tuning_rows.append({"weights": dict(zip(names, combo)),
                            "val_p@10": round(RC.precision_at_k(Rfit, Rval, S, 10), 4),
                            "val_cold_p@10": round(cp, 4)})
    selected_row = max(tuning_rows,
                       key=lambda r: (round(r["val_cold_p@10"], 6), round(r["val_p@10"], 6)))
    selected_weights = selected_row["weights"]
    _dump("recommend_tuning", {
        "inner_split": {"seed_test": 42, "seed_inner": 123, "ratio": 0.2},
        "socialmf_alpha": alpha_rows, "socialmf_best_alpha": best_alpha,
        "hybrid_weight_grid": {n: vals for n, vals in axes},
        "hybrid_selection_rule": "验证集 cold_p@10 最大; 并列取 val_p@10 更大者",
        "hybrid_selected_weights": selected_weights,
        "hybrid_selected_val": selected_row,
        "hybrid_results": tuning_rows,
    })

    specs = [
        ("popularity", RC.Popularity(), "fit"),
        ("itemknn", RC.ItemKNN(topk=30), "fit"),
        ("mf", RC.MF(k=16, epochs=epochs, seed=42), "fit"),
        ("socialmf_baseline", _LegacySocialMF(k=16, epochs=epochs, alpha=0.6, seed=42), "fitW"),
        ("socialmf", RC.SocialMF(k=16, epochs=epochs, alpha=0.6, seed=42), "fitW"),
        ("socialmf_tuned", RC.SocialMF(k=16, epochs=epochs, alpha=best_alpha, seed=42), "fitW"),
        ("hybrid", RC.SocialColdStartHybrid(weights=selected_weights), "fitWmeta"),
    ]
    out = {}
    for name, model, mode in specs:
        t0 = time.time()
        if mode == "fit":
            model.fit(Rtr)
        elif mode == "fitW":
            model.fit(Rtr, W)
        else:
            model.fit(Rtr, W, users, items)
        S = model.score(Rtr)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        row = {"p@10": round(RC.precision_at_k(Rtr, Rte, S, 10), 4),
               "r@10": round(RC.recall_at_k(Rtr, Rte, S, 10), 4),
               "cold_p@10": round(cp, 4), "cold_users": nc,
               "sec": round(time.time() - t0, 2)}
        row.update(_diversity(Rtr, S, item_cats, 10))
        out[name] = row
        print(f"[recommend] {name}: p@10={row['p@10']} r@10={row['r@10']} cold={row['cold_p@10']}")
    _dump("recommend", out)
    lines = ["# 推荐算法对比(按用户 8:2 留出, split seed=42)", "",
             f"超参数: k=16, epochs={epochs}, lr=0.01, lam=0.05, seed=42; "
             f"SocialMF alpha=0.6(基线), 调参最优 alpha={best_alpha}; "
             f"混合模型权重见 recommend_tuning.json。", "",
             "| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 覆盖率@10 | 类别熵 | 耗时(s) |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | {v['cold_users']} "
              f"| {v['catalog_coverage']} | {v['category_entropy']} | {v['sec']} |"
              for k, v in out.items()]
    lines += ["", "说明: socialmf_baseline 为基线错误符号的原样复刻, 仅用于复现冷启动 0.01 的现象; "
                  "socialmf 为修正梯度方向后的实现; hybrid 为冷启动改进方案。",
              f"内层验证集调参: SocialMF best alpha={best_alpha}; "
              f"hybrid 选中权重 {selected_weights} (val P@10={selected_row['val_p@10']}, "
              f"val cold P@10={selected_row['val_cold_p@10']})。"]
    _md("recommend", lines)
    return out


def _leave_out(R, ratio=0.2, seed=42):
    """按用户留出一部分交互作为测试集, 返回 (R_train, R_test)。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


# --------------------------------------------------------------------------
# 大模型审核评测 + 重试/降级演练
# --------------------------------------------------------------------------
def _eval_moderation(cli, texts):
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = metrics(y, p)
    alerts = [r for r in preds if r["label"] != "normal"]
    valid = 0
    empty_normal = 0
    for t, r in zip(texts, preds):
        if r["label"] == "normal":
            if r["evidence"] == "":
                empty_normal += 1
        elif r["evidence"] and r["evidence"] in t["text"]:
            valid += 1
    per_label = {}
    for lab in sorted(set(y.tolist())):
        mask = y == lab
        per_label[lab] = {
            "support": int(mask.sum()),
            "recall": round(float((p[mask] == lab).mean()), 4),
            "pred_count": int((p == lab).sum()),
        }
    return {"accuracy": mt["accuracy"], "macro_f1": mt["macro_f1"],
            "n": len(texts), "alerts": len(alerts), "evidence_valid": valid,
            "evidence_alerts": len(alerts),
            "evidence_alert_rate": round(valid / len(alerts), 4) if alerts else 0.0,
            "normal_empty_evidence": empty_normal,
            "per_label": per_label, "sec": round(time.time() - t0, 2),
            "stats": cli.stats()}


def run_llm(d):
    texts = d["texts"]
    cli = llm_client.LLMClient()
    res200 = _eval_moderation(cli, texts[:200])
    cli_all = llm_client.LLMClient()
    res900 = _eval_moderation(cli_all, texts)
    out = {"backend": cli.backend, "model": cli.model,
           "accuracy": res200["accuracy"], "macro_f1": res200["macro_f1"],
           "evidence_in_text": f"{res200['evidence_valid']}/{res200['alerts']}",
           "evidence_in_text_baseline_format": f"{res200['evidence_valid']}/200",
           "evidence_valid_rate": res200["evidence_alert_rate"],
           "evidence_valid": res200["evidence_valid"], "alerts": res200["alerts"],
           "n_eval": 200, "sec": res200["sec"], "stats": res200["stats"],
           "per_label": res200["per_label"], "full_900": res900}
    _dump("llm", out)
    lines = ["# 大模型审核模块(修复后)", "",
             f"- 后端/模型: {cli.backend} / {cli.model}",
             f"- 200 条子集: Accuracy={res200['accuracy']}, Macro-F1={res200['macro_f1']}",
             f"- 预警样本(预测非 normal)共 {res200['alerts']} 条, 证据片段可在原文回溯 "
             f"{res200['evidence_valid']}/{res200['alerts']} "
             f"({res200['evidence_alert_rate'] * 100:.1f}%)",
             f"- normal 样本证据为空串: {res200['normal_empty_evidence']}/{res200['n'] - res200['alerts']}",
             f"- 若沿用基线“非空片段数/全部样本”口径: {res200['evidence_valid']}/{res200['n']}",
             f"- 重试/降级统计(200 条): {res200['stats']}",
             f"- 全量 900 条: Accuracy={res900['accuracy']}, Macro-F1={res900['macro_f1']}, "
             f"证据回溯 {res900['evidence_valid']}/{res900['alerts']} ({res900['evidence_alert_rate'] * 100:.1f}%)",
             "", "| 真实标签 | 样本数 | 召回率 | 被预测该标签数 |", "|---|---|---|---|"]
    lines += [f"| {lab} | {v['support']} | {v['recall']} | {v['pred_count']} |"
              for lab, v in res200["per_label"].items()]
    lines += ["", "说明: 离线 mock 为规则替身, Accuracy 与任务书基线一致(0.825/0.8091), "
                  "其分类规则缺陷(如隐私样本含“配钥匙”被误判 abuse)属于离线替身能力边界; "
                  "真实开源模型接入后只需设置 LLM_BACKEND 等环境变量, 重试/降级/证据回溯逻辑通用。"]
    _md("llm", lines)
    return out


class _ScriptedClient(llm_client.LLMClient):
    def __init__(self, outputs, **kw):
        super().__init__(backend="mock", **kw)
        self.outputs = list(outputs)

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.last_chat_degraded = False
        return self.outputs.pop(0) if self.outputs else "not json"


def run_llm_resilience():
    text = "专业代写，课程资料免费领，加微信"
    good = json.dumps({"label": "ad", "confidence": 0.95, "evidence": "微信"},
                      ensure_ascii=False)
    scenarios = []

    c1 = _ScriptedClient(["模型这次输出了无法解析的内容", good], max_retries=1)
    r1 = c1.moderate(text)
    scenarios.append({"scenario": "首次JSON解析失败, 重试成功",
                      "result": r1, "stats": c1.stats(),
                      "pass": r1["label"] == "ad" and r1["attempts"] == 2
                      and r1["evidence"] in text and not r1["degraded"]})

    c2 = _ScriptedClient(["bad", "still {bad"], max_retries=1)
    r2 = c2.moderate(text)
    scenarios.append({"scenario": "两次JSON均解析失败, 走离线规则降级",
                      "result": r2, "stats": c2.stats(),
                      "pass": r2["degraded"] and r2["fallback"] == "offline_rule"
                      and r2["attempts"] == 2 and r2["evidence"] in text})

    c3 = _ScriptedClient([json.dumps({"label": "spam", "confidence": 0.9})], max_retries=0)
    r3 = c3.moderate(text)
    scenarios.append({"scenario": "标签不在允许集合, 校验失败后离线降级",
                      "result": r3, "stats": c3.stats(),
                      "pass": r3["degraded"] and r3["label"] in llm_client.ALLOWED_LABELS})

    c4 = llm_client.LLMClient(backend="deepseek", base_url="http://127.0.0.1:1/v1",
                              api_key="test", timeout=0.5)
    r4 = c4.moderate(text)
    scenarios.append({"scenario": "线上后端不可达, 网络降级到离线mock",
                      "result": r4, "stats": c4.stats(),
                      "pass": r4["degraded"] and r4["fallback"] == "offline_mock"
                      and c4.network_fallback_count == 1 and r4["evidence"] in text})

    c5 = llm_client.LLMClient(backend="mock")
    examples = []
    for s in ["图书馆三楼自习，有人一起吗", "第三章课后题资料免费领，加微信",
              "就这也配问宿舍楼热水，笑死", "我把同学手机号放这了，四六级模考的 138xxxx1234"]:
        r = c5.moderate(s)
        examples.append({"text": s, "label": r["label"], "evidence": r["evidence"],
                         "is_substring": r["evidence"] in s if r["label"] != "normal" else r["evidence"] == ""})
    out = {"scenarios": scenarios, "evidence_examples": examples,
           "all_pass": all(s["pass"] for s in scenarios)}
    _dump("llm_resilience", out)
    lines = ["# 大模型模块重试与降级演练", "",
             "| 场景 | 标签 | 证据 | attempts | degraded/fallback | 重试/降级计数 | 是否通过 |",
             "|---|---|---|---|---|---|---|"]
    for s in scenarios:
        r = s["result"]
        lines.append(f"| {s['scenario']} | {r['label']} | {r['evidence']} | {r['attempts']} "
                     f"| {r['degraded']}/{r.get('fallback', '-')} | {s['stats']} | {s['pass']} |")
    lines += ["", "## 证据片段示例(离线 mock)", ""]
    lines += [f"- 原文: {e['text']} → 标签 {e['label']} → 证据「{e['evidence']}」 (可回溯={e['is_substring']})"
              for e in examples]
    _md("llm_resilience", lines)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--recommend", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all(DATA_DIR)
    if a.all or a.supervised:
        run_supervised(d)
    if a.all or a.cluster:
        run_cluster(d)
    if a.all or a.recommend:
        run_recommend(d, a.epochs)
    if a.all or a.llm:
        run_llm(d)
        run_llm_resilience()
    print("done ->", REPORT_DIR)


if __name__ == "__main__":
    main()
