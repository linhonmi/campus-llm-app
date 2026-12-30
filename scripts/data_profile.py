"""数据说明书统计: python scripts/data_profile.py -> reports/data_profile.json / .md"""
import csv
import json
import os
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "reports")
import sys
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402


def read(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    users, items = read("users.csv"), read("items.csv")
    inter, social = read("interactions.csv"), read("social.csv")
    texts, ctx = read("texts.csv"), read("context.csv")
    R = D.build_matrix(inter, len(users), len(items))
    per_user = (R > 0).sum(1)
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    degs = np.array([deg.get(u["user_id"], 0) for u in users])
    label_counts = Counter(t["label"] for t in texts)
    source_counts = Counter(t["label_source"] for t in texts)
    noise = sum(1 for r in inter if r["is_noise"] == "1")
    X, y, vocab, labels = D.build_text_matrix(texts)
    unigram = len({c for t in texts for c in t["text"]})
    cats = Counter(it["category"] for it in items)
    out = {
        "users": len(users), "items": len(items), "interactions": len(inter),
        "social_edges": len(social), "texts": len(texts), "context_rows": len(ctx),
        "dept_counts": dict(Counter(u["dept"] for u in users)),
        "device_counts": dict(Counter(u["device"] for u in users)),
        "item_category_counts": dict(cats),
        "interaction_noise": noise,
        "interaction_noise_ratio": round(noise / len(inter), 4),
        "user_degree_min": int(degs.min()), "user_degree_mean": round(float(degs.mean()), 3),
        "user_degree_max": int(degs.max()), "user_degree_zero": int((degs == 0).sum()),
        "interactions_per_user": {"min": int(per_user.min()),
                                   "median": float(np.median(per_user)),
                                   "mean": round(float(per_user.mean()), 2),
                                   "max": int(per_user.max())},
        "cold_users_full_data_lt3": int((per_user < 3).sum()),
        "users_full_60": int((per_user == 60).sum()),
        "text_label_counts": dict(label_counts),
        "label_source_counts": dict(source_counts),
        "groupB_ratio": round(source_counts.get("groupB", 0) / len(texts), 4),
        "text_length": {"min": min(len(t["text"]) for t in texts),
                        "max": max(len(t["text"]) for t in texts),
                        "mean": round(float(np.mean([len(t["text"]) for t in texts])), 2)},
        "unigram_vocab": unigram, "bigram_feature_dim": X.shape[1],
        "context_columns": list(ctx[0].keys()),
        "context_evening": int(sum(int(r["is_evening"]) for r in ctx)),
        "context_weekend": int(sum(int(r["is_weekend"]) for r in ctx)),
        "context_device_counts": dict(Counter(r["device"] for r in ctx)),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "data_profile.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ["# 数据说明书统计", "",
             "| 项目 | 数值 |", "|---|---|",
             f"| 用户数 | {out['users']} |", f"| 内容数 | {out['items']} |",
             f"| 交互数 | {out['interactions']}（误点噪声 {noise} 条, {out['interaction_noise_ratio']*100:.1f}%） |",
             f"| 社交边数 | {out['social_edges']}（用户度数 mean={out['user_degree_mean']}, min={out['user_degree_min']}, max={out['user_degree_max']}, 孤立用户 {out['user_degree_zero']}） |",
             f"| 文本语料 | {out['texts']} 条, 长度 {out['text_length']['min']}–{out['text_length']['max']} 字, 平均 {out['text_length']['mean']} |",
             f"| 标签分布 | {dict(label_counts)} |",
             f"| 第二标注组 groupB | {source_counts.get('groupB', 0)} 条 ({out['groupB_ratio']*100:.1f}%) |",
             f"| 用户交互数 | min={out['interactions_per_user']['min']}, median={out['interactions_per_user']['median']}, mean={out['interactions_per_user']['mean']}, max={out['interactions_per_user']['max']} |",
             f"| 全量数据交互<3 的冷启动用户 | {out['cold_users_full_data_lt3']} |",
             f"| 词表 | 单字 {unigram} 维, 单字+bigram {X.shape[1]} 维 |",
             f"| D4 情境字段 | {', '.join(out['context_columns'])}; 晚间 {out['context_evening']} 条, 周末 {out['context_weekend']} 条 |",
             f"| 院系分布 | {out['dept_counts']} |",
             f"| 设备分布 | {out['device_counts']} |",
             f"| 内容类别分布 | {dict(cats)} |"]
    with open(os.path.join(OUT, "data_profile.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
