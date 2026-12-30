"""读取 reports/*.json 生成报告用柱状/折线图 (PNG, 仅依赖 Pillow)。

用法(建议用带 Pillow 的 Python): python scripts/make_figures.py
输出目录: reports/figures/
"""
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "reports")
FIG = os.path.join(REPORT, "figures")
os.makedirs(FIG, exist_ok=True)

COLORS = ["#4c8dff", "#f2555a", "#3ecf8e", "#f5a524", "#9b6dff", "#22b8cf", "#8d99ae"]
GRID = "#e3e7ee"
AXIS = "#5b6472"
TEXT = "#1f2937"
BG = "white"


def font(size, bold=False):
    names = ["msyhbd.ttc", "simhei.ttf"] if bold else ["msyh.ttc", "simsun.ttc", "simhei.ttf"]
    for name in names:
        p = os.path.join("C:/Windows/Fonts", name)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load(name):
    with open(os.path.join(REPORT, name), encoding="utf-8") as f:
        return json.load(f)


def canvas(title, w=1000, h=560):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((w / 2, 26), title, fill=TEXT, font=font(22, True), anchor="mm")
    return img, d


def line_chart(title, series, xlabel, ylabel, out, w=1000, h=560, xtick=None):
    img, d = canvas(title, w, h)
    l, r, t, b = 95, 45, 80, 75
    pw, ph = w - l - r, h - t - b
    xmax = max(len(v) for _, v, _ in series) - 1
    ymin = min(min(v) for _, v, _ in series)
    ymax = max(max(v) for _, v, _ in series)
    pad = (ymax - ymin) * 0.08 or 1e-6
    ymin, ymax = ymin - pad, ymax + pad

    def X(i):
        return l + pw * i / max(xmax, 1)

    def Y(v):
        return t + ph * (ymax - v) / (ymax - ymin)

    for g in range(5):
        v = ymin + (ymax - ymin) * g / 4
        y = Y(v)
        d.line([(l, y), (w - r, y)], fill=GRID, width=1)
        d.text((l - 8, y), f"{v:.3f}", fill=AXIS, font=font(13), anchor="rm")
    ticks = [0, xmax // 4, xmax // 2, xmax * 3 // 4, xmax]
    for xv in ticks:
        d.text((X(xv), h - b + 10), str(xv), fill=AXIS, font=font(13), anchor="mt")
    d.line([(l, t), (l, t + ph), (w - r, t + ph)], fill=AXIS, width=1)
    d.text((l + pw / 2, h - 30), xlabel, fill=AXIS, font=font(15), anchor="mm")
    d.text((l, t - 24), ylabel, fill=AXIS, font=font(14), anchor="lm")
    for idx, (name, vals, _) in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        pts = [(X(i), Y(v)) for i, v in enumerate(vals)]
        d.line(pts, fill=color, width=3)
        if len(pts) <= 40:
            for p in pts:
                d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=color)
    # legend
    lx, ly = l + 18, t + 12
    for idx, (name, _, _) in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        d.line([(lx, ly + idx * 24), (lx + 28, ly + idx * 24)], fill=color, width=4)
        d.text((lx + 38, ly + idx * 24), name, fill=TEXT, font=font(14), anchor="lm")
    if xtick:
        for xv, lab in xtick:
            d.text((X(xv), h - b + 28), lab, fill=AXIS, font=font(12), anchor="mt")
    img.save(out)


def grouped_bar(title, cats, groups, out, w=1100, h=580, fmt="{:.3f}", ymax=None):
    """groups = [(name, [values...]), ...]"""
    img, d = canvas(title, w, h)
    l, r, t, b = 95, 45, 80, 90
    pw, ph = w - l - r, h - t - b
    if ymax is None:
        ymax = max(max(v) for _, v in groups) * 1.18 or 1.0
    for g in range(6):
        v = ymax * g / 5
        y = t + ph * (1 - v / ymax)
        d.line([(l, y), (w - r, y)], fill=GRID, width=1)
        d.text((l - 8, y), fmt.format(v), fill=AXIS, font=font(13), anchor="rm")
    d.line([(l, t), (l, t + ph), (w - r, t + ph)], fill=AXIS, width=1)
    n = len(cats)
    gw = pw / n
    ng = len(groups)
    bw = gw * 0.72 / ng
    for ci, cat in enumerate(cats):
        cx = l + gw * ci + gw / 2
        for gi, (name, vals) in enumerate(groups):
            v = vals[ci]
            x0 = cx - gw * 0.36 + gi * bw
            y0 = t + ph * (1 - v / ymax)
            d.rectangle([x0, y0, x0 + bw - 4, t + ph], fill=COLORS[gi % len(COLORS)])
            d.text((x0 + (bw - 4) / 2, y0 - 4), fmt.format(v), fill=TEXT, font=font(11), anchor="mb")
        d.text((cx, h - b + 12), cat, fill=TEXT, font=font(13), anchor="mt")
    lx = l + 12
    for gi, (name, _) in enumerate(groups):
        d.rectangle([lx, t + 8, lx + 18, t + 24], fill=COLORS[gi % len(COLORS)])
        d.text((lx + 24, t + 16), name, fill=TEXT, font=font(14), anchor="lm")
        lx += 24 + int(d.textlength(name, font=font(14))) + 28
    img.save(out)


def dual_bar_line(title, cats, bars, line_vals, out, bar_label, line_label, w=1000, h=560):
    img, d = canvas(title, w, h)
    l, r, t, b = 95, 95, 80, 75
    pw, ph = w - l - r, h - t - b
    bmax = max(bars) * 1.25 or 1.0
    lmax = max(line_vals) * 1.2 or 1.0
    for g in range(5):
        y = t + ph * (1 - g / 4)
        d.line([(l, y), (w - r, y)], fill=GRID, width=1)
        d.text((l - 8, y), f"{bmax * g / 4:.2f}", fill=AXIS, font=font(13), anchor="rm")
        d.text((w - r + 8, y), f"{lmax * g / 4:.2f}", fill=COLORS[3], font=font(13), anchor="lm")
    n = len(cats)
    gw = pw / n
    for ci, cat in enumerate(cats):
        cx = l + gw * ci + gw / 2
        v = bars[ci]
        bw = gw * 0.46
        y0 = t + ph * (1 - v / bmax)
        d.rectangle([cx - bw / 2, y0, cx + bw / 2, t + ph], fill=COLORS[0])
        d.text((cx, y0 - 4), f"{v:.3f}", fill=TEXT, font=font(12), anchor="mb")
        d.text((cx, h - b + 12), cat, fill=TEXT, font=font(14), anchor="mt")
    pts = [(l + gw * ci + gw / 2, t + ph * (1 - v / lmax)) for ci, v in enumerate(line_vals)]
    d.line(pts, fill=COLORS[3], width=3)
    for p in pts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=COLORS[3])
    d.line([(l, t), (l, t + ph), (w - r, t + ph)], fill=AXIS, width=1)
    d.rectangle([l + 12, t + 8, l + 28, t + 24], fill=COLORS[0])
    d.text((l + 34, t + 16), bar_label, fill=TEXT, font=font(14), anchor="lm")
    d.line([(l + 190, t + 16), (l + 216, t + 16)], fill=COLORS[3], width=4)
    d.text((l + 222, t + 16), line_label, fill=TEXT, font=font(14), anchor="lm")
    img.save(out)


def main():
    # 1) 逻辑回归收敛曲线 (lr=2 下不同 l2)
    h = load("hparam_logreg.json")
    def find(lr, l2):
        for r in h["results"]:
            if r["lr"] == lr and r["l2"] == l2:
                return r
        raise KeyError((lr, l2))
    series = []
    for l2, label in [(0.1, "l2=0.1 (最终选择)"), (0.05, "l2=0.05"), (0.01, "l2=0.01"), (0.0, "l2=0 (无正则)")]:
        r = find(2.0, l2)
        series.append((label, r["loss_history"], r["converged_epoch"]))
    line_chart("逻辑回归收敛曲线 (lr=2.0, 全批量梯度下降)", series, "epoch",
               "损失(平均交叉熵 + L2)", os.path.join(FIG, "logreg_convergence.png"))

    # 2) K-Means 收敛曲线 (各 k 的代表运行)
    kp = load("hparam_kmeans.json")
    series = []
    for k in (2, 3, 4, 5, 6):
        runs = [r for r in kp["runs"] if r["k"] == k]
        rep = min(runs, key=lambda r: (r["inertia"], -r["silhouette"]))
        series.append((f"k={k} (seed={rep['seed']}, inertia={rep['inertia']:.1f})",
                       rep["history"], rep["iterations"]))
    line_chart("K-Means 收敛曲线 (各 k 取 inertia 最小的一次运行)", series, "迭代轮次",
               "inertia(簇内平方误差和)", os.path.join(FIG, "kmeans_convergence.png"))

    # 3) K-Means 轮廓系数 vs 外部 ARI
    per_k = kp["per_k"]
    cats = [str(r["k"]) for r in per_k]
    dual_bar_line("K-Means 不同 k 的轮廓系数与 group_id ARI", cats,
                  [r["representative_silhouette"] for r in per_k],
                  [r["representative_ari_group"] for r in per_k],
                  os.path.join(FIG, "kmeans_selection.png"),
                  "轮廓系数(柱, 越大越紧)", "ARI(线, 与 group_id 一致性)")

    # 4) 推荐算法对比
    rec = load("recommend.json")
    order = ["popularity", "itemknn", "mf", "socialmf_baseline", "socialmf", "socialmf_tuned", "hybrid"]
    labels = ["Popularity", "ItemKNN", "MF", "SocialMF(基线)", "SocialMF(修正)", "SocialMF(调参)", "Hybrid(改进)"]
    p10 = [rec[k]["p@10"] for k in order]
    cold = [rec[k]["cold_p@10"] for k in order]
    grouped_bar("推荐算法对比 (8:2 留出, k=10)", labels,
                [("P@10", p10), ("冷启动 P@10", cold)],
                os.path.join(FIG, "recommend_compare.png"), h=600)

    # 5) P95 性能对比(对数刻度)
    perf = load("performance.json")
    cats = ["优化前", "优化后-冷缓存", "优化后-热缓存", "模拟LLM: 优化前", "模拟LLM: 冷缓存", "模拟LLM: 热缓存"]
    vals = [perf["before"]["total"]["p95"], perf["after_cold"]["total"]["p95"],
            perf["after_warm"]["total"]["p95"],
            perf["simulated_llm_20ms"]["before_p95"], perf["simulated_llm_20ms"]["after_cold_p95"],
            perf["simulated_llm_20ms"]["after_warm_p95"]]
    img, d = canvas("推荐接口 P95 耗时对比 (ms, 对数刻度)", 1100, 560)
    l, r, t, b = 95, 45, 80, 90
    pw, ph = 1100 - l - r, 560 - t - b
    low, high = -4.0, 3.0
    def Y(logv):
        return t + ph * (high - logv) / (high - low)
    for g in range(int(low), int(high) + 1):
        y = Y(g)
        d.line([(l, y), (1100 - r, y)], fill=GRID, width=1)
        d.text((l - 8, y), f"{10 ** g:g}", fill=AXIS, font=font(13), anchor="rm")
    gw = pw / len(cats)
    for i, (cat, v) in enumerate(zip(cats, vals)):
        logv = math.log10(max(v, 1e-6))
        cx = l + gw * i + gw / 2
        bw = gw * 0.5
        color = COLORS[0] if i < 3 else COLORS[3]
        d.rectangle([cx - bw / 2, Y(logv), cx + bw / 2, Y(low)], fill=color)
        d.text((cx, Y(logv) - 4), f"{v:.4g}", fill=TEXT, font=font(12), anchor="mb")
        d.text((cx, 560 - b + 12), cat, fill=TEXT, font=font(13), anchor="mt")
    d.line([(l, t), (l, t + ph), (1100 - r, t + ph)], fill=AXIS, width=1)
    d.text((l, t - 12), "实线/蓝色: 离线 mock 实测   橙色: 模拟 explain 20ms/条", fill=AXIS, font=font(13), anchor="lm")
    img.save(os.path.join(FIG, "performance_p95.png"))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
