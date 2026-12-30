"""生成答辩 PPT docs/答辩PPT.pptx (python-pptx)。"""
import json
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "reports", "figures")
OUT = os.path.join(ROOT, "docs", "答辩PPT.pptx")

NAVY = RGBColor(0x16, 0x32, 0x4F)
BLUE = RGBColor(0x2F, 0x80, 0xED)
ACCENT = RGBColor(0xF5, 0xA5, 0x24)
GREEN = RGBColor(0x22, 0x9A, 0x6B)
RED = RGBColor(0xD9, 0x4A, 0x4A)
GRAY = RGBColor(0x5B, 0x64, 0x72)
LIGHT = RGBColor(0xF3, 0xF6, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1F, 0x29, 0x37)
FONT = "微软雅黑"


def set_run(run, size=14, bold=False, color=DARK, name=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name


def textbox(slide, x, y, w, h, lines, size=14, color=DARK, align=PP_ALIGN.LEFT,
            bold=False, spacing=1.15, anchor=MSO_ANCHOR.TOP):
    """lines: list of str 或 (str, size, bold, color)"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(lines):
        if isinstance(item, tuple):
            s, sz, bd, col = item
        else:
            s, sz, bd, col = item, size, bold, color
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        p.line_spacing = spacing
        r = p.add_run()
        r.text = s
        set_run(r, sz, bd, col)
    return tb


def bullets(slide, x, y, w, h, items, size=15, color=DARK, spacing=1.2, gap=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            if len(item) == 4:
                s, sz, col, bd = item
            else:
                s, sz, col = item
                bd = False
        else:
            s, sz, col, bd = item, size, color, False
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = spacing
        r = p.add_run()
        r.text = s
        set_run(r, sz, bd, col)
    return tb


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def header(slide, title, subtitle="人工智能课程综合项目 · 答辩"):
    rect(slide, 0, 0, 13.333, 0.95, NAVY)
    textbox(slide, 0.45, 0.14, 10.5, 0.7, [title], size=25, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    textbox(slide, 10.2, 0.28, 2.7, 0.4, [subtitle], size=10.5, color=RGBColor(0xC9, 0xD6, 0xE6), align=PP_ALIGN.RIGHT)


def footer(slide, idx):
    rect(slide, 0, 7.18, 13.333, 0.32, LIGHT)
    textbox(slide, 0.45, 7.21, 9, 0.25, ["校园社群大模型推荐与内容审核平台"], size=9, color=GRAY)
    textbox(slide, 11.9, 7.21, 1.0, 0.25, [str(idx)], size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def kpi(slide, x, y, w, h, number, label, color=BLUE):
    rect(slide, x, y, w, h, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(slide, x, y + 0.12, 0.08, h - 0.24, color)
    textbox(slide, x + 0.22, y + 0.12, w - 0.3, 0.5, [number], size=25, color=color, bold=True)
    textbox(slide, x + 0.22, y + 0.62, w - 0.3, h - 0.68, [label], size=11.5, color=GRAY)


def add_image(slide, filename, x, y, w, h, caption=None):
    path = os.path.join(FIG, filename)
    with Image.open(path) as im:
        ratio = im.width / im.height
    if w / h > ratio:
        ph = h
        pw = h * ratio
    else:
        pw = w
        ph = w / ratio
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    slide.shapes.add_picture(path, Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    if caption:
        textbox(slide, x, y + h + 0.02, w, 0.28, [caption], size=9.5, color=GRAY, align=PP_ALIGN.CENTER)


def table(slide, x, y, w, rows, col_widths=None, font_size=11, header_color=NAVY, row_h=0.34):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(w * cw / total)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            if i == 0:
                set_run(r, font_size, True, WHITE)
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_color
            else:
                set_run(r, font_size, i % 2 == 0 and False, DARK)
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
    return tbl


def slide_blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    idx = 0

    # 1 封面
    idx += 1
    s = slide_blank(prs)
    rect(s, 0, 0, 13.333, 7.5, NAVY)
    rect(s, 0.9, 2.35, 0.12, 1.55, ACCENT)
    textbox(s, 1.25, 2.0, 11.3, 0.9, ["面向校园社群的大模型推荐与内容审核平台"], size=34, color=WHITE, bold=True)
    textbox(s, 1.25, 2.95, 11.3, 0.6, ["设计与优化 · 人工智能课程综合项目答辩"], size=21, color=RGBColor(0xC9, 0xD6, 0xE6))
    textbox(s, 1.25, 4.3, 11.0, 0.45, ["独立完成：________（学号________）    2026 年 12 月"], size=15, color=WHITE)
    textbox(s, 1.25, 4.82, 11.0, 0.45, ["GitHub：github.com/linhonmi/campus-llm-app"], size=14, color=RGBColor(0xC9, 0xD6, 0xE6))
    bullets(s, 1.25, 5.75, 10.8, 0.9, [
        ("修复 13 处实现—注释不一致  |  36 组逻辑回归网格 + 40 次 K-Means 运行  |  7 种推荐模型  |  审核证据 100% 可回溯", 13, RGBColor(0xC9, 0xD6, 0xE6)),
    ])

    # 2 概览
    idx += 1
    s = slide_blank(prs)
    header(s, "项目概览与系统架构")
    bullets(s, 0.5, 1.25, 7.2, 3.2, [
        ("基线：可离线跑通的校园推荐+审核工程，但留有与注释不一致的实现", 15, DARK),
        ("完成：缺陷修复 → 超参数/推荐实验 → 大模型模块改造 → 性能优化 → 可解释界面", 15, DARK),
        ("实验：逻辑回归 36 组网格 + 5 折 CV；K-Means 8 个 k × 5 个 seed；7 种推荐模型统一 8:2 留出", 14, GRAY),
        ("复核：8 项自动化测试全部通过；所有数字由 scripts/ml 脚本固定种子复现", 14, GRAY),
    ], gap=10)
    kpi(s, 0.55, 4.55, 3.35, 1.15, "13 处", "实现—注释不一致修复", BLUE)
    kpi(s, 4.05, 4.55, 3.35, 1.15, "96/96", "审核预警证据可回溯 (100%)", GREEN)
    kpi(s, 0.55, 5.85, 3.35, 1.15, "0.2253", "改进 Hybrid P@10 (最高)", ACCENT)
    kpi(s, 4.05, 5.85, 3.35, 1.15, "0.0008 ms", "推荐接口热缓存 P95 (mock)", RED)
    rect(s, 7.75, 1.2, 5.1, 5.8, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    textbox(s, 7.98, 1.35, 4.7, 0.4, ["模块与数据流"], size=16, color=NAVY, bold=True)
    textbox(s, 7.98, 1.9, 4.7, 4.9, [
        "gen_data.py → data/*.csv → data.py",
        "  ├─ supervised.py（LR / KNN / NB / CART）",
        "  ├─ cluster.py（K-Means / silhouette）",
        "  ├─ recommend.py（ItemKNN / MF / SocialMF / Hybrid）",
        "  └─ llm_client.py（审核 / 证据 / 重试 / 降级）",
        "        │",
        "train.py → reports/*.json|md|csv → 图表",
        "app/main.py（FastAPI：登录 / 发布 / 推荐 / 批量 / 审核 / 统计）",
        "app/static/index.html（证据链 + 原文高亮 + 缓存状态）",
    ], size=12, color=DARK, spacing=1.35)

    # 3 缺陷 1
    idx += 1
    s = slide_blank(prs)
    header(s, "缺陷定位与修复（1/2）：算法与特征")
    rows = [["位置", "基线问题", "修正"],
            ["data.build_text_matrix", "注释“词袋+二元特征”，实际只有单字", "加入相邻 bigram，153→453 维"],
            ["LogisticRegression", "权重梯度求和、偏置梯度求均值，量纲差 n 倍", "统一平均交叉熵梯度，记录 loss_history_"],
            ["cluster.kmeans", "labels 初值 0 且先 break；空簇风险", "labels=-1；空簇重指派；收敛历史 + n_init"],
            ["MF / SocialMF", "原地更新；SocialMF 社交项 += diff 把好友推远", "旧向量同步更新；改为 -= 2α·lr·diff"],
            ["评测排序", "np.argsort 同分依赖 numpy 版本", "统一 stable 排序，可跨环境复现"]]
    table(s, 0.5, 1.25, 12.33, rows, col_widths=[2.5, 5.0, 4.8], font_size=11.5, row_h=0.78)
    bullets(s, 0.5, 6.0, 12.3, 0.9, [
        ("SocialMF 符号修复后：P@10 0.1422 → 0.1963，冷启动 P@10 0.01 → 0.04", 15, GREEN, True),
        ("K-Means 修复空簇与首轮误退出后，记录每轮 inertia，支撑 40 次运行收敛分析", 13, GRAY),
    ])

    # 4 缺陷 2
    idx += 1
    s = slide_blank(prs)
    header(s, "缺陷定位与修复（2/2）：大模型与系统")
    rows = [["位置", "基线问题", "修正"],
            ["extract_evidence", "非 normal 一律 text[:12]，常截到无关话题", "按标签词表匹配；连续片段覆盖命中词；必为原文子串"],
            ["moderate", "解析失败直接降级 normal，无重试/标记", "字段校验 + 重试；离线规则/网络降级带 degraded/fallback"],
            ["recommend 过滤", "R[i,j] > 0 与注释相反，返回已读内容", "改为 R[i,j] == 0，只返回未读候选"],
            ["publish 入池", "注释称通过后入池，实际无入池逻辑", "normal 内容进内存推荐池并清缓存；违规拦截"],
            ["gen_data D4", "is_weekend = int(hour>=18) 实为是否晚间", "拆为 is_evening 与真实 is_weekend"],
            ["前端界面", "理由泛化、证据未高亮、innerHTML 有 XSS 风险", "HTML 转义；展示证据链、AI 解释、原文高亮"]]
    table(s, 0.5, 1.25, 12.33, rows, col_widths=[2.1, 4.8, 5.4], font_size=10.8, row_h=0.74)

    # 5 逻辑回归
    idx += 1
    s = slide_blank(prs)
    header(s, "超参数实验：逻辑回归网格搜索与收敛")
    rows = [["lr", "l2", "CV Macro-F1", "测试 Macro-F1", "收敛轮次"],
            ["2.0", "0.1（选）", "0.9097±0.0289", "0.8999", "16"],
            ["2.0", "0.05", "0.9097±0.0289", "0.8999", "19"],
            ["0.5", "0.01", "0.9097±0.0289", "0.8999", "115"],
            ["0.5", "0.0（测试并列）", "0.9069±0.0276", "0.8999", "356"]]
    table(s, 0.45, 1.22, 6.4, rows, col_widths=[0.8, 1.6, 1.9, 1.5, 1.0], font_size=11, row_h=0.46)
    add_image(s, "logreg_convergence.png", 6.95, 1.15, 5.95, 3.55)
    bullets(s, 0.5, 3.9, 6.3, 3.0, [
        ("36 组 = 6 lr × 6 l2，675/225 划分，5 折 CV seed=42，400 epochs", 13, DARK),
        ("最终选 lr=2.0、l2=0.1：CV 均值最高、正则更强、16 轮进入终值 1% 邻域", 13, DARK),
        ("测试最高 0.8999 由多组并列；若只看测试 tie-break 选 l2=0，CV 仅 0.9069 且 356 轮未稳", 13, GRAY),
        ("结论：选参数要看 CV 均值/方差、正则化、收敛性与成本，不只看单次最高指标", 13, GREEN, True),
    ], gap=7)

    # 6 KMeans
    idx += 1
    s = slide_blank(prs)
    header(s, "超参数实验：K-Means k 与随机种子搜索")
    add_image(s, "kmeans_selection.png", 0.35, 1.2, 6.1, 3.45)
    add_image(s, "kmeans_convergence.png", 6.65, 1.2, 6.25, 3.45)
    rows = [["k", "代表轮廓系数", "最小 inertia", "代表 ARI(group_id)", "代表 seed", "簇规模"],
            ["2", "0.1433", "205.12", "0.4481", "1", "[168,152]"],
            ["3", "0.1158", "194.64", "0.5806", "42", "[86,82,152]"],
            ["4", "0.0005", "187.92", "0.5711", "1", "[66,144,85,25]"],
            ["6", "0.0819", "182.15", "0.4176", "0", "[61,27,30,79,76,47]"]]
    table(s, 0.45, 4.85, 8.2, rows, col_widths=[0.6, 1.5, 1.4, 1.9, 1.0, 2.3], font_size=10.5, row_h=0.38)
    bullets(s, 8.95, 4.85, 3.9, 2.1, [
        ("8 个 k × 5 个 seed = 40 次运行；每 k 取 inertia 最小代表运行", 12, DARK),
        ("轮廓最高 k=2；最终 k=3：轮廓不低于最优值 80%，ARI 0.5806 最高", 12, GREEN, True),
        ("inertia 随 k 单调下降，k=4 更低但轮廓仅 0.0005；种子敏感必须多重启", 12, GRAY),
    ], gap=5)

    # 7 四模型
    idx += 1
    s = slide_blank(prs)
    header(s, "四类有监督模型对比")
    rows = [["模型", "参数", "CV Macro-F1", "测试 Accuracy", "测试 Macro-F1"],
            ["高斯朴素贝叶斯", "默认", "0.8728±0.0268", "0.9111", "0.8999"],
            ["逻辑回归", "lr=2.0, l2=0.1, 400 epochs", "0.9097±0.0289", "0.9111", "0.8999"],
            ["KNN", "k=9", "0.8870±0.0193", "0.9067", "0.8951"],
            ["CART 决策树", "max_depth=6", "0.8851±0.0260", "0.9067", "0.8930"],
            ["CART 决策树", "max_depth=3", "0.6398±0.1038", "0.7156", "0.6890"]]
    table(s, 0.55, 1.35, 12.2, rows, col_widths=[2.0, 3.8, 2.2, 1.8, 2.0], font_size=12, row_h=0.58)
    bullets(s, 0.55, 5.0, 12.1, 1.8, [
        ("逻辑回归与 NB 测试 Macro-F1 并列 0.8999，但逻辑回归 CV 均值最高、系数可解释、训练 0.57 s → 选为部署对照模型", 14, DARK),
        ("KNN k=3 在全特征下仅 0.8826，并非任务书所说的最优；深度 3 决策树欠拟合，深度 6 后收益饱和", 14, GRAY),
        ("特征从单字 153 维扩展到单字+bigram 453 维，是分类性能与可解释性的基础", 14, GREEN, True),
    ], gap=8)

    # 8 推荐对比
    idx += 1
    s = slide_blank(prs)
    header(s, "推荐算法复现与 SocialMF 修正")
    add_image(s, "recommend_compare.png", 0.35, 1.2, 7.4, 4.4)
    rows = [["模型", "P@10", "冷启动 P@10"],
            ["ItemKNN", "0.2153", "0.045"],
            ["SocialMF 基线", "0.1422", "0.010"],
            ["SocialMF 修正", "0.1963", "0.040"],
            ["Hybrid 改进", "0.2253", "0.040"]]
    table(s, 7.95, 1.35, 4.95, rows, col_widths=[2.1, 1.3, 1.55], font_size=12, row_h=0.48)
    bullets(s, 7.95, 4.15, 5.0, 2.7, [
        ("8:2 留出 seed=42；训练集交互<3 的 20 名冷用户；200 槽位，命中一次 = 0.005", 12, GRAY),
        ("SocialMF 社交梯度符号写反，修复后 P@10 +38%，冷启动从 0.01 升到 0.04", 13, DARK),
        ("按内层验证集调 α=1.0 测试反而降至 0.1928：验证集调参不保证测试提升", 12, GRAY),
    ], gap=6)

    # 9 冷启动改进
    idx += 1
    s = slide_blank(prs)
    header(s, "冷启动改进：从隐空间平滑到显式社会信号")
    bullets(s, 0.55, 1.25, 12.2, 1.5, [
        ("正则为何失效：社交项只把冷用户隐向量拉向好友平均；冷用户仅 1–2 条交互，隐向量几乎全由社交项与随机初始化决定，无法传递“好友点过什么”的显式证据；基线符号写反更把好友推远", 15, DARK),
    ])
    rect(s, 0.55, 2.55, 12.2, 1.45, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    textbox(s, 0.8, 2.68, 11.7, 1.2, [
        ("S = 0.5·KNN  +  1.0·(自身类别偏好 × 类内热门)  +  0.2·好友交互画像  +  1.0·好友发布内容亲和", 15, True, NAVY),
        ("权重由内层验证集 1296 组网格搜索选出，测试集全程不参与；冷启动混合模型：保留协同过滤，同时直接利用好友行为与内容元数据", 12.5, False, GRAY),
    ], spacing=1.4)
    kpi(s, 0.55, 4.4, 3.8, 1.15, "0.2253", "Hybrid P@10（7 模型最高）", ACCENT)
    kpi(s, 4.6, 4.4, 3.8, 1.15, "0.7433", "Hybrid R@10（7 模型最高）", BLUE)
    kpi(s, 8.65, 4.4, 4.1, 1.15, "4 倍", "冷启动 P@10 相对基线 0.01→0.04", GREEN)
    bullets(s, 0.55, 5.85, 12.2, 1.2, [
        ("冷启动与 ItemKNN 0.045 仅差一次命中（样本小、方差大）；Hybrid 类别熵 1.0844 低于 ItemKNN 1.1845：准确性与多样性存在权衡，可加 MMR/类别配额", 13.5, GRAY),
    ])

    # 10 大模型审核
    idx += 1
    s = slide_blank(prs)
    header(s, "大模型审核模块：结构化输出、证据回溯、重试降级")
    bullets(s, 0.55, 1.25, 6.4, 5.4, [
        ("严格 JSON：label / confidence / evidence + attempts / degraded（降级附 fallback）", 14, DARK, True),
        ("证据抽取：按标签词表匹配；跨度≤40 字时用连续片段覆盖全部命中词；必须为原文子串；normal 返回空串", 14, DARK),
        ("解析失败重试 max_retries 次（第二次起 temperature=0）；仍失败走离线规则", 14, DARK),
        ("线上网络/超时失败自动降级离线 mock，并累计 network_fallback_count", 14, DARK),
        ("4 个演练场景全部通过：首次解析失败重试成功 / 连续失败离线规则 / 非法标签 / 网络不可达", 14, GREEN, True),
    ], gap=9)
    rows = [["指标（200 条子集）", "基线", "修复后"],
            ["Accuracy", "0.825", "0.825"],
            ["Macro-F1", "0.8091", "0.8091"],
            ["证据回溯", "96/200", "96/96 预警 (100%)"],
            ["normal 证据", "未区分", "104/104 空串"]]
    table(s, 7.25, 1.35, 5.65, rows, col_widths=[2.0, 1.5, 2.15], font_size=12, row_h=0.5)
    kpi(s, 7.25, 4.2, 2.7, 1.2, "422/422", "全量 900 条证据可回溯", GREEN)
    kpi(s, 10.15, 4.2, 2.75, 1.2, "4/4", "重试/降级演练通过", BLUE)
    bullets(s, 7.25, 5.65, 5.7, 1.2, [
        ("离线 mock 分类指标与基线一致，不靠改规则刷高分；真实 Qwen/DeepSeek/GLM 只需环境变量切换，重试/证据/降级逻辑通用", 12.5, GRAY),
    ])

    # 11 性能
    idx += 1
    s = slide_blank(prs)
    header(s, "工程性能优化：缓存 + 批处理 + P95 分解")
    add_image(s, "performance_p95.png", 0.35, 1.15, 7.6, 3.85)
    rows = [["场景（60 用户 × k=10）", "P95 (ms)"],
            ["优化前：每请求 score+排序+解释", "0.4813"],
            ["优化后-冷缓存（首次）", "0.1655"],
            ["优化后-热缓存（命中）", "0.0008"]]
    table(s, 8.15, 1.4, 4.75, rows, col_widths=[3.25, 1.5], font_size=11.5, row_h=0.5)
    bullets(s, 0.55, 5.2, 12.2, 1.75, [
        ("优化前 P95 分解：score(R) 0.4212 ms 为主；优化后启动一次性预计算 0.0061 s（fit+score+rank），热缓存 P95 降低约 99.8%", 13.5, DARK),
        ("HTTP 30 次单独请求 56.6 ms vs 一次批量 14.9 ms（人均 3.8 倍加速）；模拟 LLM 20 ms/条时 P95 从 206.5 ms 降到热缓存 0.0034 ms", 13.5, GRAY),
        ("实现：启动预计算全量 S + 预排序；推荐结果与解释双层 LRU 缓存；/api/recommend_batch 最多 100 人；发布通过审核后清缓存", 13.5, GREEN, True),
    ], gap=6)

    # 12 界面/测试/总结
    idx += 1
    s = slide_blank(prs)
    header(s, "可解释界面、测试与总结")
    bullets(s, 0.55, 1.25, 6.2, 5.5, [
        ("推荐理由 + 证据链：历史同类内容 / 好友发布者 / 好友互动 / 相似物品 / 冷启动热门", 14, DARK, True),
        ("审核结果：标签、置信度、原文证据高亮、重试/降级、已发布/已拦截", 14, DARK),
        ("发布闭环：违规拦截不入池；normal 入池并清缓存；API 400/404 校验", 14, DARK),
        ("安全：全部输出 HTML 转义，证据高亮不引入 XSS", 14, DARK),
        ("测试：8/8 通过；复现命令 python ml/train.py --all / benchmark_recommend.py / make_figures.py / unittest", 13.5, GRAY),
    ], gap=9)
    rect(s, 7.05, 1.25, 5.7, 5.4, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    textbox(s, 7.3, 1.45, 5.2, 0.4, ["总结与不足"], size=18, color=NAVY, bold=True)
    bullets(s, 7.3, 1.95, 5.2, 4.5, [
        ("已完成：13 处缺陷修复、全部必做实验、SocialMF 修正与冷启动改进、审核重试/降级/证据回溯、缓存与批处理、自动化测试与图文报告", 13, DARK),
        ("不足：真实 LLM 待接 API 复测；冷启动样本小、0.04 与 ItemKNN 0.045 仅差一次命中；多样性仍需 MMR 重排", 13, GRAY),
        ("已推送：GitHub 仓库 40+ 次真实提交 + 5 个功能分支（单人提交经教师同意）", 13, GREEN),
        ("待补：姓名学号与 3–5 分钟演示视频；下一步固定 numpy、多随机划分评测、真实模型与 A/B", 12.5, RED),
    ], gap=8)

    prs.save(OUT)
    print("saved", OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    main()
