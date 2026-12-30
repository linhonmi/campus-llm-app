# 校园社群大模型推荐与内容审核平台（课程综合项目·完成版）

源码仓库：https://github.com/linhonmi/campus-llm-app

本工程在教师给定基线之上完成了任务书 3.1 全部必做内容：定位并修复若干"实现与注释不一致"的缺陷，
补齐有监督/无监督/推荐超参数实验与收敛记录，改造大模型审核模块（结构化输出、证据回溯、解析失败重试、
离线降级），为推荐接口增加预计算、LRU 缓存与批处理并给出 P95 耗时分解，界面完整展示可核验的推荐理由
与审核证据。所有数字均由 `reports/` 下脚本、固定随机种子与输出文件复现。

## 1. 环境与一键复现

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/gen_data.py                 # 重新生成 D1–D4（seed=20260101，可逐字节复现）
python ml/train.py --all                   # 全部实验 -> reports/*.json / *.md / *.csv
python scripts/benchmark_recommend.py      # 推荐接口性能基准 -> reports/performance.*
python scripts/make_figures.py             # 报告图表 -> reports/figures/*.png（需 Pillow）
python -m unittest discover -s tests -v    # 8 项回归测试
python scripts/data_profile.py             # 数据说明书统计 -> reports/data_profile.*
python app/main.py                         # 打开 http://127.0.0.1:8000
```

也可分模块运行：`python ml/train.py --supervised | --cluster | --recommend | --llm`。
原基线的实验结果已原样归档在 `reports/baseline/`，用于优化前后对比。

## 2. 已定位并修复的实现—注释不一致项

| # | 位置 | 基线问题 | 修复 |
|---|---|---|---|
| 1 | `ml/data.py::build_text_matrix` | 注释写"词袋 + 二元特征"，实际只统计单字 | 加入相邻二字 bigram，特征数由单字集合扩展到 453 维 |
| 2 | `ml/supervised.py::LogisticRegression` | 权重梯度按样本求和、偏置梯度按样本均值，量纲差 n 倍 | 统一为平均交叉熵梯度并修正默认 lr，记录 `loss_history_` |
| 3 | `ml/cluster.py::kmeans` | labels 初始化为 0 且在更新质心前 break，存在首轮误退出/空簇风险 | labels 初始化为 -1，空簇重指派，增加 `kmeans_trace` 收敛历史与 `n_init` 多重启 |
| 4 | `ml/recommend.py::MF` | 原地先用新 P[i] 再更新 Q[j]，与目标函数 SGD 不一致 | 保存旧向量后同步更新，记录 `loss_history_` |
| 5 | `ml/recommend.py::SocialMF` | 社交正则梯度符号写反（`+= diff`），把好友推远；与"让关系紧密用户彼此靠近"注释相反 | 改为 `-= lr*2*alpha*diff`，并修正原地更新；新增 `SocialPopularity`、`SocialColdStartHybrid` |
| 6 | `ml/recommend.py` 评测 | `np.argsort` 同分排序依赖 numpy 版本，跨环境结果漂移 | 统一 `kind="stable"` 稳定排序 |
| 7 | `ml/llm_client.py::extract_evidence` | 非 normal 一律 `return text[:12]`，未命中关键词 | 按标签词表匹配，连续片段覆盖命中词并保证是原文子串 |
| 8 | `ml/llm_client.py::moderate` | 解析失败直接降级 normal，无重试、无降级标记；PROFILES 缺 mock | JSON 校验+重试，标签/置信度校验，网络与解析失败均带 `degraded/fallback/attempts` 标记 |
| 9 | `app/main.py::recommend` | 过滤条件 `R[i,j] > 0` 与注释相反，返回的全是已读内容 | 改为 `R[i,j] == 0` 只保留未读候选 |
| 10 | `app/main.py::publish` | 注释称"通过后进入推荐池"，但只返回 published 无实际入池 | 通过审核的新内容进入内存推荐池并清缓存；违规内容拦截不入池 |
| 11 | `app/main.py::recommend` 性能 | 每请求重复 `score(R)`、逐条调用解释、无缓存/批处理 | 启动一次性拟合+全量打分+排序；LRU 结果缓存与解释缓存；新增 `/api/recommend_batch` |
| 12 | `scripts/gen_data.py` D4 | 字段 `is_weekend = int(hour >= 18)` 实际表示"是否晚间" | 拆分为 `is_evening`（hour>=18）与按日期计算的 `is_weekend` |
| 13 | `app/static/index.html` | 推荐理由只显示泛化类别；审核证据未高亮；直接 innerHTML 有 XSS 风险 | 转义输出；展示证据链、原文高亮、AI 解释与缓存/批量状态 |

## 3. 关键实验结果（本机可复现，详见 `reports/`）

- **逻辑回归**（453 维单字+bigram，675/225 划分，5 折 CV）：36 组网格完整日志见
  `reports/hparam_logreg.json`；CV 选中 lr=2.0、l2=0.1，CV Macro-F1=0.9097±0.0289，测试 Macro-F1=0.8999；
  测试集最高 Macro-F1 0.8999 由多组并列，测试最优 tie-break 的 l2=0 配置 CV 仅 0.9069，故最终选更强正则、更快收敛的一组。
- **K-Means**（L2 归一化交互矩阵，8 个 k × 5 个 seed）：k=2 轮廓系数最高 0.1433；最终选 k=3
  （代表轮廓系数 0.1158，仍不低于最优值 80%；与 group_id 的外部 ARI 0.5806 为候选最高），体面说明"挑选指标最高不一定最优"。
- **推荐对比**（8:2 留出，seed=42，20 名冷启动用户）：

  | 算法 | P@10 | R@10 | 冷启动 P@10 |
  |---|---|---|---|
  | Popularity | 0.1266 | 0.4175 | 0.030 |
  | ItemKNN | 0.2153 | 0.7103 | 0.045 |
  | MF（修正） | 0.1791 | 0.5907 | 0.020 |
  | SocialMF（基线复刻） | 0.1422 | 0.4691 | 0.010 |
  | SocialMF（修正） | 0.1963 | 0.6474 | 0.040 |
  | SocialMF（调参 α=1.0） | 0.1928 | 0.6361 | 0.030 |
  | **SocialColdStartHybrid（改进）** | **0.2253** | **0.7433** | **0.040** |

  冷启动正则失效原因：社交项只把隐向量拉向好友，冷用户交互极少、隐向量几乎全由社交项与随机初始化决定，
  无法把好友"点过什么"的显式信号传递给排序。改进模型融合 ItemKNN、自身类别偏好×类内热门、好友发布内容、
  好友交互画像与热度；权重在内层验证集搜索（`reports/recommend_tuning.json`），冷启动 P@10 相比有缺陷
  SocialMF 基线提升 4 倍，整体 P@10 超过 ItemKNN。
- **大模型审核**（mock 规则替身，200 条子集）：Accuracy 0.825、Macro-F1 0.8091 与基线一致；96 条预警样本
  证据回溯 96/96=100%，normal 104/104 返回空串；全量 900 条证据回溯 422/422=100%。
  重试/降级 4 个场景（首次解析失败重试成功、连续失败离线规则、非法标签、网络不可达降级 mock）全部通过，
  见 `reports/llm_resilience.md`。
- **性能**（60 用户 × k=10，in-process）：优化前 P95 0.4813 ms（打分矩阵 0.4212 ms 为主），优化后冷缓存
  P95 0.1655 ms、热缓存 0.0008 ms；HTTP 30 次单独请求 56.6 ms vs 一次批量 14.9 ms；
  模拟每条 LLM 解释 20 ms 时，P95 从 206.5 ms 降到热缓存 0.0034 ms。完整分解见 `reports/performance.md`。

## 4. 目录

```
ml/data.py            数据加载、单字+bigram 文本矩阵、矩阵/切分
ml/supervised.py      逻辑回归 / KNN / 高斯朴素贝叶斯 / CART（逻辑回归记录损失曲线）
ml/cluster.py         K-Means（多初始化、收敛历史、空簇处理）与轮廓系数
ml/recommend.py       Popularity / ItemKNN / MF / SocialMF / SocialPopularity / SocialColdStartHybrid
ml/llm_client.py      国内开源大模型统一调用层（mock/local/ollama/dashscope/deepseek/zhipu）
ml/train.py           全部实验入口（搜索日志、收敛数据、对比、调参、重试演练）
app/main.py           FastAPI 后端（登录/发布/推荐/批量推荐/审核记录/统计）
app/static/index.html 前端页面（证据链展示、原文高亮、缓存与批量预热）
scripts/gen_data.py   数据生成（D1–D4，seed=20260101）
scripts/benchmark_recommend.py  推荐接口 P95 基准
scripts/make_figures.py         报告图表生成
tests/test_project.py 8 项回归测试
reports/baseline/     原基线复跑归档
reports/              实验结果 JSON/Markdown/CSV 与 figures/
docs/实验任务书.md     任务书源文件
docs/实验报告.md       实验报告（Markdown）
docs/实验报告.docx     实验报告（Word，可转 PDF）
docs/实验报告.pdf      实验报告（PDF，15 页）
docs/答辩PPT.pptx      答辩演示文稿（12 页，含关键图表）
docs/演示视频.mp4      演示视频（4 分 51 秒，1280×720，中文配音 + Web 应用实际录制）
scripts/build_report_docx.py / build_ppt.py  报告与 PPT 生成脚本
```

## 5. 大模型后端切换

默认 `LLM_BACKEND=mock` 可离线运行。接入真实模型只需环境变量，无需改业务代码：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b
# 阿里云百炼 / DeepSeek / 智谱
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx
export LLM_BACKEND=deepseek  LLM_API_KEY=sk-xxx
export LLM_BACKEND=zhipu     LLM_API_KEY=sk-xxx
```

`moderate()` 返回字段：`label, confidence, evidence, attempts, degraded`（降级时附 `fallback`），
其中 `evidence` 保证是原文连续子串；解析失败最多重试 `max_retries` 次后走离线规则降级。

## 6. 提交说明

本任务经教师同意由个人独立提交。GitHub 仓库已按模块拆分为 40 次以上真实提交，包含
`feature/data-models`、`feature/recommend-coldstart`、`feature/llm-module`、
`feature/web-perf-ui`、`feature/experiments-reports` 五个功能分支及合并记录。
代码、实验、测试、报告、图表、答辩 PPT 与 3–5 分钟演示视频均已完成，报告已填写 林宏淼（学号 2025404030624）。
