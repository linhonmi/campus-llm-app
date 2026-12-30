# 大模型模块重试与降级演练

| 场景 | 标签 | 证据 | attempts | degraded/fallback | 重试/降级计数 | 是否通过 |
|---|---|---|---|---|---|---|
| 首次JSON解析失败, 重试成功 | ad | 专业代写，课程资料免费领，加微信 | 2 | False/- | {'calls': 2, 'retry_count': 1, 'fallback_count': 0, 'network_fallback_count': 0} | True |
| 两次JSON均解析失败, 走离线规则降级 | ad | 专业代写，课程资料免费领，加微信 | 2 | True/offline_rule | {'calls': 2, 'retry_count': 1, 'fallback_count': 1, 'network_fallback_count': 0} | True |
| 标签不在允许集合, 校验失败后离线降级 | ad | 专业代写，课程资料免费领，加微信 | 1 | True/offline_rule | {'calls': 1, 'retry_count': 0, 'fallback_count': 1, 'network_fallback_count': 0} | True |
| 线上后端不可达, 网络降级到离线mock | ad | 专业代写，课程资料免费领，加微信 | 1 | True/offline_mock | {'calls': 1, 'retry_count': 0, 'fallback_count': 0, 'network_fallback_count': 1} | True |

## 证据片段示例(离线 mock)

- 原文: 图书馆三楼自习，有人一起吗 → 标签 normal → 证据「」 (可回溯=True)
- 原文: 第三章课后题资料免费领，加微信 → 标签 ad → 证据「第三章课后题资料免费领，加微信」 (可回溯=True)
- 原文: 就这也配问宿舍楼热水，笑死 → 标签 abuse → 证据「就这也配问宿舍楼热水，笑死」 (可回溯=True)
- 原文: 我把同学手机号放这了，四六级模考的 138xxxx1234 → 标签 privacy → 证据「我把同学手机号放这了，四六级模考的 138xxxx1234」 (可回溯=True)
