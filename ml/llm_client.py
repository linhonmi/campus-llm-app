"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

改造要点:
  1) moderate 输出严格 JSON(label/confidence/evidence), 并做字段校验与置信度截断;
  2) JSON 解析失败自动重试(max_retries 次), 仍失败则走离线规则降级并打标 degraded;
  3) 线上后端网络失败自动降级到离线规则, 同样打标 degraded;
  4) extract_evidence 按标签关键词从原文截取连续片段, 保证片段是原文子串。
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("offline://mock", "rule-based-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

ALLOWED_LABELS = ("normal", "ad", "abuse", "privacy")

# 各标签的触发词/正则(用于证据回溯与离线降级)
TRIGGER_PATTERNS = {
    "ad": re.compile(
        r"加微信|微信|专业代写|代写|刷单|返利|代理|资料免费领|免费领|包过|低价出售|答案|私聊|日结|学生优先"),
    "abuse": re.compile(
        r"脑子有问题|脑子|笑死|滚出去|滚|丢人|也配|配问|没上过学|都不懂"),
    "privacy": re.compile(
        r"身份证号|身份证|手机号|家庭住址|住址|钥匙|宿舍\s*\d+\s*栋|138xxxx1234"),
}
# 兼容旧代码: 通用证据正则
EVIDENCE_PAT = re.compile("|".join(p.pattern for p in TRIGGER_PATTERNS.values()))

# 离线 mock 标签规则(保持基线语义, 便于与任务书基线对比)
_MOCK_AD = re.compile(r"微信|代写|刷单|返利|代理")
_MOCK_ABUSE = re.compile(r"脑子|笑死|滚|丢人|配")
_MOCK_PRIVACY = re.compile(r"身份证|手机号|住址|钥匙")

_TRIM_CHARS = "，。！？；：、,.!?;: \t\r\n\"'“”‘’（）()【】[]《》<>"


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label, pad=6):
    """从原文中抽取出触发该标签的证据片段。

    审核结果必须可回溯: 返回的片段要真的出现在原文里, 且尽量覆盖命中词。
    修复说明: 基线直接 return text[:12], 与"命中关键词所在片段"的说明不符,
    对广告/辱骂/隐私样本往往只截到无关的话题前缀。现在按标签匹配触发词,
    取命中最长的关键词, 向左右各扩展 pad 个字符并修剪边界标点; 返回值一定
    是 text 的连续子串。normal 返回空串; 非 normal 但未命中词表时退回前缀。
    """
    if label == "normal" or not text:
        return ""
    pat = TRIGGER_PATTERNS.get(label)
    if pat is not None:
        matches = list(pat.finditer(text))
        if matches:
            first = min(m.start() for m in matches)
            last = max(m.end() for m in matches)
            if last - first <= 40:
                # 多个命中词相距不远时, 用一个连续片段同时覆盖它们
                start, end = max(0, first - pad), min(len(text), last + pad)
            else:
                m = max(matches, key=lambda x: (x.end() - x.start(), -x.start()))
                start = max(0, m.start() - pad)
                end = min(len(text), m.end() + pad)
            while start < end and text[start] in _TRIM_CHARS:
                start += 1
            while end > start and text[end - 1] in _TRIM_CHARS:
                end -= 1
            return text[start:end]
    return text[:min(16, len(text))]


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_retries=1, timeout=30):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_retries = max(0, int(max_retries))
        self.timeout = timeout
        self.calls = 0                 # chat 调用总次数(含重试)
        self.retry_count = 0           # 解析失败后的重试次数
        self.fallback_count = 0        # 全部重试失败后走离线规则的次数
        self.network_fallback_count = 0  # 线上后端网络失败降级次数
        self.last_chat_degraded = False
        self.last_error_ = ""

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.last_chat_degraded = False
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        url = f"{self.base_url}/chat/completions"
        try:
            data = _post_json(url, payload, self.api_key, timeout=self.timeout)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("empty content")
            return content
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError,
                TypeError, IndexError) as exc:
            # 线上模型不可用时自动降级, 保证课堂演示不中断
            self.network_fallback_count += 1
            self.last_chat_degraded = True
            self.last_error_ = f"{type(exc).__name__}: {exc}"[:200]
            return self._mock(messages)

    def _mock_label(self, text):
        return ("ad" if _MOCK_AD.search(text) else
                "abuse" if _MOCK_ABUSE.search(text) else
                "privacy" if _MOCK_PRIVACY.search(text) else "normal")

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"] if messages else ""
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = self._mock_label(text)
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": extract_evidence(text, label)}, ensure_ascii=False)

    @staticmethod
    def _parse_json_object(raw):
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("empty model output")
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object found")
        obj = json.loads(raw[start:end + 1])
        if not isinstance(obj, dict):
            raise ValueError("JSON root must be object")
        return obj

    def _parse_moderation(self, raw, text):
        """解析并校验模型输出; 任一字段非法都抛 ValueError 以触发重试。"""
        obj = self._parse_json_object(raw)
        label = str(obj.get("label", "")).strip().lower()
        if label not in ALLOWED_LABELS:
            raise ValueError(f"invalid label: {label!r}")
        try:
            confidence = float(obj.get("confidence", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence not numeric") from exc
        confidence = min(1.0, max(0.0, confidence))
        return {"label": label, "confidence": round(confidence, 4),
                "evidence": extract_evidence(text, label)}

    @staticmethod
    def _moderation_messages(text):
        return [
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ]

    @staticmethod
    def _offline_moderate(text):
        """纯规则离线审核(不经过网络), 用于解析连续失败后的最终降级。"""
        label = ("ad" if _MOCK_AD.search(text) else
                 "abuse" if _MOCK_ABUSE.search(text) else
                 "privacy" if _MOCK_PRIVACY.search(text) else "normal")
        return {"label": label, "confidence": 0.62,
                "evidence": extract_evidence(text, label)}

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence, 附 attempts/degraded。

        - 解析失败会重试 max_retries 次(第二次起 temperature=0 提高确定性);
        - 线上后端网络失败由 chat() 自动降级为 mock, 并标记 degraded=True;
        - 若所有重试仍无法解析, 走 _offline_moderate 并标记 fallback=offline_rule。
        """
        text = "" if text is None else str(text)
        last_error = None
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts += 1
            if attempt > 0:
                self.retry_count += 1
            raw = self.chat(self._moderation_messages(text),
                            temperature=0.2 if attempt == 0 else 0.0, max_tokens=256)
            try:
                obj = self._parse_moderation(raw, text)
                obj["attempts"] = attempts
                obj["degraded"] = bool(self.last_chat_degraded)
                if obj["degraded"]:
                    obj["fallback"] = "offline_mock"
                return obj
            except (ValueError, TypeError, KeyError) as exc:
                last_error = exc
                self.last_error_ = f"{type(exc).__name__}: {exc}"[:200]
        self.fallback_count += 1
        obj = self._offline_moderate(text)
        obj.update({"attempts": attempts, "degraded": True,
                    "fallback": "offline_rule",
                    "error": str(last_error)[:200] if last_error else ""})
        return obj

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        text = (raw or "").strip().strip('"').strip()
        return text or f"依据: {reason}"

    def stats(self):
        return {"calls": self.calls, "retry_count": self.retry_count,
                "fallback_count": self.fallback_count,
                "network_fallback_count": self.network_fallback_count}
