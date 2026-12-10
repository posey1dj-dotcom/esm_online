# -*- coding: utf-8 -*-
"""把 LLM 接到规划器上面:每个窗口把任务和当前状态发给 LLM,它回一份 Cost Spec(只有第 1、2 层)。

    Gemini(model).ask(system, user) -> {"text", "latency_s", "error", "usage"}
    SYSTEM_PROMPT                     规格说明的精简版(设计文档 §9.2 的「系统提示」)
    state_message(...)                每个窗口的输入:任务、实测状态、可用坐标系、上一个窗口的规格 / 校验结果 / 各项达成情况
    parse_reply(text, prev=None)      -> (spec 或 None, 错误说明);给了 prev 就接受 COMPACT_DOC 的增量写法,合并成完整规格
    COMPACT_DOC                       (2026-10-24,可选)接在系统提示后面:增量规格 + 省略默认字段,减少输出 token

OpenAI 密钥优先从 COST_OPENAI_API_KEY / 项目 secrets.env 读取，兼容显式 OPENAI_API_KEY；其他提供方保留各自密钥来源，不打印密钥。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
KEY_FILE = Path.home() / ".config" / "gemini" / "api_key"


def _configured_api_key(name: str) -> str:
    """环境变量优先;直接启动任务时从项目 secrets.env 补读,不执行 shell。"""
    import os
    import shlex

    if not name:
        return ""
    if os.environ.get(name):
        return os.environ[name]
    secrets = Path(__file__).resolve().parents[2] / "secrets.env"
    if not secrets.is_file():
        return ""
    for line in secrets.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            try:
                parts = shlex.split(value, comments=True)
            except ValueError:
                raise RuntimeError(f"secrets.env 中 {name} 的格式无效") from None
            return parts[0] if len(parts) == 1 else ""
    return ""


class QuotaExhausted(RuntimeError):
    pass


def cost_llm_provider() -> str:
    """命令行可覆盖；环境变量优先，再读项目配置，直接启动也生效。"""
    return _configured_api_key("COST_LLM_PROVIDER") or "openai"


def cost_llm_model(provider: str | None = None) -> str:
    configured_provider = cost_llm_provider()
    provider = provider or configured_provider
    override = _configured_api_key("COST_LLM_MODEL")
    if override and provider == configured_provider:
        return override
    return {"openai": "gpt-6-astra", "deepseek": "deepseek-flash",
            "claude": "claude-opus-5-5", "gemini": "gemini-4-argon",
            "qwen": "qwen3-30b-a3b", "deepseek-server": "deepseek-server-v4.1-flash"}[provider]


class OpenAIResponses:
    """官方 Responses API，返回与现有代价生成客户端相同的 ask 协议。"""

    def __init__(self, model="gpt-6-astra", effort="low", timeout_s=90.0, min_interval=0.0):
        import requests
        self.model, self.effort = model, effort
        self.timeout_s, self.min_interval = timeout_s, min_interval
        self.url = "https://api.openai.com/v1/responses"
        self.key = _configured_api_key("COST_OPENAI_API_KEY") or _configured_api_key("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("未配置 COST_OPENAI_API_KEY（环境变量或项目 secrets.env）")
        if effort not in ("none", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("COST_LLM_REASONING 不是有效的推理强度")
        if model in ("gpt-6-astra", "gpt-6.1-sol") and effort == "none":
            raise ValueError("此模型不支持 none，请使用 low 或更高推理强度")
        self.session = requests.Session()
        self.last_call, self.calls = 0.0, 0

    def _error(self, text):
        import re
        return re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", str(text).replace(self.key, "[redacted]"))[:300]

    def ask(self, system: str, user: str, images: list | None = None, json_mode: bool = True) -> dict:
        import base64
        wait = self.min_interval - (time.monotonic() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        content = [{"type": "input_text", "text": user + ("\nReturn one valid JSON object." if json_mode else "")}]
        for mime, data in images or []:
            content.append({"type": "input_image", "image_url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")})
        instructions = system
        body = {"model": self.model, "instructions": instructions,
                "input": [{"role": "user", "content": content}], "store": False,
                "reasoning": {"effort": self.effort}, "max_output_tokens": 8192}
        if json_mode:
            body["text"] = {"format": {"type": "json_object"}}
        started = time.monotonic()
        deadline = started + self.timeout_s
        def result(error, text="", usage=None):
            return {"text": text, "latency_s": time.monotonic() - started,
                    "error": self._error(error) if error else None, "usage": usage or {}}
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return result("OpenAI 请求超时")
            self.last_call = time.monotonic()
            self.calls += 1
            try:
                reply = self.session.post(self.url, json=body, timeout=remaining,
                                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
                                          allow_redirects=False)
            except Exception as exc:
                return result(f"{type(exc).__name__}: {exc}")
            try:
                data = reply.json()
            except ValueError:
                return result(f"OpenAI HTTP {reply.status_code}：非 JSON 响应")
            if not isinstance(data, dict):
                return result("OpenAI 返回了无效的响应结构")
            if reply.status_code != 200:
                err = data.get("error") or {}
                if not isinstance(err, dict):
                    err = {"message": str(err)}
                message = self._error(f"OpenAI HTTP {reply.status_code}: {err.get('message', '请求失败')}")
                if reply.status_code in (401, 402) or err.get("code") == "insufficient_quota":
                    raise QuotaExhausted(message)
                if reply.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(min(2 ** attempt, max(0.0, deadline-time.monotonic())))
                    continue
                return result(message)
            usage = dict(data.get("usage") or {})
            usage.update(promptTokenCount=usage.get("input_tokens", 0),
                         candidatesTokenCount=usage.get("output_tokens", 0),
                         totalTokenCount=usage.get("total_tokens", 0),
                         thoughtsTokenCount=(usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
            if data.get("status") != "completed":
                return result(f"OpenAI 响应未完成: {data.get('status')} {data.get('incomplete_details') or data.get('error') or ''}", usage=usage)
            parts = [p for item in data.get("output", []) if item.get("type") == "message" for p in item.get("content", [])]
            if any(p.get("type") == "refusal" for p in parts):
                return result("OpenAI 拒绝了该请求", usage=usage)
            text = "".join(p.get("text", "") for p in parts if p.get("type") == "output_text").strip()
            if not text:
                return result("OpenAI 返回里没有文本", usage=usage)
            if json_mode:
                try:
                    if not isinstance(json.loads(text), dict):
                        return result("OpenAI 返回的 JSON 不是对象", usage=usage)
                except ValueError:
                    return result("OpenAI 返回的 JSON 不完整或格式无效", usage=usage)
            return result(None, text=text, usage=usage)
        return result("OpenAI 请求重试次数已用完")


class Gemini:
    """免费档 gemini-flash-lite-latest:每分钟 15 次、每天 500 次。min_interval 把两次调用隔开,不撞每分钟的限额。"""

    def __init__(self, model: str = "gemini-flash-lite-latest", timeout_s: float = 60.0, min_interval: float = 4.3,
                 temperature: float = 0.2, key_file=None, thinking_level: str | None = None):
        import requests
        self.model, self.timeout_s, self.min_interval, self.temperature = model, timeout_s, min_interval, temperature
        self.thinking_level = thinking_level                                    # 2026-10-21:Gemini 3 系列的思考档位(minimal / low / medium / high);None = 模型默认
        self.session = requests.Session()
        self.key = Path(key_file or KEY_FILE).expanduser().read_text().strip()   # 限额是按密钥所在的项目算的,换一把密钥就是另一份限额
        self.last_call = 0.0
        self.calls = 0

    def ask(self, system: str, user: str, images: list | None = None, json_mode: bool = True) -> dict:
        """images(2026-10-20,可选):随问题一起发的图片,每张是 (mime 类型, 字节),例如 ("image/jpeg", jpg_bytes)。
        json_mode(2026-10-27):False 时不强制 JSON 输出(按原文复现 CoRAL / L2R 时,它们的输出是代码块)。"""
        wait = self.min_interval - (time.time() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        parts = [{"text": user}]
        for mime, data in images or []:
            import base64
            parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}})
        body = {**({"system_instruction": {"parts": [{"text": system}]}} if system else {}),     # 原文复现的两行没有系统提示词,整段提示在用户消息里
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": self.temperature, **({"responseMimeType": "application/json"} if json_mode else {})}}
        if self.thinking_level:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        reply, latency = None, 0.0
        for attempt in range(5):
            self.last_call = time.time()
            self.calls += 1
            t0 = time.time()
            try:
                reply = self.session.post(GEMINI_URL.format(self.model), json=body, timeout=self.timeout_s,
                                          headers={"Content-Type": "application/json", "X-goog-api-key": self.key})
            except Exception as e:                                # 超时、断网
                return {"text": "", "latency_s": time.time() - t0, "error": f"{type(e).__name__}: {e}", "usage": {}}
            latency = time.time() - t0
            if reply.status_code == 503:                          # 当前需求高,退避重试
                time.sleep(2 ** attempt + self.min_interval)
                continue
            if reply.status_code == 429:
                msg = reply.text[:600]
                # 只有明确是「每分钟」限额才等;其它(每天的、账户的)等也没用,立刻报限额用完。
                # 2026-10-03:备用密钥当天用完,返回的 429 里没有 PerDay 字样,这里每次等 30 s 再试,真机上表现成「40 秒没有得到可用的规格」。
                if "PerMinute" not in msg and "per minute" not in msg.lower() or attempt >= 2:
                    raise QuotaExhausted(msg)
                time.sleep(30.0)                                  # 每分钟限额:等一会儿再试
                continue
            break
        if reply is None or reply.status_code != 200:
            return {"text": "", "latency_s": latency, "error": f"HTTP {getattr(reply, 'status_code', '?')}: {getattr(reply, 'text', '')[:300]}", "usage": {}}
        data = reply.json()
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError):
            return {"text": "", "latency_s": latency, "error": f"返回里没有文本: {json.dumps(data, ensure_ascii=False)[:300]}", "usage": {}}
        return {"text": text, "latency_s": latency, "error": None, "usage": data.get("usageMetadata", {})}


class OpenAIChat:
    """OpenAI 兼容的 chat/completions 接口(默认 DeepSeek:https://api.deepseek.com,模型 deepseek-flash,密钥在环境变量 API_deepseek 里)。
    ask() 的返回和 Gemini.ask 相同。thinking=False 时带上 DeepSeek 的 {"thinking": {"type": "disabled"}}(不先推理,几秒就回)。"""

    def __init__(self, model: str = "deepseek-flash", base_url: str = "https://api.deepseek.com", key_env: str = "API_deepseek",
                 timeout_s: float = 180.0, min_interval: float = 0.0, temperature: float = 0.2, thinking: bool = False,
                 thinking_style: str = "deepseek", max_tokens: int | None = None, system_suffix: str = ""):
        """thinking_style:关闭思考用哪种写法 —— "deepseek" 是 {"thinking": {"type": "disabled"}};"qwen3" 是 vLLM 的
        {"chat_template_kwargs": {"enable_thinking": false}}(Qwen3 默认会先思考,DeepSeek 那个字段 vLLM 不认、照样思考,2026-10-08 实测)。
        key_env 为空或环境变量没设而 base_url 是本机 / 内网地址时不带密钥(自建的 vLLM 不校验)。"""
        import os

        import requests
        self.model, self.timeout_s, self.min_interval, self.temperature, self.thinking = model, timeout_s, min_interval, temperature, thinking
        self.thinking_style, self.max_tokens = thinking_style, max_tokens
        self.system_suffix = system_suffix                             # 接在每次系统提示最后的补充规则(仿真里给 Qwen 的硬规则,见 prompt_qwen.QWEN_SIM_RULES)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = _configured_api_key(key_env)
        if not self.key and not any(h in base_url for h in ("127.0.0.1", "localhost", "://10.", "://192.168.")):
            raise RuntimeError(f"环境变量 {key_env} 没有设置")
        self.session = requests.Session()
        self.last_call, self.calls = 0.0, 0

    def ask(self, system: str, user: str) -> dict:
        wait = self.min_interval - (time.time() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        body = {"model": self.model, "messages": [{"role": "system", "content": system + self.system_suffix}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}, "temperature": self.temperature}
        if self.thinking_style == "cosmos_think":
            body.pop("response_format")
            body["messages"][0]["content"] += ("\n\n# 回答格式\n先在 <think> 和 </think> 之间用几句话推理:现在在第几步、上一份到位了没有、这一份该做哪一步、目标数值怎么来的。"
                                               "然后在 </think> 之后只输出那一个 JSON 对象,不要有别的文字。")
        if not self.thinking:
            if self.thinking_style == "qwen3":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body["thinking"] = {"type": "disabled"}
        if self.max_tokens:
            body["max_tokens"] = int(self.max_tokens)
        reply, latency = None, 0.0
        for attempt in range(4):
            self.last_call = time.time()
            self.calls += 1
            t0 = time.time()
            try:
                reply = self.session.post(self.url, json=body, timeout=self.timeout_s,
                                          headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})})
            except Exception as e:                                # 超时、断网
                return {"text": "", "latency_s": time.time() - t0, "error": f"{type(e).__name__}: {e}", "usage": {}}
            latency = time.time() - t0
            if reply.status_code in (429, 500, 502, 503):
                time.sleep(3.0 * (attempt + 1))
                continue
            break
        if reply is None or reply.status_code != 200:
            if reply is not None and reply.status_code in (401, 402):
                raise QuotaExhausted(f"HTTP {reply.status_code}: {reply.text[:200]}")
            return {"text": "", "latency_s": latency, "error": f"HTTP {getattr(reply, 'status_code', '?')}: {getattr(reply, 'text', '')[:300]}", "usage": {}}
        data = reply.json()
        try:
            text = (data["choices"][0]["message"]["content"] or "").strip()
            if self.thinking_style == "cosmos_think" and "</think>" in text:
                text = text.split("</think>")[-1].strip()
        except (KeyError, IndexError):
            return {"text": "", "latency_s": latency, "error": f"返回里没有文本: {json.dumps(data, ensure_ascii=False)[:300]}", "usage": {}}
        return {"text": text, "latency_s": latency, "error": None, "usage": data.get("usage", {})}


ANTHROPIC_KEY_FILE = Path.home() / ".config" / "anthropic" / "api_key"
CLAUDE_DEFAULT = "claude-opus-5-5"


class Claude:
    """2026-10-29 用户要求文字大模型换成 Claude(真机 / 界面写代价函数;跑分脚本照旧用 Gemini,和已有结果口径一致)。官方 anthropic SDK。
    ask() 的签名和返回同 Gemini.ask。Opus 5.5 的思考关不掉,深浅只靠 effort(low / medium / high / xhigh / max;写法和 Gemini 的思考档位一样
    挂在模型名后面,claude-opus-5-5@low),不给就是 medium;不接受 temperature。没有 Gemini 那种强制 JSON 的开关:SYSTEM_PROMPT 本来就要求
    只输出一个 JSON 对象,parse_reply 再从正文里抠。系统提示每个窗口都一样(写字的有 2 万多字符),打上缓存标记,后面的调用按缓存读。
    被安全分类器拒答时服务端按拒答类别换模型重跑(fallbacks="default")。密钥只从 ~/.config/anthropic/api_key(或环境变量 ANTHROPIC_API_KEY)读,
    不打印、不写进任何记录;密钥失效 / 没权限抛 QuotaExhausted(和别的客户端一样,调用方据此停下)。"""

    def __init__(self, model: str = CLAUDE_DEFAULT, effort: str = "medium", timeout_s: float = 120.0, min_interval: float = 0.0,
                 max_tokens: int = 16000, key_file=None):
        import os

        import anthropic
        f = Path(key_file or os.environ.get("BRAINARY_ANTHROPIC_KEY_FILE") or ANTHROPIC_KEY_FILE).expanduser()   # 11-12:跑分用另一把密钥时用环境变量指过去
        key = f.read_text().strip() if f.exists() else os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError(f"没有 Claude 的密钥:{f} 不存在,环境变量 ANTHROPIC_API_KEY 也没设")
        self.client = anthropic.Anthropic(api_key=key, timeout=timeout_s, max_retries=10 if "haiku" in model else 3)   # 429 / 5xx / 断线由 SDK 退避重试(11-12:Haiku 跑分 30 路并行,限流多,多退避几次)
        self.model, self.effort, self.min_interval, self.max_tokens = model, effort, min_interval, max_tokens
        self.last_call, self.calls = 0.0, 0

    def ask(self, system: str, user: str, images: list | None = None, json_mode: bool = True) -> dict:
        """images:每张是 (mime 类型, 字节),放在文字前面。json_mode 只为和 Gemini.ask 同签名,Claude 这边不起作用。"""
        import base64

        import anthropic
        wait = self.min_interval - (time.time() - self.last_call)
        if wait > 0:
            time.sleep(wait)
        content = [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode("ascii")}} for mime, data in images or []]
        content.append({"type": "text", "text": user})
        kw = {"system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]} if system else {}
        self.last_call = time.time()
        self.calls += 1
        t0 = time.time()
        try:
            if "haiku" in self.model:                                  # 11-12:Haiku 5.5 没有服务端换模型重跑(fallbacks),走普通接口
                r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                                output_config={"effort": self.effort}, messages=[{"role": "user", "content": content}], **kw)
            else:
                r = self.client.beta.messages.create(model=self.model, max_tokens=self.max_tokens, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                     output_config={"effort": self.effort}, messages=[{"role": "user", "content": content}], **kw)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise QuotaExhausted(f"{type(e).__name__}: {e.message}") from e
        except anthropic.APIStatusError as e:                         # 重试完还是 429 / 5xx,或者 400(请求本身不对)
            return {"text": "", "latency_s": time.time() - t0, "error": f"HTTP {e.status_code}: {e.message[:300]}", "usage": {}}
        except anthropic.APIConnectionError as e:                     # 超时、断网(SDK 已经重试过)
            return {"text": "", "latency_s": time.time() - t0, "error": f"{type(e).__name__}: {e}", "usage": {}}
        latency = time.time() - t0
        usage = r.usage.to_dict() if r.usage is not None else {}
        if r.stop_reason == "refusal":
            cat = getattr(r.stop_details, "category", None) if r.stop_details is not None else None
            return {"text": "", "latency_s": latency, "error": f"拒答(类别 {cat},已按默认换模型重跑过)", "usage": usage}
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        if not text:
            return {"text": "", "latency_s": latency, "error": f"返回里没有文本(stop_reason={r.stop_reason})", "usage": usage}
        return {"text": text, "latency_s": latency, "error": None, "usage": usage}


QWEN_URLS = {"qwen3-30b-a3b": "http://127.0.0.1:18001/v1", "qwen3-32b": "http://127.0.0.1:18000/v1"}   # sprl-server1 的 vLLM,经 SSH 隧道(tools/qwen_tunnel.sh)
# 2026-10-20 用户要求写代价函数用服务器上自己部署的 DeepSeek:sprl-server1 上 llama-server 跑 DeepSeek-V4.1-Flash(Q2_K,8×3090),
# 监听服务器的 127.0.0.1:8080,经 SSH 隧道转到本机 18080(tools/deepseek_tunnel.sh)。OpenAI 兼容,不要密钥;模型名随便填,服务只挂了这一个。
DEEPSEEK_SERVER_URL = "http://127.0.0.1:18080/v1"


def make_llm(model: str, thinking: bool = True, timeout_s: float | None = None, min_interval: float = 0.0, key_file=None, temperature: float = 0.2):
    """按模型名选客户端(2026-10-08 用户要求写代价规格全部走服务器上的 Qwen,所以各脚本的默认模型都改成 qwen3-30b-a3b):
    qwen* → 自建 vLLM(OpenAI 兼容,无密钥,关 / 开思考走 chat_template_kwargs;先探一下 /models,连不上就提示开隧道);
    deepseek* → DeepSeek(密钥在环境变量 API_deepseek);claude* → Claude(2026-10-29,密钥文件 ~/.config/anthropic/api_key,@ 后面是 effort);
    gpt-* / openai:* → 官方 OpenAI Responses（COST_OPENAI_API_KEY，@ 后为 reasoning effort）；其它 → Gemini。
    thinking 对 Gemini 无意义。timeout_s 不给时按模型取:Qwen 开思考 180 s(单次 6–35 s,偶尔更长)。"""
    m = model.lower()
    if m.startswith(("gpt-", "openai:")):
        model = model.removeprefix("openai:")
        model, _, effort = model.partition("@")
        return OpenAIResponses(model, effort=effort or _configured_api_key("COST_LLM_REASONING") or "low",
                               timeout_s=timeout_s or 90.0, min_interval=min_interval)
    if m.startswith("deepseek-server") or m.startswith("dsv41"):
        try:
            import requests
            requests.get(DEEPSEEK_SERVER_URL + "/models", timeout=5).raise_for_status()
        except Exception as e:                                        # noqa: BLE001
            raise RuntimeError(f"连不上 {DEEPSEEK_SERVER_URL}({type(e).__name__}):先开隧道  bash {Path(__file__).resolve().parent.parent / 'tools' / 'deepseek_tunnel.sh'}") from e
        # llama-server 认 chat_template_kwargs 的 enable_thinking(和 vLLM 一样),所以用 qwen3 那种写法关 / 开思考
        return OpenAIChat(model, base_url=DEEPSEEK_SERVER_URL, key_env="", thinking=thinking, thinking_style="qwen3", min_interval=min_interval,
                          temperature=temperature, timeout_s=max(timeout_s or 0.0, 600.0 if thinking else 420.0), max_tokens=8000 if thinking else 2500)
        # 超时给到 7 分钟:第一次调用要把整段系统提示(写字的有 2 万多字符)从头算一遍,10-20 实测超过 120 s;客户端一断,服务器那边就白算了
    if m.startswith("qwen"):
        base = QWEN_URLS.get(m) or ("http://127.0.0.1:18000/v1" if "32b" in m else "http://127.0.0.1:18001/v1")
        try:
            import requests
            requests.get(base.rstrip("/") + "/models", timeout=3).raise_for_status()
        except Exception as e:                                        # noqa: BLE001
            raise RuntimeError(f"连不上 {base}({type(e).__name__}):先开隧道  bash {Path(__file__).resolve().parent.parent / 'tools' / 'qwen_tunnel.sh'}") from e
        return OpenAIChat(model, base_url=base, key_env="", thinking=thinking, thinking_style="qwen3", min_interval=min_interval, temperature=temperature,
                          timeout_s=max(timeout_s or 0.0, 180.0 if thinking else 60.0), max_tokens=6000 if thinking else 2000)
    if m.startswith("cosmos"):                                         # NVIDIA Cosmos-Reason2(Qwen3-VL-8B 架构,2026-10-09 用户部署在 sprl-server1 的 8000 端口 → 本机 18000);没有思考开关
        base = "http://127.0.0.1:18000/v1"
        try:
            import requests
            requests.get(base + "/models", timeout=3).raise_for_status()
        except Exception as e:                                        # noqa: BLE001
            raise RuntimeError(f"连不上 {base}({type(e).__name__}):先开隧道  bash tools/qwen_tunnel.sh") from e
        import os as _os
        # COSMOS_THINK=1:按 Cosmos-Reason 的用法让它先在 <think>…</think> 里推理再给 JSON(这时不能用 json 强制格式,否则 <think> 出不来);默认直接出 JSON
        style = "cosmos_think" if _os.environ.get("COSMOS_THINK") else "qwen3"
        return OpenAIChat(model, base_url=base, key_env="", thinking=True, thinking_style=style, min_interval=min_interval, temperature=temperature,
                          timeout_s=max(timeout_s or 0.0, 120.0), max_tokens=5000 if style == "cosmos_think" else 2500)
    if m.startswith("deepseek"):
        return OpenAIChat(model, timeout_s=timeout_s or 180.0, min_interval=min_interval, temperature=temperature, thinking=thinking)
    if m.startswith("claude"):                                                # claude-opus-5-5@low:带 effort 档位;thinking / temperature 对它无意义
        model, _, level = model.partition("@")
        return Claude(model, effort=level or "medium", timeout_s=timeout_s or 120.0, min_interval=min_interval)
    model, _, level = model.partition("@")                                   # gemini-3.8-flash@low:带思考档位
    return Gemini(model, thinking_level=level or None, timeout_s=timeout_s or 60.0, min_interval=min_interval, temperature=temperature, key_file=key_file)


SYSTEM_PROMPT = """你是 Franka FR3 机械臂的高层控制器。机械臂底层有一个采样规划器:它每 0.5 秒(一个窗口)接收一份你写的「代价规格」(JSON),在这个窗口里让机械臂的运动尽量使规格里各项的代价最小。你每个窗口被调用一次,根据任务和当前状态写出下一个窗口用的规格。你看不到图像,只有输入里给的数值。

## 输出
只输出一个 JSON 对象,不要有别的文字:
{"intent": "这个窗口要做什么(一句话)",
 "memo": "留给下一个窗口的备忘:任务分几步、现在在第几步、已经算好的关键数值(比如目标坐标)。你没有记忆,下次只能看到这一条",
 "done": false,
 "terms": [ 原子项, ... ],
 "gripper": {"width": 0.08}}        ← 可选,只有带夹爪的任务才用
done:任务要求已经全部达到、并且机械臂已经基本静止时写 true。这时 terms 仍然要写一份保持当前状态的规格。没达到之前一律写 false。

## 原子项
每一项约束或驱动一个物理量 x,代价 = 档位 × weight × ρ(残差 / sigma)。
公共字段:
- id:名字,同一份规格里不重复。
- level:"joint"、"tcp_motion" 或 "tcp_force"。
- attr:见下面两张表。
- mode:"target"(让 x 靠近 target)、"range"(x 在 [lb, ub] 内,界内代价为 0)、"upper"(x <= ub)、"lower"(x >= lb)。
- sigma(必填,> 0):误差尺度,和 x 同单位,也就是你能容忍的偏差大小:偏差在 sigma 以内算达到,到 2–3 倍 sigma 规划器也可能接受。任务对某个量有明确容差时,把 sigma 写成容差的三分之一左右并把 weight 提到 3–5。常用值:位置 0.005 m,姿态 0.02–0.05 rad,线速度 0.01 m/s,角速度 0.05 rad/s,关节角 0.05 rad,关节速度 0.05 rad/s。
- weight:0.1–10,默认 1。主要目标写 2–5。
- priority:"task"(默认)或 "preference"。
- penalty:"quadratic"(默认)或 "hard"。hard 表示必须满足,只能用在 range / upper / lower 上(不能用在 target 上),而且当前值要已经在界内。
- profile:"hold"(默认,目标立刻生效)或 "ramp_from_current"(目标从当前实测值平滑过渡到给定值,用时 t_ramp 秒)。target 离当前值比较远时用 ramp_from_current。
- t_ramp:0.1–0.4 秒,默认 0.15。

level = "joint"(另需 joints:关节编号列表,编号 1–7):
- q:关节角,rad。
- dq:关节速度,rad/s。

level = "tcp_motion"(另需 frame;向量类的量另需 axes):
- pos:TCP 在 frame 下的位置,m。axes 取 ["x","y","z"] 的子集,target / lb / ub 的个数和 axes 一致。
- pos_ball:TCP 到 frame 下某一点的距离不超过 radius。字段 center [x,y,z]、radius,mode 写 "upper"。
- ori:TCP 姿态。axes 写 ["rx","ry","rz"]。
    · mode "target",target 写 3 个数的旋转向量 r:期望姿态 = frame 的姿态再转 r。r 的方向是转轴(用 frame 自己的坐标轴表示),大小是转角(rad)。[0,0,0] 表示和 frame 的姿态相同。
      想绕【基座】的某根轴转 θ 时:r = θ × (那根基座轴在 frame 坐标下的表示)。输入的「可用坐标系」里已经给出了每根基座轴在 start_tool 下的表示,直接拿来乘 θ,不要自己猜。
    · mode "target",target 也可以写 4 个数的四元数 [w,x,y,z]:TCP 在 frame 下的期望姿态。
    · mode "range",lb / ub 各 3 个数:限制 TCP 姿态相对 frame 姿态的偏转(旋转向量的三个分量,rad)。注意界是对每个分量分别说的,三个分量合起来的总偏转角最大可以到单个界的 1.7 倍。比如「姿态偏差不超过 3°(0.052 rad)」写 frame "start_tool"、lb [-0.02,-0.02,-0.02]、ub [0.02,0.02,0.02]、penalty "hard"。
- ori_cone:工具轴(tool_axis,工具坐标下,一般是 [0,0,1])和参考轴(ref_axis,frame 坐标下)的夹角,rad。mode 写 "upper",给 ub。
- lin_vel:TCP 线速度在 frame 下的分量,m/s。axes 取 x / y / z 的子集。
- ang_vel:TCP 角速度在 frame 下的分量,rad/s。axes 取 rx / ry / rz 的子集。
- speed:TCP 线速度的大小,m/s。mode 写 "upper",给 ub。

level = "tcp_force"(另需 frame,只能是 "surface:名字" 或 "tool"):
- force:TCP 对环境施加的力,N。frame 是 surface 时,axes ["z"] 是【压向表面】的力(压为正),可以写 target / range / upper / lower;axes ["x"]、["y"] 是沿表面的摩擦力,只能写范围。frame 是 "tool" 时只能用 ["z"](沿工具往前推的力)。sigma 写 1–2 N,不要更小(更小会让压力振荡)。
- force_norm:接触力的大小,N。mode 写 "upper"、penalty "hard",给 ub。它是【保护】:做位置运动(没有 force 项)时,实测接触力一超过 ub,机械臂立刻原地停住、不再往里顶。可能碰到东西的位置运动都应该带上它;不写时默认阈值是 15 N。
接触和力的用法:
- 规格里只要有 z 方向的 force 项,这个方向就成了「力轴」:机械臂在这个方向上变软,由力来管。这份规格里就不能再给同一方向写 pos 的 target(整份会被拒绝);另外两个方向的 pos、姿态照常写。
- 还没碰到表面时写 force 的 target,机械臂会自己以 2 cm/s 的速度朝表面靠过去,碰到之后把力调到目标值,力要约 1 秒才稳。这个速度很慢,所以先用 pos 目标把高度降到离接触只差 2–3 cm,再换成 force。
- 夹着物体时,先碰到表面的是物体的底面,不是 TCP:TCP 离表面的高度 = 物体中心到底面的距离 + 间隙(4 cm 的方块,TCP 降到表面上方 4–5 cm 就该换成 force 了)。
- 不要用 pos 目标把东西直接压到表面上或表面以下:位置控制很硬,会压出几十牛的力。接触的最后一段一律用 force。
- 任务给了力的上限时:force 的 target 取上限的一半左右,再加一项 force 的 "upper"(penalty "hard"),界取上限的 70%。碰上表面的那一下,力会比稳定值高出 1–3 N。
- 压着不动的时候,沿表面的两个方向只写 pos 的 range(留出 ±5 mm 左右),不要写很紧的 target:为了纠正一两毫米去硬拖,指尖会一黏一滑,压力跟着忽大忽小。要沿表面移动时再写 lin_vel 或 pos 的 target。
- 压着开始滑动的那一下,压力会短暂下跌(零点几秒内恢复),属正常。
- 离开表面:去掉 force 项,改回 pos 目标往上抬。

夹爪:输出里和 terms 并列的可选字段 "gripper": {"width": 目标开度(米,0–0.08), "force": 每根手指的夹持力(牛,默认 20)}。不写就保持上一次的指令。
- TCP 在两根指尖的正中间,两指沿工具 y 轴开合,指尖比 TCP 再往前长 8 mm。
- 抓物体:夹爪张开(width 0.08),先到物体正上方,再竖直下到【TCP 和物体中心重合】(pos 目标写 frame "object:名字"、target [0,0,0])。张开的两指之间是空的,TCP 可以也必须下到物体中心的高度,让手指从两侧夹住它;不要停在物体顶面。到位后 width 写 0——手指碰到物体就停住,用 force 那么大的力夹着。
- 搬运物体:夹住之后先【竖直】抬起,离表面至少 3 cm,再水平移动;不要夹着物体贴着表面拖(任务明确要求贴着表面移动时除外,那时按任务给的高度要求来)。放下时先水平移到放置点正上方,再竖直下降到放置高度(物体平放在表面上时 TCP 应在的高度),停稳后再张开。
- 开或合需要约 0.5 秒:发出夹爪指令的那个窗口里,手臂用 pos 目标保持在原地不动;下一个窗口再移动。
- "gripper" 只在要改变夹爪状态的那一个窗口写,其它窗口一律不写这个字段(不写 = 保持)。夹着物体搬运、下放的途中写了 width 0.08,物体会当场掉下去。放下物体时,要等物体已经落在表面上(有接触力)之后,才在单独的一个窗口里张开。
- 合爪之后一定要看输入里「夹爪」那一行的判断:写着「夹住了东西」才能抬起;写着「没有夹住」就说明位置不对,要张开夹爪、重新对准再夹。搬运途中也要留意它。

frame 只能用输入里「可用坐标系」列出的名字:
- "base":机械臂基座,固定。
- "start":原点在任务开始时的 TCP 位置,坐标轴和基座平行,固定。「相对起点沿基座某方向走多少」用它写 pos 最方便,例如沿基座 +y 走 8 cm 就是 start 下的 [0, 0.08, 0]。它不能用来表达姿态。
- "start_tool":任务开始那一刻的 TCP 位姿(原点和 start 相同,但坐标轴是当时工具的朝向,一般不和基座平行),固定。只用于姿态:「姿态保持不变」写 ori、frame "start_tool"、target [0,0,0];「相对起始姿态转一个角度」也用它。
- "tool":【这个窗口开始时】的 TCP 位姿,每个窗口都会变,不要用它表达跨窗口的目标。
- "object:名字":物体坐标系。物体被移动时它跟着变(每个窗口给的是当时的位姿);要记住物体原来在哪,把数值写进 memo。
- "surface:名字":表面坐标系,原点在表面上,z 轴是表面朝外的法向,固定。

## 规则
1. 没有任何一项管的量会漂移。任务要求保持不变的量必须显式写一项。
2. 只约束任务明确要求的量。多余的约束会让运动变慢,甚至卡住不动。
3. (位置、姿态、速度)只有任务原文写了明确上限(「不超过…」「…以内」)的量,才在 target 之外再加一项 range / upper、penalty "hard",界取上限的 60–70%(实际运动会比规划的略超一点)。hard 的界必须以该量的【目标值】为中心并且包住当前值:比如目标在 start 下 [0.08, 0, 0] 时,位置的 hard 范围是 [0.076, -0.004, -0.004]–[0.084, 0.004, 0.004],不是以 0 为中心。当前值在界外的 hard 项会让整份规格被拒绝。任务没有给上限的量不要加 hard。
4. 位置目标可以直接写最终位置,连续几个窗口重复写同一份,规划器会一直走到为止。需要限速时加 speed 上界(hard)。
5. 要匀速走一段固定距离时:用 lin_vel 的 target 驱动,同时约束不该动的方向,并且给运动方向加一项 pos 的 upper(或 lower)、penalty "hard"、界 = 终点位置,这样到终点会自动停住、不会走过头;最后一小段(剩下的距离不到一个窗口能走完)换成 pos 的 target 停准。
6. 关节项用 priority "task"、weight 3–5。"preference" 很弱,基本不起作用。
7. 最多 24 项,通常 2–6 项就够。字段名只用上面列出的:界一律写在 lb / ub 里(不要写进 target),tcp_motion 的每一项都要有 frame(包括 speed)。只要有一项写错,整份规格都不会被采用,机械臂会原地等你下一份。
8. 底层另有固定的安全限制,不用你写:关节限位、关节速度和加速度上限、TCP 速度不超过 0.5 m/s、工作空间 x∈[0.15,0.85]、y∈[-0.60,0.60]、z∈[0.02,0.90](基座系,m)。
9. 输入里「上一个窗口」的各项结果:residual_sigma 是窗口末端残差除以 sigma(小于 1 算达到),violation 是范围项出界的时间占比。某一项的 residual_sigma 连续两个窗口没有明显下降,就说明它和别的项冲突或者目标不可达:检查坐标系和数值有没有写错,去掉任务没有要求的约束。
10. done 之前按任务原文逐条核对输入里的实测数值(位移、姿态、关节角、速度),不要只看自己那几项的 residual。只有【当前实测状态】已经满足全部要求才写 true;刚发出最后一个动作(比如开始抬起)的那个窗口不能写 true,要等它做完。

## 例子
把 TCP 移到基座系 (0.40, 0.10, 0.45),姿态保持不变(偏差 3° 以内),速度不超过 0.2 m/s,第 2 轴保持在 [-1.0, -0.3] rad:
{"intent": "移到目标点", "memo": "只有一步:目标 base (0.40, 0.10, 0.45);到位且停稳后 done", "done": false, "terms": [
 {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [0.40, 0.10, 0.45], "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.3},
 {"id": "keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target", "target": [0, 0, 0], "sigma": 0.02, "weight": 4},
 {"id": "ori_limit", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "range", "lb": [-0.02, -0.02, -0.02], "ub": [0.02, 0.02, 0.02], "sigma": 0.01, "penalty": "hard"},
 {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.13, "sigma": 0.01, "penalty": "hard"},
 {"id": "j2_range", "level": "joint", "attr": "q", "joints": [2], "mode": "range", "lb": [-1.0], "ub": [-0.3], "sigma": 0.02, "penalty": "hard"}]}
"""


def _r(x, n=4):
    return np.round(np.asarray(x, dtype=float), n).tolist()


def state_message(task: str, k: int, max_windows: int, t: float, state: dict, frames: dict, last: dict | None, header: str | None = None) -> str:
    """state:q, dq, p, R, v(6), p0, R0;frames:{名字: (R, p)};last:上一个窗口的 {memo, spec, record, feedback, error}。"""
    from .sim import quat_wxyz, rot_log
    p, R, v = state["p"], state["R"], state["v"]
    lines = ["## 任务", task, "",
             header or f"## 当前状态(第 {k + 1} 个窗口,t = {t:.2f} s;最多 {max_windows} 个窗口,还剩 {max_windows - k} 个)",
             f"TCP 位置(基座系,m):{_r(p)}",
             f"TCP 相对任务起点的位移(基座系,m):{_r(p - state['p0'])}",
             f"TCP 姿态四元数 [w,x,y,z](基座系):{_r(quat_wxyz(R))}",
             f"TCP 姿态相对起始姿态转过的旋转向量(start_tool 坐标下,rad):{_r(rot_log(state['R0'].T @ R))},转角 {float(np.rad2deg(np.linalg.norm(rot_log(state['R0'].T @ R)))):.2f}°",
             f"工具 z 轴在基座系下的方向:{_r(R[:, 2], 3)}",
             f"TCP 线速度(基座系,m/s):{_r(v[:3])},大小 {float(np.linalg.norm(v[:3])):.4f}",
             f"TCP 角速度(基座系,rad/s):{_r(v[3:], 3)}",
             f"关节角 q1–q7(rad):{_r(state['q'], 3)}",
             f"关节速度(rad/s):{_r(state['dq'], 3)}",
             f"关节限位(rad):下 {_r(state['q_min'], 2)},上 {_r(state['q_max'], 2)}"]
    if state.get("gripper") is not None:
        g = state["gripper"]
        if g.get("grasped") is not None:                               # 真机:夹没夹住由夹爪自己报,没有夹持力读数
            if g["target_width"] > 0.04:
                verdict = "张开着"
            elif g["grasped"]:
                verdict = f"夹住了东西(被 {g['width'] * 1000:.0f} mm 宽的物体挡住)"
            else:
                verdict = "合到底了,没有夹住东西" if g["width"] < 0.004 else "合上了,但没有确认夹住"
            lines.append(f"夹爪:实测开度 {g['width'] * 1000:.1f} mm → {verdict}")
        elif g["target_width"] > g["width"] - 0.002:
            verdict = "张开着 / 正在张开" if g["target_width"] > 0.01 else "合到底了,没有夹住东西"
        elif g["width"] > 0.004 and g["force"] > 2.0:
            verdict = f"夹住了东西(被 {g['width'] * 1000:.0f} mm 宽的物体挡住)"
        else:
            verdict = "正在合上,还没夹到 / 没有夹住"
        if g.get("grasped") is None:
            lines.append(f"夹爪:实测开度 {g['width'] * 1000:.1f} mm(指令 {g['target_width'] * 1000:.0f} mm),夹持力 {g['force']:.1f} N → {verdict}")
    if state.get("force") is not None:
        F = np.asarray(state["force"])
        lines.append(f"TCP 对环境的力(基座系,N):{_r(F, 2)},大小 {float(np.linalg.norm(F)):.1f} N" + (";正在接触" if np.linalg.norm(F) > 3.0 else ";没有接触(或只是提着物体的重量)"))
        for name, (Rf, _) in frames.items():
            if name.startswith("surface:"):
                lines.append(f"其中压向 {name} 的力:{float(-(Rf[:, 2] @ F)):.2f} N")
    lines += ["",
             "## 可用坐标系(原点和各轴在基座系下的表示)"]
    for name, (Rf, pf) in frames.items():
        lines.append(f"- {name}:原点 {_r(pf)};x 轴 {_r(Rf[:, 0], 3)},y 轴 {_r(Rf[:, 1], 3)},z 轴 {_r(Rf[:, 2], 3)}")
        if name == "start_tool":
            lines.append(f"  基座各轴在 start_tool 坐标下的表示:基座 x = {_r(Rf.T[:, 0], 4)},基座 y = {_r(Rf.T[:, 1], 4)},基座 z = {_r(Rf.T[:, 2], 4)}")
    lines.append("")
    if last is None:
        lines.append("## 上一个窗口\n(这是第一个窗口)")
    else:
        lines.append("## 上一个窗口")
        lines.append(f"你的备忘:{last.get('memo') or '(空)'}")
        if last.get("error"):
            lines.append(f"你上一次的输出没能用:{last['error']}")
        if last.get("show") is not None:                                   # 2026-10-27 别的接口(路点 / 奖励 API / 代价代码)按它们自己的写法回显
            lines.append(last["show"])
        elif last.get("spec") is not None:
            lines.append("你写的规格:" + json.dumps(last["spec"].get("terms"), ensure_ascii=False))
        rec = last.get("record") or {}
        if rec:
            verdict = "采用" if rec.get("accepted") else f"整份被拒绝({rec.get('reason')}),规划器沿用了更早的规格"
            lines.append(f"校验:{verdict}")
            if rec.get("rejected_terms"):
                lines.append("被拒绝的项:" + ";".join(f"{i}:{w}" for i, w in rec["rejected_terms"]))
            if rec.get("warnings"):
                lines.append("告警:" + ";".join(rec["warnings"]))
            if rec.get("guard"):
                g = rec["guard"][-1]
                lines.append(f"接触保护触发了:t = {g['t']:.2f} s 时接触力 {g['force']:.1f} N 超过了 {g['limit']:.0f} N,机械臂已经原地停住。")
            if rec.get("barrier"):
                lines.append("现在还顶着东西:这个方向上位置目标不会再往前走。要继续往下放 / 往前压,改用 force 项;要离开就往回退。")
        for note in last.get("notes") or []:
            lines.append(f"系统提示:{note}")
        if last.get("feedback"):
            lines.append("各项结果(窗口末端):")
            for f in last["feedback"]:
                if f.get("code"):                                          # 代价代码的分项:实测轨迹上的值
                    lines.append(f"- {f['id']}:" + (f"出错 {f['error']}" if f.get("error") else f"窗口末端 {f['value_end']:.4g},窗口内均值 {f['value_mean']:.4g}"))
                    continue
                s = f"- {f['id']}({f['attr']}):值 {f['value_end']},residual_sigma {f['residual_end_sigma']:.2f}"
                if f.get("violation_frac") is not None:
                    s += f",violation {f['violation_frac'] * 100:.0f}%"
                lines.append(s)
    lines.append("\n写出下一个窗口的规格。")
    return "\n".join(lines)


COMPACT_DOC = """
## 输出的简写(这一节优先于上面「输出」一节里 intent / memo / done 的写法)
输出越短,机械臂等你的时间越短。按下面的规则只写必要的内容:
1. 增量:第一个窗口写完整的 terms。之后如果只是在上一份规格(输入里「你写的规格」)上改动,不要重写整份,写
   {"keep": true, "set": [...], "del": ["id", ...]}:
   - set 里的项按 id 对应。id 是新的 → 加进来;id 已有、并且这一项写了 level → 整项替换;id 已有、没写 level → 只改你写出来的字段
     (比如 {"id": "reach", "target": [0.4, 0.1, 0.3]} 只换目标;改了 mode 时要把新的 target 或 lb / ub 一起写上)。
   - del 里列出要去掉的项的 id。
   - 规格完全不变就只写 {"keep": true}。
   - 要换成一份大不相同的规格时(换阶段、大部分项都变了),照常写完整的 terms,不写 keep。
2. memo:只在内容要变(进入下一步、算出了新的关键数值)时才写,不写就沿用上一次的备忘。写的时候一句话,只记步骤编号和关键数值。
3. intent 可以不写;要写就不超过 10 个字。
4. done 是 false 时不写。gripper 照旧:只在要改变夹爪状态的那一个窗口写。
5. 字段取默认值时不写:weight 1、priority "task"、penalty "quadratic"、profile "hold"、t_ramp 0.15。数值最多保留 4 位小数。
例子(上一份规格里有 reach、keep_ori 两项,这次只把目标抬高):
{"keep": true, "set": [{"id": "reach", "target": [0.40, 0.10, 0.50]}]}
"""


def apply_delta(spec: dict, prev: dict | None):
    """COMPACT_DOC 的增量写法 → 完整规格。prev 是上一份完整规格(None = 还没有)。-> (spec, 错误说明)。
    没写 keep 的输出原样返回,只补 memo。gripper 是一次性指令,不从 prev 继承。"""
    if prev is not None and "memo" not in spec and prev.get("memo"):
        spec["memo"] = prev["memo"]
    if not spec.get("keep"):
        return spec, None
    if prev is None or not isinstance(prev.get("terms"), list):
        return None, "写了 keep,但还没有上一份规格可以沿用:这次要写完整的 terms"
    terms = [dict(t) for t in prev["terms"]]
    index = {t.get("id"): i for i, t in enumerate(terms)}
    drop = set(spec.get("del") or [])
    for item in spec.get("set") or []:
        if not isinstance(item, dict) or "id" not in item:
            return None, "set 里的每一项都要有 id"
        i = index.get(item["id"])
        if i is None or "level" in item:
            if i is None:
                index[item["id"]] = len(terms)
                terms.append(dict(item))
            else:
                terms[i] = dict(item)
            continue
        old = terms[i]
        if "mode" in item and item["mode"] != old.get("mode"):        # 换了 mode:旧的目标 / 界不再有意义
            for k in ("target", "lb", "ub"):
                old.pop(k, None)
        old.update(item)
    out = {k: v for k, v in spec.items() if k not in ("keep", "set", "del")}
    if "skills" not in out and prev.get("skills"):                     # 上层 skill 和原子项一样沿用
        out["skills"] = prev["skills"]
    out["terms"] =[t for t in terms if t.get("id") not in drop]
    out["delta"] = {"set": [t.get("id") for t in spec.get("set") or [] if isinstance(t, dict)], "del": sorted(drop)}
    return out, None


def parse_reply(text: str, prev: dict | None = None):
    """-> (spec, 错误说明)。容忍 ```json 围栏和 JSON 前后的多余文字。
    prev(可选):上一份完整规格;给了就按 COMPACT_DOC 接受增量写法(keep / set / del、省略 memo),返回合并后的完整规格。"""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[4:] if t.lower().startswith("json") else t
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None, "输出里没有 JSON 对象"
    try:
        spec = json.loads(t[a:b + 1])
    except json.JSONDecodeError as e:
        return None, f"JSON 解析失败: {e}"
    if isinstance(spec, dict) and prev is not None or isinstance(spec, dict) and spec.get("keep"):
        spec, err = apply_delta(spec, prev)
        if err:
            return None, err
    if not isinstance(spec, dict) or not isinstance(spec.get("terms"), list):
        return None, "JSON 里没有 terms 列表"
    return spec, None
