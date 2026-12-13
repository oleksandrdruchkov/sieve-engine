"""
Тести llm_providers без мережі: NVIDIA через підставний post, повтори при 429, відмова від JSON mode.
Запуск:  python3 test_providers.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_providers as llm  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


class Resp:
    def __init__(self, code, data=None, text=""):
        self.status_code, self._d, self.text = code, data, text

    def json(self):
        return self._d


def ok(content):
    return Resp(200, {"choices": [{"message": {"content": content}}]})


calls = []


def post_seq(*responses):
    it = iter(responses)

    def post(url, json, timeout, headers):
        calls.append({"url": url, "body": json, "auth": headers["Authorization"]})
        return next(it)
    return post


msgs = [{"role": "user", "content": "привіт"}]
print("G1. NVIDIA: запит і відповідь")
calls.clear()
out = llm.chat("nvidia", "KEY", "nvidia/nemotron-3-ultra-550b-a55b", msgs, 0.2, json_mode=True, _post=post_seq(ok('{"a": 1}')))
b = calls[0]["body"]
expect("OpenAI-сумісний endpoint, ключ у Bearer, модель, температура, JSON mode",
       calls[0]["url"] == llm.NVIDIA_URL and calls[0]["auth"] == "Bearer KEY" and b["model"] == "nvidia/nemotron-3-ultra-550b-a55b"
       and b["temperature"] == 0.2 and b["max_tokens"] == 16384 and b["response_format"] == {"type": "json_object"} and b["messages"] == msgs)
expect("повертається текст відповіді", out == '{"a": 1}')

print("G2. Повтори і відмова від JSON mode")
calls.clear()
slept = []
out = llm.chat("nvidia", "KEY", "m", msgs, 0, _post=post_seq(Resp(429, text="rate limit"), ok("так")),
               _sleep=slept.append)
expect("429 → пауза і повтор", out == "так" and slept == [5] and len(calls) == 2)
calls.clear()
slept.clear()
try:
    llm.chat("nvidia", "KEY", "m", msgs, 0, _sleep=slept.append,
             _post=post_seq(Resp(413, text="Request too large ... rate_limit_exceeded")))
    expect("413 → помилка без повторів", False)
except llm.LLMError:
    expect("413 → помилка без пауз і повторів, хоч у тексті є rate_limit", slept == [] and len(calls) == 1)
expect("413 від Groq не повторюється, 429 повторюється",
       not llm._retryable("Error code: 413 - {'code': 'rate_limit_exceeded'}")
       and llm._retryable("Error code: 429 - {'code': 'rate_limit_exceeded'}"))
calls.clear()
out = llm.chat("nvidia", "KEY", "m", msgs, 0, json_mode=True,
               _post=post_seq(Resp(400, text="response_format is not supported"), ok("x")))
expect("400 про response_format → повтор без JSON mode",
       out == "x" and "response_format" in calls[0]["body"] and "response_format" not in calls[1]["body"])
try:
    llm.chat("nvidia", "KEY", "m", msgs, 0, _post=post_seq(Resp(403, text="API key not valid")))
    expect("403 → помилка без повторів", False)
except llm.LLMError as e:
    expect("403 → LLMError з текстом сервера, без повторів", "API key not valid" in str(e))
try:
    llm.chat("nvidia", "KEY", "m", msgs, 0, _post=post_seq(Resp(200, {"oops": 1}, text="{}")))
    expect("несподівана відповідь → LLMError", False)
except llm.LLMError:
    expect("несподівана відповідь → LLMError", True)

print("G3. Перевірки вхідних даних")
for prov, key, exc in (("openai", "K", ValueError), ("nvidia", None, llm.LLMError)):
    try:
        llm.chat(prov, key, "m", msgs, 0)
        expect(f"{prov}/{key} → {exc.__name__}", False)
    except exc:
        expect(f"{prov}/{key} → {exc.__name__}", True)

print(f"\nПідсумок: {'усе пройдено' if not FAILS else 'ПРОВАЛИ: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
