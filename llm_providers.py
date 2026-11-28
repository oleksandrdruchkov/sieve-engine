"""
Виклик LLM різних постачальників з однаковим інтерфейсом (без Streamlit).

    chat(provider, api_key, model, messages, temperature, json_mode=False, retries=3) -> str

provider: "groq" (SDK groq) або "gemini" (OpenAI-сумісний REST Gemini API через requests).
Друга модель потрібна, щоб Red Team і перевірка змінених тверджень не були тією самою моделлю,
що будувала граф: помилки однієї моделі корельовані й самі себе підтверджують.
"""
import time

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
PROVIDERS = ("groq", "gemini")


class LLMError(RuntimeError):
    pass


def _retryable(msg: str) -> bool:
    m = msg.lower()
    return "429" in m or "rate" in m or "503" in m or "overloaded" in m or "unavailable" in m


def _json_unsupported(msg: str) -> bool:
    m = msg.lower()
    return "400" in m and ("response_format" in m or "json" in m)


def _groq(api_key, model, messages, temperature, json_mode):
    from groq import Groq
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return Groq(api_key=api_key).chat.completions.create(**kwargs).choices[0].message.content


def _gemini(api_key, model, messages, temperature, json_mode, post=None):
    import requests
    post = post or requests.post
    body = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = post(GEMINI_URL, json=body, timeout=120,
             headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    if r.status_code != 200:
        raise LLMError(f"Gemini {r.status_code}: {r.text[:500]}")
    try:
        return r.json()["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, ValueError) as e:
        raise LLMError(f"Gemini: несподівана відповідь ({type(e).__name__}): {r.text[:300]}")


def chat(provider, api_key, model, messages, temperature, json_mode=False, retries=3, _post=None, _sleep=time.sleep):
    if provider not in PROVIDERS:
        raise ValueError(f"Невідомий постачальник LLM: {provider}")
    if not api_key:
        raise LLMError(f"Немає ключа API для {provider}")
    for attempt in range(retries):
        try:
            if provider == "groq":
                return _groq(api_key, model, messages, temperature, json_mode)
            return _gemini(api_key, model, messages, temperature, json_mode, post=_post)
        except Exception as e:
            msg = str(e)
            if attempt < retries - 1 and _retryable(msg):
                _sleep(5 * (attempt + 1))      # ліміт запитів на хвилину
                continue
            if attempt < retries - 1 and json_mode and _json_unsupported(msg):
                json_mode = False              # модель не підтримує JSON mode
                continue
            raise
