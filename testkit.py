"""Спільні підставні відповіді для тестів engine, app і run: модель, пошук, сторінка (без мережі)."""
import json
from datetime import datetime, timezone

NOW = lambda: datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)  # noqa: E731
TEXT = "Ейфелеву вежу збудували у 1889 році."
QUOTE = "The Eiffel Tower was completed in 1889 for the World's Fair in Paris"
DOMAINS = ("a.com", "b.org", "c.net")


def fake_chat(provider, key, model, messages, temperature, json_mode=False, retries=3):
    sysmsg = messages[0]["content"]
    if "аналітик тверджень" in sysmsg:
        return json.dumps({"claims": [{"claim_id": "c-1", "statement": "Ейфелеву вежу збудували у 1889 році",
                                       "kind": "FACT", "source_quote": "Ейфелеву вежу збудували у 1889 році",
                                       "search_query": "Eiffel Tower built 1889"}]}, ensure_ascii=False)
    if "класифікатор" in sysmsg:
        return json.dumps({"kind": "FACT_CLAIM", "reason": "тест"})
    if "генератор структур" in sysmsg:
        return json.dumps({
            "requirements": [{"id": "R1", "text": "p99 < 50 мс", "priority": "MUST", "source": "USER_STATED",
                              "source_quote": "p99<50ms",
                              "criteria": [{"metric": "p99_latency", "comparator": "<=", "value": 50, "unit": "ms"}]}],
            "nodes": [{"node_id": "n-1", "statement": "Redis тримає p99 40 мс", "kind": "CLAIM", "serves": ["R1"],
                       "quantities": [{"metric": "p99_latency", "comparator": "<=", "value": 40, "unit": "ms"}],
                       "q": 0.8, "source": "INFERRED"}]}, ensure_ascii=False)
    if "аналітик вимог" in sysmsg:
        return json.dumps({"conflicts": []})
    if "Red Team" in sysmsg:
        return json.dumps({"analysis": "Реалістично.", "p_attack": 0.3, "mutation": None, "node_role": "SUPPORT",
                           "claim_holds": "TRUE", "relevance": "DIRECT"}, ensure_ascii=False)
    raise AssertionError("несподіваний виклик моделі: " + sysmsg[:40])


SEARCH_RESP = {"steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps({"sources": [
    {"url": f"https://{d}/p", "title": d, "quote": QUOTE, "stance": "SUPPORTS"} for d in DOMAINS]}),
    "annotations": [{"type": "url_citation", "url": f"https://{d}/p", "title": d} for d in DOMAINS]}]}]}
PAGE = f"<html><body><p>{QUOTE}.</p></body></html>"
MODELS = {k: ("groq", "m") for k in ("build", "attack", "verify")}
