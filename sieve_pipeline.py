"""
Чисті функції застосунку Sieve (без Streamlit і без мережі), щоб їх можна було тестувати.

    extract_json(raw_text)   -> dict   : JSON-об'єкт з відповіді LLM (<think>, огорожі, текст навколо)
    normalize_graph(data)    -> (requirements, nodes, warnings) у форматі truth_seeker_fidelity
"""
import json
import re

import truth_seeker_fidelity as fid


def extract_json(raw_text: str):
    """Дістає JSON-об'єкт з відповіді LLM: прибирає <think>, огорожі, текст до/після."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"У відповіді моделі немає JSON-об'єкта. Початок відповіді: {text[:300]!r}")
    return json.loads(text[start:end + 1])


def to_number(v):
    """'50ms' -> 50.0, '400' -> 400.0, 'високий' -> None."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:[.,]\d+)?", v)
        if m:
            return float(m.group(0).replace(",", "."))
    return None


COMPARATORS = {"<": "<", "<=": "<=", "≤": "<=", ">": ">", ">=": ">=", "≥": ">=", "=": "==", "==": "=="}


# fid порівнює вузол із критерієм лише при ТОЧНОМУ збігу metric, comparator і unit
UNITS = {"мс": "ms", "мілісекунд": "ms", "с": "s", "сек": "s", "$": "usd", "дол": "usd",
         "доларів": "usd", "$/міс": "usd/month", "usd/міс": "usd/month", "днів": "days",
         "дні": "days", "дн": "days", "%": "percent", "відсотків": "percent"}


def normalize_quantities(items, warnings, where):
    out = []
    for q in items or []:
        if not isinstance(q, dict):
            warnings.append(f"{where}: пропущено некоректну характеристику {q!r}")
            continue
        num = to_number(q.get("value"))
        if num is None:
            warnings.append(f"{where}: нечислове значення {q.get('value')!r} для «{q.get('metric')}» — пропущено")
            continue
        out.append({
            "metric": str(q.get("metric", "")).strip().lower(),
            "comparator": COMPARATORS.get(str(q.get("comparator", "")).strip(), "=="),
            "value": num,
            "unit": UNITS.get(str(q.get("unit", "") or "").strip().lower(),
                              str(q.get("unit", "") or "").strip().lower()),
        })
    return out


def normalize_graph(data: dict):
    """Перевіряє і вирівнює структуру, яку повернула модель, перш ніж віддати її в fid."""
    warnings = []
    if not isinstance(data, dict):
        raise ValueError("Модель повернула не JSON-об'єкт, а щось інше (наприклад, список).")

    reqs = []
    for i, r in enumerate(data.get("requirements") or [], 1):
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or f"R{i}")
        prio = str(r.get("priority", "SHOULD")).upper()
        src = str(r.get("source", "INFERRED")).upper()
        quote = str(r.get("source_quote", "") or "").strip()
        if src != "USER_STATED" or not quote:
            src = "INFERRED"  # «сказав користувач» без дослівної цитати не приймаємо
        item = {
            "id": rid,
            "source": src,
            # виведену моделлю MUST-вимогу користувач ще не підтвердив -> Gate дасть NEEDS_REVIEW
            "confirmed_by_user": False,
            "text": str(r.get("text", "")).strip(),
            "priority": prio if prio in ("MUST", "SHOULD") else "SHOULD",
            "criteria": normalize_quantities(r.get("criteria"), warnings, rid),
        }
        if src == "USER_STATED":
            item["source_quote"] = quote
        reqs.append(item)
    req_ids = {r["id"] for r in reqs}

    nodes = {}
    for i, n in enumerate(data.get("nodes") or [], 1):
        if not isinstance(n, dict) or not str(n.get("statement", "")).strip():
            warnings.append(f"Вузол №{i} без твердження — пропущено")
            continue
        nid = str(n.get("node_id") or f"n-{i}")
        if nid in nodes:
            nid = f"{nid}-dup{i}"
        try:
            q = min(1.0, max(0.1, float(n.get("q", 0.5))))
        except (TypeError, ValueError):
            q = 0.5
        serves = [s for s in (n.get("serves") or []) if s in req_ids]
        node = {
            "node_id": nid,
            "kind": "CLAIM",
            "statement": str(n["statement"]).strip(),
            "quantities": normalize_quantities(n.get("quantities"), warnings, nid),
            "serves": serves,
            "q": q,
            "scope": n.get("scope") or [],
            "conditions": n.get("conditions") or [],
            "requires": n.get("requires") or [],
        }
        node["node_hash"] = fid.node_hash(node)
        nodes[nid] = node

    if not reqs:
        raise ValueError("Модель не виділила жодної вимоги (requirements порожній).")
    if not nodes:
        raise ValueError("Модель не виділила жодного вузла (nodes порожній).")
    return reqs, nodes, warnings
