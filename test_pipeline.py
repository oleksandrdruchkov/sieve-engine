"""
Тести шляху застосунку: відповідь LLM -> extract_json -> normalize_graph -> fid.fidelity.
Запуск:  python3 test_pipeline.py  (код виходу 1 при провалах). Streamlit і Groq не потрібні.
"""
import ast
import copy
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import truth_seeker_fidelity as fid  # noqa: E402
from sieve_pipeline import extract_json, normalize_graph  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


# Типова «брудна» відповідь моделі: текст навколо, огорожа, <think>, рядкові числа,
# компаратор ≤, одиниці українською, priority малими літерами, вузол без node_id.
RAW = """<think>розбираю</think>Ось результат:
```json
{"requirements": [
  {"id": "R1", "text": "p99 < 50 мс", "priority": "must", "source": "USER_STATED", "source_quote": "p99<50ms",
   "criteria": [{"metric": "p99_latency", "comparator": "<=", "value": "50", "unit": "мс"}]},
  {"id": "R2", "text": "Бюджет до $400/міс", "priority": "MUST",
   "criteria": [{"metric": "cost", "comparator": "≤", "value": "$400", "unit": "$/міс"}]},
  {"id": "R3", "text": "Висока доступність", "priority": "SHOULD", "criteria": []}],
 "nodes": [
  {"node_id": "n-1", "statement": "Redis тримає p99 40 мс",
   "quantities": [{"metric": "p99_latency", "comparator": "<=", "value": "40ms", "unit": "ms"}],
   "serves": ["R1"], "q": 0.8},
  {"statement": "Інфраструктура коштує 380 доларів",
   "quantities": [{"metric": "cost", "comparator": "<=", "value": 380, "unit": "usd/month"},
                  {"metric": "risk", "comparator": "<=", "value": "високий", "unit": ""}],
   "serves": ["R2", "R3", "R9"], "q": "1.7"}]}
```
Сподіваюся, допоможе!"""

print("P1. Розбір відповіді LLM")
data = extract_json(RAW)
expect("JSON знайдено попри <think>, огорожу і текст навколо", set(data) == {"requirements", "nodes"})
expect("немає JSON → зрозуміла помилка ValueError", raises(lambda: extract_json("вибачте, не можу"), ValueError))

print("\nP2. Нормалізація під формат fid")
reqs, nodes, warns = normalize_graph(data)
R = {r["id"]: r for r in reqs}
expect("priority 'must' → 'MUST'", R["R1"]["priority"] == "MUST")
expect("кожна вимога має source і confirmed_by_user (без них fid падає з KeyError)",
       all("source" in r and "confirmed_by_user" in r for r in reqs))
expect("USER_STATED з цитатою лишається USER_STATED", R["R1"]["source"] == "USER_STATED"
       and R["R1"]["source_quote"] == "p99<50ms")
bare = normalize_graph({"requirements": [{"id": "R1", "text": "x", "priority": "MUST", "source": "USER_STATED"}],
                        "nodes": [{"statement": "y", "serves": ["R1"]}]})[0][0]
expect("USER_STATED без цитати → INFERRED", bare["source"] == "INFERRED" and "source_quote" not in bare)
expect("'$400' → 400.0, '≤' → '<=', '$/міс' → 'usd/month'",
       R["R2"]["criteria"][0] == {"metric": "cost", "comparator": "<=", "value": 400.0, "unit": "usd/month"})
expect("'мс' зведено до 'ms' (fid зіставляє одиниці буквально)", R["R1"]["criteria"][0]["unit"] == "ms")
expect("вузол без node_id отримав n-2", "n-2" in nodes)
expect("неіснуюча вимога R9 прибрана з serves", nodes["n-2"]["serves"] == ["R2", "R3"])
expect("q обмежено діапазоном [0.1, 1.0]", nodes["n-2"]["q"] == 1.0)
expect("нечислова характеристика пропущена з попередженням",
       len(nodes["n-2"]["quantities"]) == 1 and any("високий" in w for w in warns), "; ".join(warns))
expect("node_hash відповідає правилу fid", all(n["node_hash"] == fid.node_hash(n) for n in nodes.values()))
expect("порожній граф → ValueError", raises(lambda: normalize_graph({"requirements": [], "nodes": []}), ValueError))
expect("список замість об'єкта → ValueError", raises(lambda: normalize_graph([]), ValueError))

print("\nP3. Нормалізований граф проходить fid.fidelity")
res = fid.fidelity(reqs, nodes, copy.deepcopy(nodes), [], approved=set())
st = {i["requirement_id"]: i["status"] for i in res.requirements}
expect("усі вимоги PRESERVED", st == {"R1": "PRESERVED", "R2": "PRESERVED", "R3": "PRESERVED"}, str(st))
expect("виведена моделлю MUST (R2) не підтверджена → NEEDS_REVIEW, а не фальшивий PASS",
       res.gate["result"] == "NEEDS_REVIEW"
       and [(x["rule"], x.get("requirement_id")) for x in res.gate["reasons"]] == [("UNCONFIRMED_MUST", "R2")],
       str(res.gate))

print("\nP4. Глибока копія graph_n: мутація не зачіпає graph_0")
g0 = nodes
gn = copy.deepcopy(g0)
gn["n-1"]["quantities"][0]["value"] = 80.0
gn["n-1"]["node_hash"] = fid.node_hash(gn["n-1"])
expect("graph_0 лишився незмінним", g0["n-1"]["quantities"][0]["value"] == 40.0)
r2 = fid.fidelity(reqs, g0, gn, [])
c = [x for x in r2.concessions if x["requirement_id"] == "R1"]
expect("послаблення 40 → 80 мс помічене як поступка, R1 WEAKENED, gate FAIL",
       c and c[0]["kind"] == "RELAXED_THRESHOLD"
       and next(i for i in r2.requirements if i["requirement_id"] == "R1")["status"] == "WEAKENED"
       and r2.gate["result"] == "FAIL")

print("\nP5. app.py викликає fid.fidelity з правильними аргументами")
tree = ast.parse(open(os.path.join(HERE, "app.py"), encoding="utf-8").read())
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
         and n.func.attr == "fidelity" and getattr(n.func.value, "id", "") == "fid"]
params = inspect.signature(fid.fidelity).parameters
bad = [k.arg for c in calls for k in c.keywords if k.arg not in params]
expect("виклик знайдено і всі keyword-аргументи існують у сигнатурі", bool(calls) and not bad, str(bad))

print(f"\nПідсумок: {'усе пройдено' if not FAILS else 'ПРОВАЛИ: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
