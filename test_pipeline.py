"""
Тести шляху застосунку: відповідь LLM -> extract_json -> normalize_graph -> fid.fidelity.
Запуск:  python3 test_pipeline.py  (код виходу 1 при провалах). Streamlit і Groq не потрібні.
"""
import ast
import json
import copy
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import truth_seeker_fidelity as fid  # noqa: E402
import sieve_pipeline as sp  # noqa: E402
import truth_seeker_materialize as tm  # noqa: E402
from schema_check import check, ref  # noqa: E402
from sieve_pipeline import extract_json, normalize_graph  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def near(a, b, tol=1e-6): return abs(a - b) <= tol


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

print("\nP6. Запит Red Team містить контекст і правила")
prompt = sp.attack_prompt("Кав'ярня біля DART, 300 клієнтів", reqs, nodes["n-1"], "перевір цифри")
expect("є гіпотеза, id усіх вимог, вузол і фокус",
       "Кав'ярня біля DART" in prompt and all(r["id"] in prompt for r in reqs)
       and "n-1" in prompt and "перевір цифри" in prompt)
expect("вимагає української і забороняє вигадані джерела", "українською" in prompt and "Не вигадуй" in prompt)

expect("перелічує метрики, які дозволено мутувати, і вимагає одну мутацію",
       '"p99_latency" <= (ms)' in prompt and "ОДНА" in prompt)
expect("вимагає розрахунків окремими виразами з чисел", "77 000 ÷ 30 = 2 567" in prompt)

print("\nP6a. Детермінована перевірка арифметики")
errs = sp.check_arithmetic("Дефіцит: 38 500 ÷ 60 = 1 280. Інше: 77 000 ÷ 30 = 2 567, 10 × 7 700 = 77 000, "
                           "77 000 ÷ 90 ≈ 856, 9 000 ÷ 77 000 = 0,12.")
expect("ловить 38 500 ÷ 60 = 1 280 (насправді 641.67), правильні вирази не чіпає",
       [(e["expression"], e["actual"]) for e in errs] == [("38 500 ÷ 60 = 1 280", 641.67)], str(errs))
expect("діапазони, версії і дати не вважаються виразами",
       sp.check_arithmetic("дефіцит 1 500–2 000 ккал; версія 1.2 = 3; 2026-11-28") == [])
expect("ділення на нуль не ламає перевірку", sp.check_arithmetic("5 ÷ 0 = 1") == [])
bad = sp.parse_attack('{"analysis": "Потрібно 2 + 2 = 5 годин.", "assumptions": ["300 × 30 = 9 000"], "mutation": null}',
                      nodes["n-1"])
expect("parse_attack повертає помилки арифметики з аналізу й припущень",
       [e["expression"] for e in bad["arithmetic_errors"]] == ["2 + 2 = 5"])

print("\nP7. Розбір відповіді Red Team")
node = nodes["n-1"]
a1 = sp.parse_attack('{"analysis": "Забагато.", "assumptions": ["конверсія 3% — порахувати біля входу"], '
                     '"p_attack": 0.99, "mutation": {"action": "REVISE", "quantities": ['
                     '{"metric": "p99_latency", "comparator": "<=", "value": "45ms", "unit": "мс"}, '
                     '{"metric": "cost", "comparator": "<=", "value": 1, "unit": "usd"}], '
                     '"add_conditions": ["лише без піку"]}}', node)
expect("p_attack обмежено 0.95 (LLM-оцінка T4 не може підтвердити атаку)", a1["p_attack"] == 0.95)
expect("значення мутації нормалізовано (45 ms) і чужу метрику відкинуто з попередженням",
       a1["mutation"]["quantities"] == [{"metric": "p99_latency", "comparator": "<=", "value": 45.0, "unit": "ms"}]
       and any("cost" in w for w in a1["warnings"]), str(a1))
a2 = sp.parse_attack("Просто текст без JSON", node)
expect("не JSON → текст зберігається, мутації немає, винятку немає",
       a2["analysis"] == "Просто текст без JSON" and a2["mutation"] is None and a2["warnings"])
expect("DROP розпізнано", sp.parse_attack('{"analysis": "x", "mutation": {"action": "drop"}}', node)["mutation"]
       == {"action": "DROP"})

print("\nP8. Застосування мутації")
m_new = sp.apply_mutation(node, a1["mutation"])
expect("новий вузол: нове значення, нова умова, новий node_hash, оригінал не змінено",
       m_new["quantities"][0]["value"] == 45.0 and m_new["conditions"] == ["лише без піку"]
       and m_new["node_hash"] == fid.node_hash(m_new) and node["quantities"][0]["value"] == 40.0)
same = sp.apply_mutation(node, {"action": "REVISE", "quantities": [dict(node["quantities"][0])],
                                "add_conditions": [], "remove_scope": []})
expect("мутація без змін повертає той самий вузол", same is node)
expect("DROP → None", sp.apply_mutation(node, {"action": "DROP"}) is None)

print("\nP9. Сито: мутації -> Ledger -> L9 -> Fidelity")
attacks = {"n-1": sp.parse_attack('{"analysis": "Під навантаженням p99 вища.", "p_attack": 0.6, "mutation": '
                                  '{"action": "REVISE", "quantities": [{"metric": "p99_latency", '
                                  '"comparator": "<=", "value": 80, "unit": "ms"}]}}', nodes["n-1"]),
           "n-2": sp.parse_attack('{"analysis": "Ризик є, але мутації немає.", "p_attack": 0.3, "mutation": null}',
                                  nodes["n-2"])}
run = sp.run_sieve(nodes, attacks, "2026-11-28T00:00:00Z")
expect("застосовано одну мутацію, graph_0 незмінний",
       run.applied == ["n-1"] and nodes["n-1"]["quantities"][0]["value"] == 40.0
       and run.graph_n["n-1"]["quantities"][0]["value"] == 80.0)
expect("атакований вузол: надійність = 1 − p_attack (без подвійного рахунку з q); мутація без повторної "
       "атаки не знижує ризик", near(run.p_start, 0.4 * 0.7) and near(run.p_end, 0.4 * 0.7)
       and run.unverified == ["n-1"], f"{run.p_start:.4f} → {run.p_end:.4f}")
rerun = sp.run_sieve(nodes, attacks, "2026-11-28T00:00:00Z",
                     reattacks={"n-1": sp.parse_attack('{"analysis": "80 мс реально", "p_attack": 0.2}', nodes["n-1"])})
expect("повторна атака на змінений вузол оновлює ризик: P = (1−0.2)(1−0.3)",
       near(rerun.p_end, 0.8 * 0.7) and rerun.unverified == [], f"{rerun.p_end:.4f}")
expect("Ledger цілий і валідний за схемою",
       not tm.verify_chain(run.ledger) and all(not check(r, ref("LedgerRecord")) for r in run.ledger),
       "; ".join(e for r in run.ledger for e in check(r, ref("LedgerRecord"))))
r_ok = sp.confirm(reqs, ["R2"])
res = fid.fidelity(r_ok, nodes, run.graph_n, run.ledger)
c = [x for x in res.concessions if x["requirement_id"] == "R1"]
expect("R1 (p99 ≤ 50): поступка 40 → 80 мс, WEAKENED, приписана мутації, ΔP = P_end − P_start",
       len(c) == 1 and c[0]["kind"] == "RELAXED_THRESHOLD" and c[0]["detail"]["to"] == 80
       and c[0]["caused_by"]["mutation_record_ids"] == [run.ledger[0]["record_id"]]
       and near(c[0]["delta_p"], run.p_end - run.p_start), str(c))
expect("без згоди → FAIL (MUST_WEAKENED)", res.gate["result"] == "FAIL"
       and ("MUST_WEAKENED", "R1") in [(x["rule"], x.get("requirement_id")) for x in res.gate["reasons"]])
res2 = fid.fidelity(r_ok, nodes, run.graph_n, run.ledger, approved={c[0]["concession_id"]})
expect("зі згодою на поступку і підтвердженою R2 → PASS_WITH_CONSENT", res2.gate["result"] == "PASS_WITH_CONSENT",
       str(res2.gate))
expect("confirm не змінює оригінальні вимоги", not R["R2"]["confirmed_by_user"])
drop = sp.run_sieve(nodes, {"n-2": sp.parse_attack('{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "DROP"}}',
                                                    nodes["n-2"])}, "2026-11-28T00:00:00Z")
rd = fid.fidelity(r_ok, nodes, drop.graph_n, drop.ledger)
expect("DROP вузла, що єдиний обслуговує R2 → DROPPED_REQUIREMENT, запис REMOVE_SUBTREE",
       "n-2" not in drop.graph_n and drop.ledger[0]["payload"]["mutation_type"] == "REMOVE_SUBTREE"
       and any(x["kind"] == "DROPPED_REQUIREMENT" for x in rd.concessions))

print("\nP10. Фільтр типу запиту: план чи питання")
cp = sp.classify_prompt("Чи перетнуться паралельні прямі?")
expect("запит містить текст у тегах і всі чотири типи",
       "<input>\nЧи перетнуться паралельні прямі?\n</input>" in cp and all(k in cp for k in sp.INPUT_KINDS))
q_ = sp.parse_classification('{"kind": "question", "reason": "Це питання без мети.", '
                             '"reformulation": "Хочу довести, що паралельні прямі не перетинаються."}')
expect("QUESTION розпізнано, переформулювання збережено",
       q_["kind"] == "QUESTION" and q_["reformulation"].startswith("Хочу довести") and not q_["unclassified"])
expect("для PLAN переформулювання не потрібне",
       sp.parse_classification('{"kind": "PLAN", "reason": "є мета", "reformulation": "щось"}')["reformulation"] == "")
for bad_raw in ("не JSON", '{"kind": "MAYBE"}', ""):
    r_ = sp.parse_classification(bad_raw)
    expect(f"нерозбірна відповідь {bad_raw!r} → PLAN з позначкою unclassified (аналіз не блокується)",
           r_["kind"] == "PLAN" and r_["unclassified"])
try:
    normalize_graph({"requirements": [], "nodes": [{"statement": "x"}]})
except ValueError as e:
    expect("текст помилки підказує сформулювати мету", "сформулюйте, чого хочете досягти" in str(e), str(e))
    expect("без мети → NoRequirementsError (застосунок у режимі «Автоматично» перевіряє текст як факти)",
           isinstance(e, sp.NoRequirementsError))

try:
    normalize_graph({"requirements": [{"id": "R1", "text": "Клієнтів легко знайти на DoneDeal", "priority": "MUST",
                                       "criteria": []}]}, "Клієнтів легко знайти на DoneDeal.")
    e_ = None
except ValueError as e:
    e_ = e
expect("лише вимоги без вузлів → NoNodesError (застосунок повторює запит з поясненням)",
       isinstance(e_, sp.NoNodesError) and not isinstance(e_, sp.NoRequirementsError), repr(e_))
expect("пояснення для повтору вимагає перенести твердження у nodes",
       '"nodes"' in sp.NO_NODES_RETRY and "source_quote" in sp.NO_NODES_RETRY)
first = [{"role": "system", "content": "s"}, {"role": "user", "content": "завдання"}]
again = sp.no_nodes_retry_messages(first)
expect("повторний запит: без відповіді моделі, пояснення додано до завдання, вихідний список не змінено",
       [m["role"] for m in again] == ["system", "user"] and again[1]["content"] == "завдання\n\n" + sp.NO_NODES_RETRY
       and first[1]["content"] == "завдання")

print("\nP11. Походження тверджень і звіт атаки")
rq2, nd2, _ = normalize_graph({
    "requirements": [{"id": "R1", "text": "B2 за 3 міс", "priority": "MUST", "source": "USER_STATED",
                      "source_quote": "до рівня B2 за 3 місяці",
                      "criteria": [{"metric": "duration", "comparator": "<=", "value": 3, "unit": "months"}]}],
    "nodes": [{"node_id": "n-1", "statement": "30 хвилин на день", "source": "USER_STATED",
               "source_quote": "по 30 хвилин на день",
               "quantities": [{"metric": "study_time", "comparator": ">=", "value": 30, "unit": "min/day"}],
               "serves": ["R1"], "q": 0.7},
              {"node_id": "n-2", "statement": "Записатися на інтенсивний курс", "source": "USER_STATED",
               "serves": ["R1"], "q": 0.6},
              {"node_id": "n-3", "statement": "Без поля source", "serves": ["R1"], "q": 0.5}]})
expect("твердження з цитатою — USER_STATED; без цитати чи без source — INFERRED",
       [nd2[k]["source"] for k in ("n-1", "n-2", "n-3")] == ["USER_STATED", "INFERRED", "INFERRED"]
       and nd2["n-1"]["source_quote"] == "по 30 хвилин на день" and "source_quote" not in nd2["n-2"])
expect("source не змінює node_hash (поза змістом вузла)",
       nd2["n-2"]["node_hash"] == fid.node_hash({k: v for k, v in nd2["n-2"].items() if k != "source"}))
expect("вузли з source валідні за схемою Node", all(not check(n, ref("Node")) for n in nd2.values()),
       "; ".join(e for n in nd2.values() for e in check(n, ref("Node"))))
expect("схема Node: USER_STATED без цитати відхиляється",
       bool(check({k: v for k, v in nd2["n-1"].items() if k != "source_quote"}, ref("Node"))))
pr2 = sp.attack_prompt("Хочу B2 за 3 місяці", rq2, nd2["n-2"])
expect("запит атаки каже, що твердження виведене моделлю", "виведено моделлю" in pr2)
expect("запит атаки забороняє тривіальні припущення", "3 місяці ≈ 90 днів" in sp.attack_prompt("x", rq2, nd2["n-1"]))
att = sp.parse_attack('{"analysis": "30 × 90 = 3 000 хвилин замало.", "assumptions": ["~400 годин на A2→B2"], '
                      '"p_attack": 0.8, "mutation": {"action": "REVISE", "quantities": '
                      '[{"metric": "study_time", "comparator": ">=", "value": 120, "unit": "min/day"}]}}', nd2["n-1"])
run2 = sp.run_sieve(nd2, {"n-1": att}, "2026-11-28T01:00:00Z")
rep = sp.attack_report(nd2["n-1"], att, run2)
expect("звіт містить походження, P атаки, аналіз, помилку арифметики, припущення і застосовану мутацію",
       all(x in rep for x in ("з тексту гіпотези", "80%", "## Аналіз", "«30 × 90 = 3 000» — насправді 2 700",
                              "~400 годин", "Не застосовано: у розрахунках атаки є помилки")), rep)
expect("мутацію з помилкою арифметики заблоковано", run2.applied == [] and "n-1" in run2.blocked
       and run2.graph_n["n-1"] == nd2["n-1"])
rep2 = sp.attack_report(nd2["n-2"], sp.parse_attack('{"analysis": "x", "mutation": null}', nd2["n-2"]), run2)
expect("звіт для виведеного твердження без мутації", "виведено моделлю" in rep2 and "Немає." in rep2)
expect("describe_mutation для DROP", sp.describe_mutation(nd2["n-1"], None) == "вузол відкинуто")

print("\nP12. Конфлікти: умови мутацій проти вимог, несумісні вимоги")
expect("умову з виразом розібрано", sp.parse_condition("англійська вивчається (english_learning_months > 0)")
       == [("english_learning_months", ">", 0.0)])
expect("умова без виразу — нічого не розбирається", sp.parse_condition("конкурент не знижує ціни") == [])
it = sp._interval
expect("межі інтервалів: >0 vs ==0 і <5 vs >=5 несумісні; >=0 vs ==0 і <=5 vs >=5 сумісні",
       sp._disjoint(it(">", 0), it("==", 0)) and sp._disjoint(it("<", 5), it(">=", 5))
       and not sp._disjoint(it(">=", 0), it("==", 0)) and not sp._disjoint(it("<=", 5), it(">=", 5)))
bmw = {"requirements": [
    {"id": "R1", "text": "Обійняти посаду ІТ-менеджера в Ірландії", "priority": "MUST", "source": "USER_STATED",
     "source_quote": "посаду ІТ менеджера", "criteria": []},
    {"id": "R2", "text": "За 5 років", "priority": "MUST", "source": "USER_STATED", "source_quote": "за 5 років",
     "criteria": [{"metric": "duration", "comparator": "<=", "value": 5, "unit": "years"}]},
    {"id": "R3", "text": "Без вивчення англійської", "priority": "MUST", "source": "USER_STATED",
     "source_quote": "не вивчаючи англійської",
     "criteria": [{"metric": "english_learning_months", "comparator": "==", "value": 0, "unit": "months"}]},
    {"id": "R4", "text": "Щонайменше 7 років досвіду", "priority": "SHOULD",
     "criteria": [{"metric": "duration", "comparator": ">=", "value": 7, "unit": "years"}]}],
    "nodes": [{"node_id": "n-1", "statement": "Обійняти посаду ІТ-менеджера", "source": "USER_STATED",
               "source_quote": "посаду ІТ менеджера", "serves": ["R1", "R2"], "q": 0.6,
               "quantities": [{"metric": "duration", "comparator": "<=", "value": 5, "unit": "years"}]},
              {"node_id": "n-2", "statement": "Працювати без англійської", "source": "USER_STATED",
               "source_quote": "не вивчаючи англійської", "serves": ["R3"], "q": 0.9,
               "quantities": [{"metric": "english_learning_months", "comparator": "==", "value": 0, "unit": "months"}]}]}
breq, bg0, _ = normalize_graph(bmw)
rc = sp.requirement_conflicts(breq)
expect("детерміновано: R2 (≤5 років) і R4 (≥7 років) несумісні",
       [(c["a"], c["b"], c["source"]) for c in rc] == [("R2", "R4", "CHECKED")], str(rc))
expect("запит про сумісність містить вимоги і приклад змістовного конфлікту",
       "R3" in sp.conflicts_prompt("x", breq) and "без вивчення англійської" in sp.conflicts_prompt("x", breq))
pc = sp.parse_conflicts('{"conflicts": [{"a": "R3", "b": "R1", "reason": "Посада потребує англійської."}, '
                        '{"a": "R1", "b": "R3", "reason": "дубль"}, {"a": "R1", "b": "R9"}, {"a": "R2", "b": "R2"}]}',
                        [r["id"] for r in breq])
expect("LLM-конфлікти: впорядкована пара, без дублів, неіснуючих id і пари з собою",
       pc == [{"a": "R1", "b": "R3", "source": "LLM", "reason": "Посада потребує англійської."}], str(pc))
expect("нерозбірна відповідь → порожньо", sp.parse_conflicts("ні", ["R1"]) == [])
batt = {"n-1": sp.parse_attack('{"analysis": "Без англійської посада малоймовірна.", "p_attack": 0.78, '
                               '"mutation": {"action": "REVISE", "add_conditions": '
                               '["англійська мова вивчається (english_learning_months > 0)"]}}', bg0["n-1"])}
brun = sp.run_sieve(bg0, batt, "2026-11-28T01:10:00Z")
cc = sp.condition_conflicts(breq, bg0, brun.graph_n)
expect("умова мутації суперечить R3 (english_learning_months == 0)",
       [(c["requirement_id"], c["node_id"]) for c in cc] == [("R3", "n-1")], str(cc))
breq_c = sp.confirm(breq, [])
before = fid.fidelity(breq_c, bg0, brun.graph_n, brun.ledger)
expect("без судді сито не бачить порушення R3", next(i for i in before.requirements
                                                    if i["requirement_id"] == "R3")["status"] == "PRESERVED")
jv = sp.judge_verdicts_from(cc)
after = fid.fidelity(breq_c, bg0, brun.graph_n, brun.ledger, judge_verdicts=jv)
r3 = next(i for i in after.requirements if i["requirement_id"] == "R3")
jf = [c for c in after.concessions if c["requirement_id"] == "R3" and c["kind"] == "JUDGE_FINDING"]
expect("із суддею: R3 DROPPED, поступка JUDGE_FINDING з цитатою умови, Gate FAIL",
       r3["status"] == "DROPPED" and jf and "english_learning_months > 0" in jf[0]["detail"]["quote"]
       and after.gate["result"] == "FAIL", str(after.gate))
consent = {c["concession_id"] for c in after.concessions if c["needs_user_decision"]}
ok = fid.fidelity(breq_c, bg0, brun.graph_n, brun.ledger, judge_verdicts=jv, approved=consent)
expect("погодивши всі поступки, отримуємо PASS_WITH_CONSENT", ok.gate["result"] == "PASS_WITH_CONSENT", str(ok.gate))
expect("умова без конфлікту не породжує вердикту",
       sp.condition_conflicts(breq, bg0, {**bg0, "n-1": {**bg0["n-1"], "conditions": ["english_learning_months == 0"]}})
       == [])

print("\nP13. Порядок сита: цитати, передумови, DROP, пріоритет атак")
_, qn, qw = normalize_graph({"requirements": [{"id": "R1", "text": "x", "priority": "MUST", "source": "USER_STATED",
                                               "source_quote": "за   ТРИ місяці"}],
                             "nodes": [{"node_id": "n-1", "statement": "a", "source": "USER_STATED",
                                        "source_quote": "вигадана цитата", "serves": ["R1"]}]},
                            hypothesis="Хочу B2 за три місяці")
expect("цитата перевіряється на наявність у тексті (регістр і пробіли не важать)",
       qn["n-1"]["source"] == "INFERRED" and any("вигадана" in w for w in qw), str(qw))
qr, _n, _w = normalize_graph({"requirements": [{"id": "R1", "text": "x", "priority": "MUST", "source": "USER_STATED",
                                                "source_quote": "за   ТРИ місяці"}], "nodes": [{"statement": "a"}]},
                             hypothesis="Хочу B2 за три місяці")
expect("справжня цитата лишає USER_STATED", qr[0]["source"] == "USER_STATED")
expect("лапки, розділові знаки й форма апострофа не заважають збігу",
       sp.quote_in_text("домальовувати факти", "схильність «домальовувати» факти")
       and sp.quote_in_text("дані не сходяться", "«тут дані не сходяться»")
       and sp.quote_in_text("м'ясо", "мʼясо, риба"))
expect("змінене слово — не цитата (честно ≠ чесно)",
       not sp.quote_in_text("честно сказати", "краще чесно сказати"))
dg_raw = {"requirements": [{"id": "R1", "text": "мета", "priority": "MUST"},
                           {"id": "R2", "text": "інше", "priority": "SHOULD"}],
          "nodes": [{"node_id": "n-1", "statement": "база", "serves": ["R2"], "q": 0.9},
                    {"node_id": "n-2", "statement": "надбудова", "serves": ["R1"], "q": 0.8, "requires": ["n-1", "n-9"]},
                    {"node_id": "n-3", "statement": "інше", "serves": ["R1"], "q": 0.9, "requires": ["n-2"]}]}
dreq, dg, dw = normalize_graph(dg_raw)
expect("неіснуюча передумова прибирається з попередженням", dg["n-2"]["requires"] == ["n-1"]
       and any("n-9" in w for w in dw), str(dw))
cyc = copy.deepcopy(dg_raw); cyc["nodes"][0]["requires"] = ["n-3"]
_, cg, cw = normalize_graph(cyc)
expect("цикл передумов розривається", any("циклічна" in w for w in cw), str(cw))
drun = sp.run_sieve(dg, {"n-1": sp.parse_attack('{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "DROP"}}',
                                                 dg["n-1"])}, "2026-11-28T02:00:00Z", requirements=dreq)
expect("DROP передумови: P до > 0, після = 0 (залежні вузли без опори)",
       drun.p_start > 0 and drun.p_end == 0.0, f"{drun.p_start:.3f} → {drun.p_end:.3f}")
lrun = sp.run_sieve(dg, {"n-3": sp.parse_attack('{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "DROP"}}',
                                                 dg["n-3"]), "n-2": sp.parse_attack(
    '{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "DROP"}}', dg["n-2"])},
                    "2026-11-28T02:00:00Z", requirements=dreq)
expect("DROP усіх виконавців MUST → P = 0 і вимога у lost", lrun.p_end == 0.0 and lrun.lost == ["R1"], str(lrun.lost))
red = sp.run_sieve(dg, {"n-3": sp.parse_attack('{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "DROP"}}',
                                                dg["n-3"])}, "2026-11-28T02:00:00Z", requirements=dreq)
expect("DROP зайвого вузла (MUST має інших виконавців, від нього ніхто не залежить) дозволено", red.p_end > 0)
sel, skip = sp.attack_order(dg, dreq, 2)
expect("при ліміті спершу атакуються вузли MUST, потім ті, від яких залежать інші",
       sel == ["n-2", "n-3"] and skip == ["n-1"], f"{sel} / {skip}")

print("\nP14. Обмеження користувача і питання до нього (сценарій: заклад у Дубліні за 500 €)")
HYP_B = "Хочу відкрити заклад громадського харчування в Дубліні з бюджетом до 500 євро."
breq, bg, _ = normalize_graph({
    "requirements": [
        {"id": "R1", "text": "Відкрити заклад у Дубліні", "priority": "MUST", "source": "USER_STATED",
         "source_quote": "відкрити заклад громадського харчування в Дубліні", "criteria": []},
        {"id": "R2", "text": "Бюджет до 500 €", "priority": "MUST", "source": "USER_STATED",
         "source_quote": "бюджетом до 500 євро",
         "criteria": [{"metric": "budget_euros", "comparator": "<=", "value": 500, "unit": "euros"}]}],
    "nodes": [
        {"node_id": "n-1", "statement": "Відкрити точку харчування", "source": "USER_STATED",
         "source_quote": "відкрити заклад громадського харчування", "serves": ["R1"], "q": 0.6},
        {"node_id": "n-2", "statement": "Бюджет не перевищує 500 євро", "source": "USER_STATED",
         "source_quote": "бюджетом до 500 євро", "serves": ["R2"], "q": 0.9,
         "quantities": [{"metric": "budget_euros", "comparator": "<=", "value": 500, "unit": "euros"}]}]},
    hypothesis=HYP_B)
expect("вузол, що лише повторює обмеження користувача, позначено", sp.mark_constraints(bg, breq) == ["n-2"])
mixed = {**bg, "n-3": {**bg["n-2"], "node_id": "n-3", "statement": "Відкрити точку за 500 €", "serves": ["R1", "R2"]}}
expect("вузол зі значенням бюджету, що служить і меті R1, — спосіб, а не обмеження",
       sp.mark_constraints(mixed, breq) == ["n-2"])
pb = sp.attack_prompt(HYP_B, breq, bg["n-1"])
expect("запит атаки: обмеження не змінювати, числа під умови мутації, періоди сум, питання користувачу",
       "R2: budget_euros <= 500 euros" in pb and "НЕ змінюй" in pb and "вживаного, а не нового" in pb
       and "разово, на місяць або на рік" in pb and "questions_for_user" in pb)
pa = sp.attack_prompt(HYP_B, breq, bg["n-1"], answers=[("Скільки годин на тиждень?", "20")])
expect("відповіді користувача потрапляють у запит як факти про нього",
       "Відповідь: 20" in pa and "факти про світ" in pa)
att_b = sp.parse_attack(json.dumps({
    "analysis": "Старт: 1000 + 1500 = 2500 євро.", "p_attack": 0.95,
    "questions_for_user": ["Чи маєте доступ до кухні?", "Яке обладнання вже є?", "третє зайве"],
    "mutation": {"action": "REVISE", "quantities": [{"metric": "budget_euros", "comparator": "<=", "value": 3000,
                                                     "unit": "euros"}],
                 "add_conditions": ["вживане обладнання"]}}, ensure_ascii=False), bg["n-2"])
expect("питання Red Team розібрано, не більше 2", att_b["questions"] == ["Чи маєте доступ до кухні?", "Яке обладнання вже є?"])
br = sp.run_sieve(bg, {"n-2": att_b}, "2026-11-28T03:00:00Z", requirements=breq)
q0 = br.questions[0] if br.questions else {}
expect("мутація 500 → 3000 € не застосована, а стала питанням до користувача",
       br.applied == [] and "n-2" in br.blocked and q0.get("kind") == "RELAX_CONSTRAINT"
       and "500" in q0.get("text", "") and "3000" in q0.get("text", "") and "вживане обладнання" in q0["text"], str(br.questions))
ok_run = sp.run_sieve(bg, {"n-2": att_b}, "2026-11-28T03:00:00Z", requirements=breq, allow_relax={q0["id"]})
expect("після «так» мутацію застосовано", ok_run.applied == ["n-2"] and not ok_run.questions and ok_run.relaxed == ["n-2"])
att_5k = copy.deepcopy(att_b); att_5k["mutation"]["quantities"][0]["value"] = 5000.0
r5 = sp.run_sieve(bg, {"n-2": att_5k}, "2026-11-28T03:00:00Z", requirements=breq, allow_relax={q0["id"]})
expect("згода на 3000 € не діє для іншої пропозиції (5000 €) — нове питання",
       r5.applied == [] and r5.questions and "5000" in r5.questions[0]["text"])
fres = fid.fidelity(sp.confirm(breq, []), bg, ok_run.graph_n, ok_run.ledger)
consent = sp.consent_from_answers(ok_run, fres.concessions)
fres2 = fid.fidelity(sp.confirm(breq, []), bg, ok_run.graph_n, ok_run.ledger, approved=consent)
expect("відповідь «так» = згода на поступки цієї мутації: FAIL → PASS_WITH_CONSENT",
       fres.gate["result"] == "FAIL" and consent and fres2.gate["result"] == "PASS_WITH_CONSENT",
       f"{fres.gate['result']} → {fres2.gate['result']}")
expect("без «так» згоди немає", not sp.consent_from_answers(ok_run, fres.concessions, set()))
small = sp.parse_attack('{"analysis": "x", "p_attack": 0.5, "mutation": {"action": "REVISE", "quantities": '
                        '[{"metric": "budget_euros", "comparator": "<=", "value": 450, "unit": "euros"}]}}', bg["n-2"])
expect("мутація в межах обмеження (500 → 450 €) застосовується без питань",
       sp.run_sieve(bg, {"n-2": small}, "2026-11-28T03:00:00Z", requirements=breq).applied == ["n-2"])
both = {"n-1": sp.parse_attack('{"analysis": "x", "p_attack": 0.8, "questions_for_user": ["Чи є досвід?"]}', bg["n-1"]),
        "n-2": att_b}
picked = sp.pick_questions(bg, both, breq, sp.run_sieve(bg, both, "2026-11-28T03:00:00Z", requirements=breq), limit=3)
expect("відбір питань: спершу зміна обмеження, далі особисті за впливом на P, не більше 3",
       [q["kind"] for q in picked] == ["RELAX_CONSTRAINT", "PERSONAL_FACT", "PERSONAL_FACT"]
       and picked[1]["impact"] >= picked[2]["impact"] and picked[1]["node_id"] == "n-2", str(picked))
expect("id питання стабільний", sp.question_id("n-1", "x") == sp.question_id("n-1", "x"))

print("\nP15. Контекст і «неважливе ≠ хибне» (сценарій: сестра живе в Іспанії)")
creq, cg, _ = normalize_graph({
    "requirements": [{"id": "R1", "text": "Отримувати прибуток із закладу", "priority": "MUST"}],
    "nodes": [{"node_id": "n-1", "statement": "Відкрити кав'ярню", "serves": ["R1"], "q": 0.6},
              {"node_id": "n-2", "statement": "Знайти приміщення", "serves": [], "q": 0.7},
              {"node_id": "n-6", "statement": "Сестра з чоловіком живуть в Іспанії на островах", "serves": [],
               "q": 0.9}]})
cg["n-1"]["requires"] = ["n-2"]
expect("план = вузли, що служать вимогам, і їхні передумови; решта — контекст",
       sp.plan_nodes(cg) == {"n-1", "n-2"} and sp.context_nodes(cg) == ["n-6"])
expect("контекст не атакується", "n-6" not in sum(sp.attack_order(cg, creq, 10), []))
p_plan = sp.p_success(cg, {})
expect("контекст не знижує P(успіх): P = q(n-1)·q(n-2)", near(p_plan, 0.6 * 0.7), f"{p_plan:.3f}")
cg_bad = {**cg, "n-6": {**cg["n-6"], "serves": ["R1"]}}
cg_bad["n-6"]["node_hash"] = fid.node_hash(cg_bad["n-6"])
irr = sp.parse_attack('{"analysis": "Не впливає на прибуток.", "relevance": "none", "p_attack": 0.95, '
                      '"questions_for_user": ["Чи залучаєте ресурси сестри?"], "mutation": {"action": "DROP"}}', cg_bad["n-6"])
expect("«не впливає» для вузла з serves відхилено: не перевірено, без p_attack і мутації",
       irr["relevance"] == "DIRECT" and bool(irr["relevance_conflict"]) and irr["p_attack"] is None
       and irr["mutation"] is None and any("не перевірено" in w for w in irr["warnings"]), str(irr["warnings"]))
r_irr = sp.run_sieve(cg_bad, {"n-6": irr}, "2026-11-28T04:00:00Z", requirements=creq)
expect("суперечлива відповідь не множить P на 0.05 і не відкидає вузол: P до = P після",
       near(r_irr.p_start, r_irr.p_end) and r_irr.applied == [] and "n-6" in r_irr.graph_n)
expect("питань із суперечливої атаки не ставимо", sp.pick_questions(cg_bad, {"n-6": irr}, creq, r_irr) == [])
rep_bad = sp.attack_report(cg_bad["n-6"], irr, r_irr)
expect("звіт: «Не перевірено» з апріорним q, без «не впливає» і без 95%",
       "Не перевірено" in rep_bad and "q = 0.9" in rep_bad
       and "на вимоги плану не впливає" not in rep_bad and "95%" not in rep_bad, rep_bad[:300])

# справжній контекст (ні serves, ні залежних вузлів, роль не PREMISE): «не впливає» приймається
ctx = sp.parse_attack('{"analysis": "Не впливає на прибуток.", "relevance": "NONE", "node_role": "OBSTACLE"}',
                      cg["n-6"], linked=sp.requirement_links(cg, "n-6"))
expect("контекст: relevance NONE приймається без попереджень",
       ctx["relevance"] == "NONE" and not ctx["relevance_conflict"] and ctx["warnings"] == [], str(ctx["warnings"]))
rep_ctx = sp.attack_report(cg["n-6"], ctx, sp.run_sieve(cg, {"n-6": ctx}, "2026-11-28T04:00:00Z", requirements=creq))
expect("звіт контексту: «не впливає», у P(успіх) не входить",
       "на вимоги плану не впливає" in rep_ctx and "у P(успіх) не входить" in rep_ctx, rep_ctx[:300])

print("\nP15b. «Не впливає» для опори плану (регресія redteam_n-1: фото стану й облік застав)")
r1req, g1, _ = normalize_graph({
    "requirements": [{"id": "R1", "text": "Прокат без збитків від спорів з клієнтами", "priority": "MUST"}],
    "nodes": [{"node_id": "n-1", "statement": "Фото стану при видачі й поверненні та облік застав "
               "окупаються з першого спору.", "serves": [], "q": 0.6,
               "quantities": [{"metric": "break_even_disputes", "comparator": "==", "value": 1,
                               "unit": "disputes"}]},
              {"node_id": "n-2", "statement": "Спори з клієнтами вирішуються на нашу користь", "serves": ["R1"],
               "q": 0.7, "requires": ["n-1"]}]})
expect("requirement_links: n-1 впливає на R1 через n-2", sp.requirement_links(g1, "n-1") == {"R1": ["n-2"]},
       str(sp.requirement_links(g1, "n-1")))
pr1 = sp.attack_prompt("x", r1req, g1["n-1"], graph=g1)
expect("запит атаки показує зв'язок через залежний вузол і забороняє NONE для опори",
       "R1 (через n-2)" in pr1 and '"node_role": "PREMISE"' in pr1 and "лише \"DIRECT\"" in pr1, pr1[-1200:-900])
raw_n1 = ('{"analysis": "Твердження не впливає на виконання жодної з вимог плану, тому згідно з правилом 10 '
          'воно не підлягає атаці.", "relevance": "NONE", "node_role": "PREMISE", "claim_holds": "UNCLEAR", '
          '"p_attack": null, "mutation": null}')
a_n1 = sp.parse_attack(raw_n1, g1["n-1"], ["R1"], sp.requirement_links(g1, "n-1"))
expect("n-1: «не впливає» відхилено — і через граф, і через роль «опора плану»",
       a_n1["relevance"] == "DIRECT" and "передумова для R1 через n-2" in a_n1["relevance_conflict"]
       and "опора плану" in a_n1["relevance_conflict"], a_n1["relevance_conflict"])
run_n1 = sp.run_sieve(g1, {"n-1": a_n1}, "2026-12-01T22:00:00Z", requirements=r1req)
expect("n-1: у P(успіх) лишається апріорне q (0.6 × 0.7), вузол не викинуто",
       near(run_n1.p_start, 0.6 * 0.7) and "n-1" in run_n1.graph_n, f"{run_n1.p_start:.3f}")
rep_n1 = sp.attack_report(g1["n-1"], a_n1, run_n1)
expect("n-1: звіт каже «Не перевірено … q = 0.6», а не «у P(успіх) не враховано»",
       "Не перевірено" in rep_n1 and "q = 0.6" in rep_n1 and "не враховано" not in rep_n1, rep_n1[:400])
solo = sp.parse_attack('{"analysis": "x", "relevance": "NONE", "node_role": "PREMISE"}', {"node_id": "n-9"})
expect("роль PREMISE сама по собі не дає прийняти «не впливає» (граф без serves)",
       solo["relevance"] == "DIRECT" and "опора плану" in solo["relevance_conflict"])
pr = sp.attack_prompt("x", creq, cg["n-1"])
expect("правила: власне життя — факт, неважливе ≠ хибне, ризики лише з тексту",
       "про власне життя" in pr and "Неважливе — не те саме, що хибне" in pr and "розпорошення уваги" in pr
       and '"relevance"' in pr)
expect("якщо serves ніде не заповнено — ціль усі вузли (P не стає 1)",
       sp.plan_nodes({k: {**v, "serves": []} for k, v in cg.items()}) == set(cg))

print("\nP16. Стратегічна умова — питання, а не застосована зміна (сценарій: фотопослуги дружини)")
sreq, sg, _ = normalize_graph({
    "requirements": [{"id": "R1", "text": "Прибуток > 0", "priority": "MUST",
                      "criteria": [{"metric": "profit", "comparator": ">", "value": 0, "unit": "euros"}]}],
    "nodes": [{"node_id": "n-7", "statement": "Організувати діяльність в Ірландії", "serves": ["R1"], "q": 0.5}]})
photo = sp.parse_attack(json.dumps({"analysis": "За 500 € реально лише на наявному обладнанні.", "p_attack": 0.65,
    "mutation": {"action": "REVISE", "choice": True,
                 "add_conditions": ["sole trader на базі фотопослуг дружини з наявним обладнанням"]}},
    ensure_ascii=False), sg["n-7"])
expect("прапорець choice розібрано", photo["mutation"]["choice"] is True)
sr = sp.run_sieve(sg, {"n-7": photo}, "2026-11-28T05:00:00Z", requirements=sreq)
sq = sr.questions[0] if sr.questions else {}
expect("умова, що обирає спосіб, не застосована — стала питанням STRATEGY_CHOICE",
       sr.applied == [] and sq.get("kind") == "STRATEGY_CHOICE" and "фотопослуг дружини" in sq.get("text", "")
       and "обирає за вас" in sr.blocked.get("n-7", ""), str(sr.questions))
expect("до відповіді ризик лишається відкритим: P до = P після", near(sr.p_start, sr.p_end))
sr_ok = sp.run_sieve(sg, {"n-7": photo}, "2026-11-28T05:00:00Z", requirements=sreq, allow_relax={sq["id"]})
sfid = fid.fidelity(sp.confirm(sreq, ["R1"]), sg, sr_ok.graph_n, sr_ok.ledger)
expect("«Так» — умову застосовано, поступку ADDED_CONDITION погоджено відповіддю",
       sr_ok.applied == ["n-7"] and sr_ok.relaxed == ["n-7"]
       and any(c["kind"] == "ADDED_CONDITION" and c["concession_id"] in sp.consent_from_answers(sr_ok, sfid.concessions)
               for c in sfid.concessions), str([c["kind"] for c in sfid.concessions]))
tech = sp.parse_attack('{"analysis": "x", "p_attack": 0.4, "mutation": {"action": "REVISE", "choice": false, '
                       '"add_conditions": ["лише в будні"]}}', sg["n-7"])
expect("технічна умова (choice false) застосовується як раніше",
       sp.run_sieve(sg, {"n-7": tech}, "2026-11-28T05:00:00Z", requirements=sreq).applied == ["n-7"])
expect("без умов choice нічого не блокує",
       sp.run_sieve(sg, {"n-7": sp.parse_attack('{"analysis": "x", "p_attack": 0.4, "mutation": {"action": "DROP", '
                                                '"choice": true}}', sg["n-7"])}, "2026-11-28T05:00:00Z").applied == ["n-7"])
pr16 = sp.attack_prompt("x", sreq, sg["n-7"])
expect("правило: стратегію обирає користувач; без «гарантовано» без розрахунку",
       "не твоя роль" in pr16 and '"choice": true' in pr16 and "«гарантовано»" in pr16)

print("\nP17. Звіт атаки n-3 (бухгалтери бояться): узгодженість, факти, вимога, альтернативи")
fear = {"node_id": "n-3", "source": "USER_STATED", "kind": "CLAIM", "statement": "Бухгалтери бояться пробувати",
        "quantities": [{"metric": "accountant_fear", "comparator": ">", "value": 0.0, "unit": "level"}],
        "serves": ["R3"], "q": 0.5, "scope": [], "conditions": [], "requires": []}
fear["node_hash"] = fid.node_hash(fear)
pr17 = sp.attack_prompt("x", [{"id": "R3", "priority": "MUST", "text": "без страху", "criteria": []}], fear)
expect("запит просить node_role, claim_holds, facts з basis, requirement_issue і alternatives",
       all(k in pr17 for k in ('"node_role"', '"claim_holds"', '"basis"', '"requirement_issue"', '"alternatives"')))
expect("p_attack у запиті — ризик для плану, без суперечливого «ймовірність, що твердження хибне»",
       "ризик, що план через цей вузол не спрацює" in pr17 and "що твердження в нинішньому вигляді хибне" not in pr17)

ok17 = sp.parse_attack('{"analysis": "Страх реальний.", "node_role": "OBSTACLE", "claim_holds": "TRUE", '
                       '"p_attack": 0.85, "mutation": null}', fear, ["R3"])
expect("перешкода правдива + високий ризик (як у n-3) — узгоджено", ok17["stance_conflict"] == "", str(ok17))
bad17 = sp.parse_attack('{"analysis": "Страх реальний.", "node_role": "PREMISE", "claim_holds": "TRUE", '
                        '"p_attack": 0.85, "mutation": {"action": "DROP"}}', fear, ["R3"])
expect("опора правдива + ризик 85% — суперечність з поясненням і попередженням",
       "низьким" in bad17["stance_conflict"] and "85%" in bad17["stance_conflict"]
       and bad17["stance_conflict"] in bad17["warnings"])
expect("UNCLEAR і зона 0.4–0.6 не вважаються суперечністю",
       sp.stance_conflict("PREMISE", "UNCLEAR", 0.9) == "" and sp.stance_conflict("PREMISE", "TRUE", 0.55) == "")
run17 = sp.run_sieve({"n-3": fear}, {"n-3": bad17}, "2026-11-28T20:00:00Z")
expect("мутацію з неузгодженої атаки заблоковано", run17.applied == [] and "n-3" in run17.blocked
       and "суперечить" in run17.blocked["n-3"])

full = sp.parse_attack(json.dumps({
    "analysis": "Страх реальний.", "node_role": "OBSTACLE", "claim_holds": "TRUE", "p_attack": 0.8,
    "facts": [{"text": "Обов'язок вести облік — на платникові податків",
               "basis": "Taxes Consolidation Act 1997, s.886"},
              {"text": "Бухгалтер ризикує ліцензією через помилки клієнта", "basis": ""},
              "PI-страхування дорожче 500 €"],
    "assumptions": ["причина страху — відповідальність, а не дані — опитати 5 бухгалтерів"],
    "requirement_issue": {"requirement_id": "R3", "issue": "«страх == 0» недосяжний; краще ≥ 2 з 5 згодні на пілот"},
    "alternatives": ["інструмент внутрішнього контролю власника, без ролі бухгалтера-верифікатора"],
    "mutation": None}, ensure_ascii=False), fear, ["R3"])
expect("факт із basis лишається фактом, два без basis — у припущеннях з позначкою",
       [f["basis"] for f in full["facts"]] == ["Taxes Consolidation Act 1997, s.886"]
       and len(full["assumptions"]) == 3 and sum("джерела немає" in x for x in full["assumptions"]) == 2
       and any("перенесено в припущення: 2" in w for w in full["warnings"]), str(full))
expect("зауваження до вимоги і альтернативи розібрано",
       full["requirement_issue"]["requirement_id"] == "R3" and len(full["alternatives"]) == 1)
expect("зауваження до неіснуючої вимоги відкинуто з попередженням",
       sp.parse_attack('{"analysis": "x", "requirement_issue": {"requirement_id": "R9", "issue": "y"}}',
                       fear, ["R3"])["requirement_issue"] is None)
rep17 = sp.attack_report(fear, full, sp.run_sieve({"n-3": fear}, {"n-3": full}, "2026-11-28T20:00:00Z"))
expect("звіт: ризик для плану, роль, факти з джерелом, зауваження до R3, інші способи",
       all(x in rep17 for x in ("Ризик для плану через цей вузол", "перешкода", "правдиве",
                                "## Факти, на які спирається аналіз", "s.886", "## Зауваження до вимоги R3",
                                "## Інші способи (рішення за вами)"))
       and "що твердження хибне" not in rep17, rep17)
rep17b = sp.attack_report(fear, bad17, run17)
expect("звіт показує неузгодженість", "**⚠️ Неузгоджено:**" in rep17b)
old17 = sp.parse_attack('{"analysis": "x", "p_attack": 0.5}', fear)
expect("стара відповідь без нових полів розбирається як раніше",
       old17["p_attack"] == 0.5 and old17["node_role"] is None and old17["facts"] == []
       and old17["stance_conflict"] == "")

_, _, w17 = normalize_graph({"requirements": [{"id": "R3", "text": "без страху", "priority": "MUST",
                                               "criteria": [{"metric": "accountant_fear", "comparator": "==",
                                                             "value": 0, "unit": "level"}]}],
                             "nodes": [{"node_id": "n-1", "statement": "x", "serves": ["R3"]}]})
expect("критерій у «level» позначено як невимірюваний", any("неможливо виміряти" in w for w in w17), str(w17))

print("\nP18. Мутація перешкоди (n-3: знайомі не беруть участі) і текст попереджень")
testers = {"node_id": "n-3", "source": "USER_STATED", "kind": "CLAIM",
           "statement": "Мої знайомі не наважуються на випробування",
           "quantities": [{"metric": "tester_participation", "comparator": "==", "value": 0.0, "unit": "people"}],
           "serves": ["R2"], "q": 0.5, "scope": [], "conditions": [], "requires": []}
testers["node_hash"] = fid.node_hash(testers)
pr18 = sp.attack_prompt("x", [{"id": "R2", "priority": "MUST", "text": "відгук", "criteria": []}], testers)
expect("запит: для правдивої перешкоди mutation null; в analysis — лише те, що є у facts/assumptions",
       "Для OBSTACLE + TRUE став \"mutation\": null" in pr18 and "В \"analysis\" не вводь тверджень про світ" in pr18)

mut18 = {"action": "REVISE", "choice": True,
         "quantities": [{"metric": "tester_participation", "comparator": ">=", "value": 5, "unit": "people"}]}
obst = sp.parse_attack(json.dumps({"analysis": "x", "node_role": "OBSTACLE", "claim_holds": "TRUE",
                                   "p_attack": 0.75, "mutation": mut18}), testers, ["R2"])
expect("правдиву перешкоду мутація не змінює, попередження пояснює чому",
       obst["mutation"] is None and any("перешкоду не можна змінити" in w for w in obst["warnings"]), str(obst))
expect("старого попередження без числа більше немає", not any(">= people" in w for w in obst["warnings"]))

prem = sp.parse_attack(json.dumps({"analysis": "x", "node_role": "PREMISE", "claim_holds": "FALSE",
                                   "p_attack": 0.75, "mutation": mut18}), testers, ["R2"])
expect("для опори інший знак порівняння пропущено з числом і поясненням",
       prem["mutation"]["quantities"] == []
       and any("«tester_participation >= 5 people»" in w and "«tester_participation == 0 people»" in w
               and "знак порівняння" in w for w in prem["warnings"]), str(prem["warnings"]))
nometric = sp.parse_attack(json.dumps({"analysis": "x", "p_attack": 0.5, "mutation": {
    "action": "REVISE", "quantities": [{"metric": "budget_eur", "comparator": "<=", "value": 300, "unit": "EUR"}]}}),
    testers, ["R2"])
expect("невідома метрика — попередження з числом",
       any("«budget_eur <= 300 eur»" in w and "такої метрики у вузлі немає" in w for w in nometric["warnings"]),
       str(nometric["warnings"]))
fls = sp.parse_attack(json.dumps({"analysis": "x", "node_role": "OBSTACLE", "claim_holds": "FALSE",
                                  "p_attack": 0.2, "mutation": {"action": "DROP"}}), testers, ["R2"])
expect("хибну перешкоду можна прибрати мутацією", fls["mutation"] == {"action": "DROP"})

print(f"\nПідсумок: {'усе пройдено' if not FAILS else 'ПРОВАЛИ: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
