"""
Тести гілки фактів без мережі: розбір тверджень, джерела з пошуку, перевірка цитат, вердикт L9.
Запуск:  python3 test_fact_route.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fact_route as fr  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


TEXT = ("Оця схильність мовних моделей іноді «домальовувати» факти або згладжувати кути. "
        "Моделі мають чесно сказати «я не знаю». Ейфелеву вежу збудували у 1889 році.")

print("F1. Розбір на твердження")
raw = json.dumps({"claims": [
    {"claim_id": "c-1", "statement": "Мовні моделі іноді вигадують факти", "kind": "FACT",
     "source_quote": "схильність мовних моделей іноді «домальовувати» факти", "search_query": "LLM hallucination"},
    {"claim_id": "c-2", "statement": "Моделі мають чесно казати «я не знаю»", "kind": "norm",
     "source_quote": "Моделі мають чесно сказати"},
    {"claim_id": "c-3", "statement": "Вежа", "kind": "FACT", "source_quote": "вежу"},
    {"claim_id": "c-4", "statement": "Ейфелеву вежу збудували у 1889 році", "kind": "FACT",
     "source_quote": "Ейфелеву вежу збудовано 1889"},
    {"statement": "x", "kind": "MAYBE"}]}, ensure_ascii=False)
claims, warns = fr.parse_claims(raw, TEXT)
K = {c["claim_id"]: c for c in claims}
expect("типи: FACT, NORM (з малих літер), закоротке → NOT_A_CLAIM, невідомий → NOT_A_CLAIM",
       [c["kind"] for c in claims] == ["FACT", "NORM", "NOT_A_CLAIM", "FACT", "NOT_A_CLAIM"], str(claims))
expect("цитата звіряється з текстом: c-1 є, c-4 переписана", K["c-1"]["quote_in_text"] and not K["c-4"]["quote_in_text"]
       and any("c-4" in w for w in warns), str(warns))
expect("без search_query запит = саме твердження", K["c-2"]["search_query"] == K["c-2"]["statement"])

print("F2. Відповідь пошуку і джерела")
answer = """Ось що знайдено.
```json
{"sources": [
 {"url": "https://www.nature.com/articles/abc", "title": "Nature", "quote": "Large language models are known to fabricate facts in a share of answers", "stance": "SUPPORTS"},
 {"url": "https://arxiv.org/abs/2401.1", "title": "arXiv", "quote": "Hallucination remains a persistent failure mode of current LLMs", "stance": "supports"},
 {"url": "https://made-up.example/page", "title": "Вигадане", "quote": "щось", "stance": "REFUTES"}]}
```"""
resp = {"steps": [{"type": "thought", "summary": []},
                  {"type": "google_search_call", "arguments": {"queries": ["LLM hallucination"]}},
                  {"type": "model_output", "content": [{"type": "text", "text": answer, "annotations": [
                      {"type": "url_citation", "url": "https://nature.com/articles/abc/", "title": "nature.com",
                       "start_index": 0, "end_index": 5},
                      {"type": "url_citation", "url": "https://vertexaisearch.cloud.google.com/redirect/xyz",
                       "title": "arxiv.org", "start_index": 0, "end_index": 5}]}]}]}
text, cited = fr.parse_search(resp)
expect("текст і анотації з model_output", "sources" in text and len(cited) == 2)
ev, ew = fr.parse_evidence(text, cited)
expect("джерело, якого не повертав пошук, відкинуто; збіг за доменом+шляхом і за назвою-доменом",
       [e["domain"] for e in ev] == ["nature.com", "arxiv.org"] and any("made-up" in w for w in ew), str(ew))
expect("stance нормалізовано", [e["stance"] for e in ev] == ["SUPPORTS", "SUPPORTS"])
expect("відповідь без JSON → порожньо з попередженням", fr.parse_evidence("просто текст", cited)[0] == [])

print("F3. Перевірка цитати на сторінці")
PAGE = ("<html><script>var x='Large language models are known';</script><body><p>Large language "
        "models are known to <b>fabricate</b> facts&nbsp;in a share of answers.</p></body></html>")
fetch = lambda url: (url, PAGE)  # noqa: E731
expect("цитата крізь теги й &nbsp; знайдена",
       fr.verify_quote("u", "Large language models are known to fabricate facts in a share of answers", fetch)["verified"])
expect("текст лише зі <script> не рахується",
       not fr.verify_quote("u", "var x Large language models are known to", fetch)["verified"])
expect("коротка цитата не доводить нічого", fr.verify_quote("u", "fabricate facts", fetch)["reason"].startswith("цитата коротша"))
def broken(url): raise TimeoutError
expect("сторінка недоступна → не перевірено", not fr.verify_quote("u", "a b c d e f g", broken)["verified"])

print("F4. Вердикт")
def E(dom, stance, ok): return {"domain": dom, "url": dom, "stance": stance, "verified": ok}
v, p = fr.claim_verdict([E("a.com", "SUPPORTS", True), E("b.org", "SUPPORTS", True), E("c.net", "SUPPORTS", True)])
expect("3 незалежні домени з перевіреними цитатами → ПІДТВЕРДЖЕНО", v == "ПІДТВЕРДЖЕНО" and p < 0.05, f"{v} {p:.3f}")
v, p = fr.claim_verdict([E("a.com", "SUPPORTS", True), E("b.org", "SUPPORTS", True)])
expect("2 домени — ще не досить", v == "НЕДОСТАТНЬО ДОКАЗІВ", f"{p:.3f}")
v, _ = fr.claim_verdict([E("a.com", "SUPPORTS", True)] * 5)
expect("5 цитат з одного домену = один кластер", v == "НЕДОСТАТНЬО ДОКАЗІВ")
v, _ = fr.claim_verdict([E(f"d{i}.com", "SUPPORTS", False) for i in range(6)])
expect("лише неперевірені цитати (T4) вердикту не закривають", v == "НЕДОСТАТНЬО ДОКАЗІВ")
v, _ = fr.claim_verdict([E("a.com", "SUPPORTS", True), E("b.org", "SUPPORTS", True), E("c.net", "SUPPORTS", False)])
expect("неперевірена цитата не «дотискає» до вердикту (2 перевірені + 1 ні)", v == "НЕДОСТАТНЬО ДОКАЗІВ")
v, p = fr.claim_verdict([E("a.com", "REFUTES", True), E("b.org", "REFUTES", True), E("c.net", "REFUTES", True)])
expect("3 домени спростовують → СПРОСТОВАНО", v == "СПРОСТОВАНО" and p > 0.95, f"{p:.3f}")
v, _ = fr.claim_verdict([E("a.com", "SUPPORTS", True), E("b.org", "REFUTES", True), E("c.net", "SUPPORTS", True)])
expect("суперечливі джерела → НЕДОСТАТНЬО ДОКАЗІВ", v == "НЕДОСТАТНЬО ДОКАЗІВ")

print("F5. Увесь шлях для одного твердження")
pages = {"https://www.nature.com/articles/abc": PAGE,
         "https://arxiv.org/abs/2401.1": "<p>Hallucination remains a persistent failure mode of current LLMs.</p>"}
res = fr.check_claim(K["c-1"], lambda prompt: resp, lambda u: (u, pages[u]))
expect("обидві цитати перевірено, але 2 домени → НЕДОСТАТНЬО ДОКАЗІВ, вигадане джерело у попередженнях",
       [e["verified"] for e in res.evidence] == [True, True] and res.verdict == "НЕДОСТАТНЬО ДОКАЗІВ"
       and res.warnings, f"{res.verdict} {res.warnings}")
norm = fr.check_claim(K["c-2"], lambda p: 1 / 0, None)
expect("NORM не шукається і має пояснення", norm.verdict == "НЕ ПЕРЕВІРЯЄТЬСЯ" and "мета" in norm.warnings[0])

print("F6. Виклик Interactions API")
seen = {}
class R:
    status_code = 200
    def json(self): return {"steps": []}
def post(url, timeout, headers, json):
    seen.update(url=url, headers=headers, body=json); return R()
fr.gemini_search("KEY", "gemini-3.8-flash", "запит", post=post)
expect("endpoint interactions, ключ у x-goog-api-key, інструмент google_search",
       seen["url"] == fr.INTERACTIONS_URL and seen["headers"]["x-goog-api-key"] == "KEY"
       and seen["body"]["tools"] == [{"type": "google_search"}] and seen["body"]["input"] == "запит")

print("\nF9. Арифметика рахується, а не шукається")
raw9 = json.dumps({"claims": [
    {"claim_id": "c-1", "statement": "2+2=5", "kind": "FACT", "source_quote": "2+2=5"},
    {"claim_id": "c-2", "statement": "Два плюс два дорівнює чотирьом", "kind": "FACT", "source_quote": "2 + 2 = 4"},
    {"claim_id": "c-3", "statement": "Вежа", "kind": "FACT", "source_quote": "Вежа"}]}, ensure_ascii=False)
cl9, w9 = fr.parse_claims(raw9, "2+2=5. 2 + 2 = 4. Вежа")
expect("«2+2=5» і словесна форма з цитатою-рівністю → MATH, без попередження «закоротке»",
       [c["kind"] for c in cl9] == [fr.MATH, fr.MATH, "NOT_A_CLAIM"]
       and not any("2+2=5" in w and "закоротке" in w for w in w9), str((cl9, w9)))


def no_net(*_):
    raise AssertionError("арифметика не повинна йти в пошук")


c1 = fr.check_claim(cl9[0], no_net, no_net)
expect("2+2=5 → СПРОСТОВАНО з поясненням, без пошуку",
       c1.verdict == "СПРОСТОВАНО" and "= 4, а не 5" in c1.warnings[0] and c1.p_false is None, str(c1))
expect("2 + 2 = 4 → ПІДТВЕРДЖЕНО", fr.check_claim(cl9[1], no_net, no_net).verdict == "ПІДТВЕРДЖЕНО")
mv = lambda t: fr.math_verdict(fr.math_expression(t))[0]  # noqa: E731
expect("точна рівність не допускає похибки: 100+1=100 спростовано", mv("100+1=100") == "СПРОСТОВАНО")
expect("округлення до вказаних знаків допустиме: 10/3=3.33 і 10/3=3.3",
       mv("10/3=3.33") == mv("10/3=3.3") == "ПІДТВЕРДЖЕНО")
expect("«≈» допускає 5%: 10/3 ≈ 3,3 так, 10/3 ≈ 3 ні", mv("10/3 ≈ 3,3") == "ПІДТВЕРДЖЕНО" and mv("10/3 ≈ 3") == "СПРОСТОВАНО")
expect("речення з числами не вважається арифметикою",
       fr.math_expression("Ейфелеву вежу збудували у 1889 році") is None
       and fr.math_expression("Бюджет 500 ÷ 50 = 10 учасників") is None)

print("\nF10. Повтор пошуку після таймауту")
import requests  # noqa: E402
calls = {"n": 0}
def flaky(url, timeout, headers, json):
    calls["n"] += 1
    if calls["n"] == 1:
        raise requests.exceptions.ReadTimeout("read timed out")
    return R()
expect("перший таймаут → повтор і успіх", fr.gemini_search("K", "m", "q", post=flaky) == {"steps": []} and calls["n"] == 2)
calls["n"] = 0
def always(url, timeout, headers, json):
    calls["n"] += 1
    raise requests.exceptions.ReadTimeout("read timed out")
try:
    fr.gemini_search("K", "m", "q", post=always, retries=1)
    raised = False
except requests.exceptions.ReadTimeout:
    raised = True
expect("після вичерпання повторів таймаут піднімається (2 спроби)", raised and calls["n"] == 2)

print("F11. Причина, чому сторінку не завантажено")
class Resp:
    status_code = 403
err = requests.exceptions.HTTPError("403", response=Resp())
def forbidden(url): raise err
r403 = fr.verify_quote("u", "a b c d e f g", forbidden)["reason"]
expect("HTTP 403 названо з кодом", "HTTP 403" in r403 and "автоматичні" in r403, r403)
expect("таймаут сторінки названо по-людськи",
       "час очікування" in fr.fetch_error_reason(requests.exceptions.ReadTimeout()))

print("F12. Звіт перевірки фактів")
err_chk = fr.ClaimCheck(K["c-1"], "ПОМИЛКА ПОШУКУ", None, [], ["ReadTimeout: x"])
checks12 = [res, norm, err_chk]
summ = fr.fact_summary(checks12)
expect("підсумок рахує вердикти у фіксованому порядку",
       summ == {"НЕДОСТАТНЬО ДОКАЗІВ": 1, "ПОМИЛКА ПОШУКУ": 1, "НЕ ПЕРЕВІРЯЄТЬСЯ": 1}
       and list(summ) == ["НЕДОСТАТНЬО ДОКАЗІВ", "ПОМИЛКА ПОШУКУ", "НЕ ПЕРЕВІРЯЄТЬСЯ"], str(summ))
md = fr.fact_report(TEXT, checks12, "gemini-x", "2026-12-01 23:00 UTC", ["c-4: цитати немає"])
expect("звіт містить текст, підсумок, кожне твердження, джерела з позначкою перевірки і попередження",
       "# Sieve: перевірка фактів" in md and "> Оця схильність" in md and "- ПОМИЛКА ПОШУКУ: 1" in md
       and md.count("### ") == 3 and "цитату знайдено на сторінці" in md and "nature.com" in md
       and "c-4: цитати немає" in md and "ReadTimeout" in md and "Цитат від джерел: 2, з них знайдено на сторінках: 2" in md)
expect("порожній список перевірок не ламає звіт", "## Підсумок" in fr.fact_report("t", [], "m", ""))

print("\nF13. Перенаправлення пошуку не зливають різні сайти в один домен")
RD = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"
txt13 = json.dumps({"sources": [
    {"url": RD + "a", "title": "Стаття A", "quote": "one two three four five six seven", "stance": "SUPPORTS"},
    {"url": RD + "b", "title": "Стаття B", "quote": "one two three four five six seven", "stance": "SUPPORTS"},
    {"url": RD + "c", "title": "Стаття C", "quote": "one two three four five six seven", "stance": "SUPPORTS"}]})
cited13 = {RD + "a": "site-a.ie", RD + "b": "Site B Blog", RD + "c": "site-c.com"}
ev13, _ = fr.parse_evidence(txt13, cited13)
expect("домен із назви-домену цитати; без неї — сам URL, а не vertexaisearch",
       [e["domain"] for e in ev13] == ["site-a.ie", RD + "b", "site-c.com"], str([e["domain"] for e in ev13]))
finals = {RD + "a": "https://www.site-a.ie/x", RD + "b": "https://site-b.org/y", RD + "c": "https://site-c.com/z"}
search13 = lambda p: {"steps": [{"type": "model_output", "content": [{"type": "text", "text": txt13, "annotations": [
    {"type": "url_citation", "url": u, "title": t} for u, t in cited13.items()]}]}]}  # noqa: E731
r13 = fr.check_claim({"claim_id": "c", "statement": "s", "kind": "FACT", "search_query": "q"}, search13,
                     lambda u: (finals[u], "<p>one two three four five six seven</p>"))
expect("після завантаження домен = сайт, куди привело посилання; 3 сайти → ПІДТВЕРДЖЕНО",
       [e["domain"] for e in r13.evidence] == ["site-a.ie", "site-b.org", "site-c.com"]
       and r13.verdict == "ПІДТВЕРДЖЕНО", f"{[e['domain'] for e in r13.evidence]} {r13.verdict}")

print("\nF14. Довгий текст — по абзацах; твердження з предметом")
long = "\n".join(f"Ніша {i}. " + "Опис ніші з кількома реченнями про ринок. " * 6 for i in range(1, 9))
secs = fr.split_sections(long, max_chars=600)
expect("абзаци не губляться і не розрізаються; шматки ≤ ліміту",
       "\n".join(secs).split("\n") == [x.strip() for x in long.split("\n")] and all(len(x) <= 600 for x in secs) and len(secs) > 1, str([len(x) for x in secs]))
expect("один довгий абзац лишається цілим", fr.split_sections("а" * 2000, 600) == ["а" * 2000])
expect("порожні рядки відкидаються", fr.split_sections("A\n\n\nB") == ["A\nB"])
pr = fr.claims_prompt("ПОВНИЙ ТЕКСТ", "ФРАГМЕНТ")
expect("промпт фрагмента: <section> для розбору, <context> лише для предмета, вимога самодостатності",
       "<section>\nФРАГМЕНТ\n</section>" in pr and "<context>\nПОВНИЙ ТЕКСТ\n</context>" in pr
       and "САМОДОСТАТНЄ" in pr and "<input>" not in pr)
expect("промпт без фрагмента — як раніше, з <input>", "<input>\nT\n</input>" in fr.claims_prompt("T"))
part2, w2 = fr.parse_claims(json.dumps({"claims": [
    {"claim_id": "c-1", "statement": "Вежа", "kind": "FACT", "source_quote": "x"},
    {"claim_id": "c-1", "statement": "У прокаті причепів гроші губляться щодня", "kind": "FACT",
     "source_quote": "Гроші губляться щодня"}]}, ensure_ascii=False), "Прокат причепів. Гроші губляться щодня.", start=7)
expect("id нумерує застосунок від start (дублі id моделі не заважають), попередження з тими ж id",
       [c["claim_id"] for c in part2] == ["c-7", "c-8"] and any(w.startswith("c-7:") for w in w2), str(w2))
expect("шматок без тверджень не є помилкою при allow_empty",
       fr.parse_claims('{"claims": []}', "t", allow_empty=True) == ([], []))

print(f"\nПідсумок: {'усе пройдено' if not FAILS else 'ПРОВАЛИ: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
