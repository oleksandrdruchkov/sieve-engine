"""
Тести engine.py і snapshot.py без мережі й Streamlit: гілка фактів і план на підставних відповідях,
запис і відтворення знімка, поведінка при відсутньому записі й при помилці сторінки.
Запуск:  python3 test_engine.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as eng  # noqa: E402
import snapshot as snap  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


from testkit import DOMAINS, MODELS, NOW, PAGE, QUOTE, SEARCH_RESP, TEXT, fake_chat  # noqa: E402,F401
calls = {"chat": 0, "search": 0, "fetch": 0}


def counting(fn, name):
    def wrapped(*a, **k):
        calls[name] += 1
        return fn(*a, **k)
    return wrapped


def make(snapshot=None, **kw):
    return eng.Engine({"groq": "SECRET123"}, MODELS, search_key="g", snapshot=snapshot, clock=NOW,
                      chat=counting(fake_chat, "chat"),
                      search=counting(lambda key, model, prompt: SEARCH_RESP, "search"),
                      fetch=counting(lambda url: (url, PAGE), "fetch"), **kw)


print("E1. Гілка фактів від початку до кінця")
res = make().run(TEXT, "Факти")
chk = res.facts["checks"][0]
expect("3 незалежні домени з перевіреними цитатами → ПІДТВЕРДЖЕНО", chk.verdict == "ПІДТВЕРДЖЕНО", chk.verdict)
expect("стан має ті самі ключі, що очікує інтерфейс",
       {"claims", "checks", "model", "text", "warnings", "created"} <= set(res.facts))
expect("час береться з годинника рушія", res.facts["created"] == "2026-12-16 12:00 UTC")
expect("план не будувався", res.plan is None)
expect("метадані викликів: модель і пошук, без текстів і ключів",
       {c["kind"] for c in res.calls} == {"llm", "search"} and all("prompt_sha256" in c for c in res.calls)
       and "SECRET123" not in json.dumps(res.calls))

print("E2. Без ключа пошуку — зрозуміла помилка, не аварія")
r = eng.Engine({"groq": "k"}, MODELS, search_key=None, chat=fake_chat, clock=NOW).run(TEXT, "Факти")
expect("помилка в журналі, станів немає", r.facts is None and any(k == "error" and "GEMINI_API_KEY" in t for k, t in r.log))

print("E3. План: декомпозиція → вимоги → атака → сито")
res = make(max_nodes=3).run("Сервіс платежів: p99<50ms, Redis-кеш", "План")
st = res.plan
expect("граф побудовано, вузол атаковано, сито пораховано", st and "n-1" in st["attacks"] and st["sieve"] is not None,
       str([k for k, _ in res.log]))
expect("атаку виконано моделлю Red Team з температурою рушія",
       any(c["temperature"] == 0.5 for c in res.calls if c["kind"] == "llm"))
expect("факти в режимі «План» не запускались", res.facts is None)

print("E4. «Автоматично»: класифікатор → факти")
res = make().run(TEXT, "Автоматично")
expect("текст про факти пішов у гілку фактів", res.facts is not None and res.plan is None
       and any("твердження про факти" in t for _, t in res.log))

print("E5. Знімок: запис, відтворення без мережі, відсутній запис")
with tempfile.TemporaryDirectory() as d:
    for k in calls:
        calls[k] = 0
    rec = make(snap.Snapshot(d, "record")).run(TEXT, "Факти")
    first = dict(calls)
    expect("запис: були справжні виклики", first["chat"] and first["search"] and first["fetch"], str(first))
    files = sorted(os.listdir(d))
    expect("у знімку є записи llm, search, fetch", {f.split("-")[0] for f in files} == {"llm", "search", "fetch"}, str(files))
    expect("ключ API у знімок не потрапив", all("SECRET123" not in open(os.path.join(d, f), encoding="utf-8").read()
                                                 for f in files))

    def boom(*a, **k):
        raise AssertionError("мережа викликана у replay")
    rep = eng.Engine({}, MODELS, search_key=None, snapshot=snap.Snapshot(d, "replay"), clock=NOW,
                     chat=boom, search=boom, fetch=boom).run(TEXT, "Факти")
    expect("replay: ті самі вердикти, жодного мережевого виклику",
           [c.verdict for c in rep.facts["checks"]] == [c.verdict for c in rec.facts["checks"]])
    expect("replay: ті самі домени й цитати",
           [(e["domain"], e["verified"]) for e in rep.facts["checks"][0].evidence]
           == [(e["domain"], e["verified"]) for e in rec.facts["checks"][0].evidence])

    rep2 = eng.Engine({}, MODELS, search_key="x", snapshot=snap.Snapshot(d, "replay"), clock=NOW, chat=boom,
                      search=boom, fetch=boom).run(TEXT + " Інше речення.", "Факти")
    expect("replay нового тексту: запису немає — помилка гілки, а не мережа",
           rep2.facts is None and any("немає запису" in t for _, t in rep2.log), str(rep2.log))

print("E6. Помилка сторінки записується й відтворюється з тією самою причиною")
import requests  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    def bad_fetch(url):
        e = requests.exceptions.HTTPError("403")
        e.response = type("R", (), {"status_code": 403})()
        raise e
    e1 = eng.Engine({"groq": "k"}, MODELS, search_key="g", snapshot=snap.Snapshot(d, "record"), clock=NOW,
                    chat=fake_chat, search=lambda k, m, p: SEARCH_RESP, fetch=bad_fetch)
    r1 = e1.run(TEXT, "Факти")
    e2 = eng.Engine({}, MODELS, search_key="g", snapshot=snap.Snapshot(d, "replay"), clock=NOW,
                    chat=fake_chat, search=lambda k, m, p: SEARCH_RESP, fetch=bad_fetch)
    r2 = e2.run(TEXT, "Факти")
    reasons1 = [e["reason"] for e in r1.facts["checks"][0].evidence]
    reasons2 = [e["reason"] for e in r2.facts["checks"][0].evidence]
    expect("причина відмови однакова: HTTP 403", reasons1 == reasons2 and "403" in reasons2[0], str(reasons2))
    expect("без доказів — НЕДОСТАТНЬО ДОКАЗІВ", r2.facts["checks"][0].verdict == "НЕДОСТАТНЬО ДОКАЗІВ")

print("E7. Режими знімка")
try:
    snap.Snapshot("x", "oops")
    expect("невідомий режим знімка відхиляється", False)
except ValueError:
    expect("невідомий режим знімка відхиляється", True)
try:
    snap.Snapshot(None, "replay")
    expect("replay без каталогу відхиляється", False)
except ValueError:
    expect("replay без каталогу відхиляється", True)
try:
    make().run("x", "Дивний")
    expect("невідомий режим запуску відхиляється", False)
except ValueError:
    expect("невідомий режим запуску відхиляється", True)

print()
print("Підсумок: " + ("усе пройдено" if not FAILS else f"ПРОВАЛЕНО {len(FAILS)}: " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
