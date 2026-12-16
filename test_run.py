"""
Тести консольного запускача run.py без мережі: запис і відтворення знімка, відновлення, збійний рядок.
Запуск:  python3 test_run.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fact_route as fr  # noqa: E402
import llm_providers as llm  # noqa: E402
import run  # noqa: E402
import testkit as T  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


llm.chat = T.fake_chat
fr.gemini_search = lambda key, model, prompt, **k: T.SEARCH_RESP
fr.http_fetch = lambda url: (url, T.PAGE)


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


for k in ("GROQ_API_KEY", "NVIDIA_API_KEY", "GEMINI_API_KEY"):
    os.environ.pop(k, None)

with tempfile.TemporaryDirectory() as d:
    claims, out, snap = (os.path.join(d, n) for n in ("claims.jsonl", "out.jsonl", "snap"))
    write(claims, [{"id": "t1", "text": T.TEXT}, {"id": "t2", "text": "Сервіс платежів: p99<50ms, Redis-кеш", "mode": "План"}])

    print("R1. Без ключів і без знімка — зрозуміла відмова")
    try:
        run.main(["--claims", claims, "--out", out])
        expect("відмова без ключів", False)
    except SystemExit as e:
        expect("відмова без ключів", "GROQ_API_KEY" in str(e))

    print("R2. Запис знімка (з ключами)")
    os.environ.update(GROQ_API_KEY="SECRET123", GEMINI_API_KEY="SECRET456")
    code = run.main(["--claims", claims, "--out", out, "--snapshot", snap, "--snapshot-mode", "record"])
    rows = read(out)
    expect("код виходу 0, два рядки", code == 0 and [r["id"] for r in rows] == ["t1", "t2"])
    expect("факти: ПІДТВЕРДЖЕНО із 3 перевіреними доменами",
           rows[0]["facts"][0]["verdict"] == "ПІДТВЕРДЖЕНО"
           and sum(e["verified"] for e in rows[0]["facts"][0]["evidence"]) == 3)
    expect("план: є P початкове й кінцеве, вузол атаковано",
           rows[1]["plan"]["p_end"] is not None and rows[1]["plan"]["attacked"] == ["n-1"])
    expect("у результатах і знімку немає ключів API",
           all("SECRET" not in open(os.path.join(snap, f), encoding="utf-8").read() for f in os.listdir(snap))
           and "SECRET" not in open(out, encoding="utf-8").read())

    print("R3. Відтворення без ключів і без мережі")
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        os.environ.pop(k)

    def boom(*a, **k):
        raise AssertionError("мережа викликана")
    llm.chat, fr.gemini_search, fr.http_fetch = boom, boom, boom
    out2 = os.path.join(d, "out2.jsonl")
    code = run.main(["--claims", claims, "--out", out2, "--snapshot", snap, "--snapshot-mode", "replay"])
    rows2 = read(out2)
    expect("replay: код 0 і ті самі вердикти та P",
           code == 0 and rows2[0]["facts"][0]["verdict"] == rows[0]["facts"][0]["verdict"]
           and rows2[1]["plan"]["p_end"] == rows[1]["plan"]["p_end"])

    print("R4. --resume пропускає пораховане")
    write(os.path.join(d, "c3.jsonl"), [{"id": "t1", "text": T.TEXT}, {"id": "t3", "text": "x", "mode": "Дивний"}])
    out3 = os.path.join(d, "out3.jsonl")
    write(out3, [{"id": "t1", "mode": "Факти", "error": None}])
    code = run.main(["--claims", os.path.join(d, "c3.jsonl"), "--out", out3, "--resume",
                     "--snapshot", snap, "--snapshot-mode", "replay"])
    rows3 = read(out3)
    expect("t1 не перераховано, t3 дописано з помилкою, код виходу 1",
           [r["id"] for r in rows3] == ["t1", "t3"] and rows3[1]["error"] and "режим" in rows3[1]["error"] and code == 1,
           str(rows3[-1].get("error")))

    print("R5. Некоректні вхідні дані")
    for name, rows_in, part in (("не JSON", ["{не json"], "не JSON"),
                                ("порожній text", [{"id": "a", "text": " "}], "text"),
                                ("дублікат id", [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}], "унікальними")):
        write(os.path.join(d, "bad.jsonl"), rows_in)
        try:
            run.read_claims(os.path.join(d, "bad.jsonl"))
            expect(name, False)
        except SystemExit as e:
            expect(name, part in str(e), str(e))

print("R6. Каталог результатів створюється сам")
with tempfile.TemporaryDirectory() as d:
    c = os.path.join(d, "c.jsonl")
    write(c, [{"id": "t1", "text": T.TEXT}])
    nested = os.path.join(d, "bench", "runs", "out.jsonl")
    os.environ["GROQ_API_KEY"] = "k"
    llm.chat, fr.gemini_search, fr.http_fetch = T.fake_chat, lambda *a, **k: T.SEARCH_RESP, lambda u: (u, T.PAGE)
    run.main(["--claims", c, "--out", nested])
    expect("вкладений каталог створено, результат записано", os.path.exists(nested) and len(read(nested)) == 1)

print()
print("Підсумок: " + ("усе пройдено" if not FAILS else f"ПРОВАЛЕНО {len(FAILS)}: " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
