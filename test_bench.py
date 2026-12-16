"""
Тести бенчмарка без мережі: коректність набору bench/dev.jsonl, інтервали Вілсона, агрегація вердиктів, показники.
Запуск:  python3 test_bench.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bench"))
import check_hidden as ch  # noqa: E402
import eval as ev  # noqa: E402
import fact_route as fr  # noqa: E402

FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def near(a, b, tol=0.002):
    return abs(a - b) <= tol


T, F, I, N = ev.VERDICTS
DEV = ev.read_jsonl(os.path.join(HERE, "bench", "dev.jsonl"))

print("B1. Набір bench/dev.jsonl")
expect("60 тверджень з унікальними id і текстами", len(DEV) == 60 and len({r["id"] for r in DEV}) == 60
       and len({r["text"] for r in DEV}) == 60)
expect("усі поля на місці, вердикти з відомого списку",
       all({"id", "text", "expected", "category", "time_dependent", "label_confidence", "basis", "split"} <= set(r)
           and r["expected"] in ev.VERDICTS and r["label_confidence"] in ("high", "medium") and r["split"] == "dev"
           for r in DEV))
cnt = {v: sum(r["expected"] == v for r in DEV) for v in ev.VERDICTS}
expect("розподіл вердиктів: усі чотири представлені, жоден не домінує понад 45 %",
       all(cnt.values()) and max(cnt.values()) <= 27, str(cnt))
expect("є підступні, залежні від часу, складені, арифметичні",
       {"арифметика", "складене твердження"} <= {r["category"] for r in DEV}
       and any(r["category"].startswith("підступне") for r in DEV) and sum(r["time_dependent"] for r in DEV) == 6)
math_rows = [r for r in DEV if r["category"] == "арифметика"]
ok = True
for r in math_rows:
    m = fr.math_expression(r["text"])
    ok = ok and m is not None and fr.math_verdict(m)[0] == r["expected"]
expect("розмітку арифметики підтверджує сам застосунок (рахує без пошуку)", ok and len(math_rows) == 6)

print("B2. Інтервал Вілсона")
lo, hi = ev.wilson(0, 10)
expect("0/10 → [0; 0,278]", near(lo, 0) and near(hi, 0.2775), f"{lo:.4f} {hi:.4f}")
lo, hi = ev.wilson(5, 10)
expect("5/10 → [0,237; 0,763]", near(lo, 0.2366) and near(hi, 0.7634), f"{lo:.4f} {hi:.4f}")
lo, hi = ev.wilson(10, 10)
expect("10/10 → [0,722; 1]", near(lo, 0.7225) and near(hi, 1.0), f"{lo:.4f} {hi:.4f}")
expect("n = 0 → немає інтервалу", ev.wilson(0, 0) == (None, None))

print("B3. Агрегація вердиктів рядка")
def C(*v): return [{"verdict": x} for x in v]
expect("порожньо → немає тверджень", ev.aggregate([]) == ev.NO_CLAIMS and ev.aggregate(None) == ev.NO_CLAIMS)
expect("усі НЕ ПЕРЕВІРЯЄТЬСЯ → НЕ ПЕРЕВІРЯЄТЬСЯ", ev.aggregate(C(N, N)) == N)
expect("хоч одне СПРОСТОВАНО → СПРОСТОВАНО", ev.aggregate(C(T, F, I)) == F)
expect("усі ПІДТВЕРДЖЕНО (норма ігнорується) → ПІДТВЕРДЖЕНО", ev.aggregate(C(T, T, N)) == T)
expect("ПІДТВЕРДЖЕНО + НЕДОСТАТНЬО → НЕДОСТАТНЬО", ev.aggregate(C(T, I)) == I)
expect("помилка пошуку → помилка запуску", ev.aggregate(C(T, "ПОМИЛКА ПОШУКУ")) == ev.ERROR)

print("B4. Показники на «ідеальному» й «зіпсованому» результаті")
def oracle(rows, break_ids=(), flip=None):
    out = []
    for r in rows:
        v = r["expected"]
        if r["id"] in break_ids:
            v = flip(v)
        p = {T: 0.01, F: 0.99}.get(v)
        out.append({"id": r["id"], "error": None, "facts": [{"claim_id": "c-1", "verdict": v, "p_false": p}]})
    return out
perfect = ev.evaluate(DEV, oracle(DEV))
expect("ідеал: збіг 100 %, впевнених помилок 0", perfect["exact_match"]["p"] == 1.0
       and perfect["confident_error_rate"]["k"] == 0 and perfect["confident_wrong"] == [])
expect("покриття = частка правда/хиба у наборі", perfect["coverage"]["k"] == cnt[T] + cnt[F], str(perfect["coverage"]))
expect("ризик/покриття: на ідеалі помилок 0 на всіх рівнях", all(r["errors"] == 0 for r in perfect["risk_coverage"]))

flip = {T: F, F: T, I: T, N: I}.get
bad_ids = {DEV[0]["id"], DEV[20]["id"], next(r["id"] for r in DEV if r["expected"] == I)}
worse = ev.evaluate(DEV, oracle(DEV, bad_ids, flip))
expect("3 зіпсовані → 3 впевнені помилки (НЕДОСТАТНЬО→ПІДТВЕРДЖЕНО теж упевнена помилка)",
       worse["confident_error_rate"]["k"] == 3 and len(worse["confident_wrong"]) == 3, str(worse["confident_error_rate"]))
expect("матриця: очікувалось НЕДОСТАТНЬО, отримано ПІДТВЕРДЖЕНО = 1", worse["matrix"][I].get(T) == 1)
expect("розріз за категоріями рахує помилки", sum(c["confident_wrong"] for c in worse["by_category"].values()) == 3)

print("B5. Відсутні результати й помилки не потрапляють у частки")
partial = oracle(DEV)[:50]
partial[0] = {"id": partial[0]["id"], "error": "ValueError: x", "facts": None}
m = ev.evaluate(DEV, partial)
expect("10 без результату, 1 з помилкою, оцінено 49", m["n_no_result"] == 10 and m["n_error"] == 1 and m["n_valid"] == 49)
expect("проблеми перелічено у звіті", len(m["problems"]) == 11 and "Не оцінено" in ev.render(m))

print("B6. Ризик/покриття: упевненість упорядковує помилки")
rows = [{"id": f"x{i}", "text": "t", "expected": T, "category": "c", "label_confidence": "high"} for i in range(4)]
res = [{"id": "x0", "facts": [{"verdict": T, "p_false": 0.01}]},      # 0,99 вірно
       {"id": "x1", "facts": [{"verdict": T, "p_false": 0.04}]},      # 0,96 вірно
       {"id": "x2", "facts": [{"verdict": F, "p_false": 0.97}]},      # 0,97 ПОМИЛКА
       {"id": "x3", "facts": [{"verdict": I, "p_false": 0.45}]}]      # 0,55 вірно (p<0,5 → ПІДТВЕРДЖЕНО)
rc = ev.evaluate(rows, res)["risk_coverage"]
expect("найупевненіші 25 % — без помилок, на 100 % — одна з чотирьох",
       rc[0]["errors"] == 0 and rc[-1]["errors"] == 1 and rc[-1]["n"] == 4, str(rc))
expect("рядок із двома перевіреними твердженнями не береться у криву",
       ev.risk_point({"facts": [{"verdict": T, "p_false": 0.01}, {"verdict": T, "p_false": 0.02}]}) is None)

print("B7. Командний рядок і звіт")
with tempfile.TemporaryDirectory() as d:
    rp, rep = os.path.join(d, "r.jsonl"), os.path.join(d, "report.md")
    with open(rp, "w", encoding="utf-8") as f:
        for r in oracle(DEV, bad_ids, flip):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    code = ev.main(["--expected", os.path.join(HERE, "bench", "dev.jsonl"), "--results", rp, "--report", rep,
                    "--json", os.path.join(d, "m.json")])
    text = open(rep, encoding="utf-8").read()
    expect("звіт записано: показники, матриця, впевнені помилки, застереження про малу вибірку",
           code == 0 and "Впевнені помилки" in text and "Матриця помилок" in text and "Вибірка мала" in text)
    expect("JSON придатний для порівняння версій", json.load(open(os.path.join(d, "m.json"), encoding="utf-8"))["n_valid"] == 60)

print("B8. Перевірка формату прихованого набору (без показу текстів)")
def mk(i, exp=T, cat="підступне", **kw):
    return json.dumps({"id": f"h{i:03d}", "text": f"Унікальне тестове твердження номер {i} про щось", "expected": exp,
                       "category": cat, "time_dependent": False, "label_confidence": "high", "basis": "тест",
                       "split": "hidden", **kw}, ensure_ascii=False)
good = [(i, mk(i, [T, F, I, N][i % 4])) for i in range(1, 121)]
errs, warns, summ = ch.check(good, dev_texts=[])
expect("коректний файл: помилок немає, 120 тверджень", not errs and summ["n"] == 120, str(errs[:2]))
expect("попередження про категорії, бо всі 120 = «підступне»", any("категорія «недостатньо доказів»" in w for w in warns))
errs, _, _ = ch.check([(1, "{не json"), (2, mk(2, exp="ТАК")), (3, mk(3)), (4, mk(3)), (5, "[1]"),
                       (6, json.dumps({"id": "x"}))])
joined = " | ".join(errs)
expect("виявлено: не JSON, невідомий вердикт, дубль id, дубль тексту, не об'єкт, відсутні поля",
       all(s in joined for s in ("не JSON", "expected має бути", "id h003 уже є", "повторює рядок", "очікувався об'єкт",
                                 "немає полів")), joined[:200])
dev_text = "Ейфелеву вежу добудували у 1889 році."
_, warns, summ = ch.check([(1, json.dumps({**json.loads(mk(1)), "text": dev_text}, ensure_ascii=False))], dev_texts=[dev_text])
expect("збіг з dev-набором потрапляє в попередження", summ["dev_overlap"] == 1 and any("dev-набором" in w for w in warns))
_, warns, _ = ch.check([(i, mk(i, T)) for i in range(1, 11)])
expect("перекіс і малу кількість помічено", any("перекіс" in w for w in warns) and any("щонайменше 100" in w for w in warns))
errs, warns, _ = ch.check(good[:3])
expect("повідомлення не містять текстів тверджень", not any("Унікальне тестове" in x for x in errs + warns))

print("B9. Звіт без текстів (--redact)")
rows_x = [{"id": "h1", "text": "ТАЄМНИЙ ТЕКСТ", "expected": F, "category": "c", "label_confidence": "high"}]
res_x = [{"id": "h1", "facts": [{"verdict": T, "p_false": 0.01}]}]
red = ev.evaluate(rows_x, res_x, redact=True)
expect("у показниках і звіті немає тексту, є id", "ТАЄМНИЙ" not in json.dumps(red, ensure_ascii=False)
       and "ТАЄМНИЙ" not in ev.render(red) and "`h1`" in ev.render(red))
expect("без --redact текст лишається (dev-набір)", "ТАЄМНИЙ ТЕКСТ" in ev.render(ev.evaluate(rows_x, res_x)))

print()
print("Підсумок: " + ("усе пройдено" if not FAILS else f"ПРОВАЛЕНО {len(FAILS)}: " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
