"""
Оцінка Sieve на розміченому наборі: порівнює results.jsonl запускача run.py з очікуваними вердиктами.

    python3 bench/eval.py --expected bench/dev.jsonl --results results.jsonl [--report bench/report.md] [--json m.json]

Показники (див. bench/README.md):
  покриття          — частка тверджень, де Sieve дав упевнений вердикт (ПІДТВЕРДЖЕНО чи СПРОСТОВАНО);
  точність упевнених — серед упевнених вердиктів, частка тих, що збігаються з очікуваним;
  впевнені помилки   — упевнений вердикт, що не збігається з очікуваним (серед усіх оцінених тверджень);
  матриця помилок    — очікуване × отримане; розріз за категоріями;
  ризик/покриття     — як росте частка помилок, коли знижувати поріг упевненості (за p_false з L9).
Для кожної частки — інтервал Вілсона 95 %. Ця програма використовує лише стандартну бібліотеку.
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict

CONFIDENT = ("ПІДТВЕРДЖЕНО", "СПРОСТОВАНО")
VERDICTS = ("ПІДТВЕРДЖЕНО", "СПРОСТОВАНО", "НЕДОСТАТНЬО ДОКАЗІВ", "НЕ ПЕРЕВІРЯЄТЬСЯ")
ERROR, NO_RESULT, NO_CLAIMS = "ПОМИЛКА ЗАПУСКУ", "НЕМАЄ РЕЗУЛЬТАТУ", "НЕМАЄ ТВЕРДЖЕНЬ"
COVERAGE_LEVELS = (0.25, 0.5, 0.75, 1.0)


def wilson(k: int, n: int, z: float = 1.96):
    """Інтервал Вілсона для частки k/n. -> (нижня, верхня); для n = 0 — (None, None)."""
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def aggregate(facts) -> str:
    """Один вердикт на рядок з кількох тверджень: хоч одне СПРОСТОВАНО → СПРОСТОВАНО; усі ПІДТВЕРДЖЕНО → ПІДТВЕРДЖЕНО;
    лише НЕ ПЕРЕВІРЯЄТЬСЯ → НЕ ПЕРЕВІРЯЄТЬСЯ; помилка пошуку → ПОМИЛКА ЗАПУСКУ; інакше НЕДОСТАТНЬО ДОКАЗІВ."""
    verdicts = [c["verdict"] for c in facts or []]
    if not verdicts:
        return NO_CLAIMS
    if all(v == "НЕ ПЕРЕВІРЯЄТЬСЯ" for v in verdicts):
        return "НЕ ПЕРЕВІРЯЄТЬСЯ"
    verdicts = [v for v in verdicts if v != "НЕ ПЕРЕВІРЯЄТЬСЯ"]
    if any(v == "ПОМИЛКА ПОШУКУ" for v in verdicts):
        return ERROR
    if "СПРОСТОВАНО" in verdicts:
        return "СПРОСТОВАНО"
    if all(v == "ПІДТВЕРДЖЕНО" for v in verdicts):
        return "ПІДТВЕРДЖЕНО"
    return "НЕДОСТАТНЬО ДОКАЗІВ"


def got_verdict(row) -> str:
    if row is None:
        return NO_RESULT
    if row.get("error"):
        return ERROR
    return aggregate(row.get("facts"))


def risk_point(row):
    """(прогноз, упевненість) для рядка з одним перевіреним твердженням, інакше None.
    Арифметика детермінована (упевненість 1); для фактів упевненість = max(P(хибне), 1 − P(хибне)) з L9 (не калібрована)."""
    checks = [c for c in (row or {}).get("facts") or [] if c["verdict"] != "НЕ ПЕРЕВІРЯЄТЬСЯ"]
    if len(checks) != 1:
        return None
    c = checks[0]
    if c.get("p_false") is None:
        return (c["verdict"], 1.0) if c["verdict"] in CONFIDENT else None
    p = c["p_false"]
    return ("ПІДТВЕРДЖЕНО" if p < 0.5 else "СПРОСТОВАНО"), max(p, 1 - p)


def share(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": (k / n if n else None), "lo": lo, "hi": hi}


def evaluate(expected_rows, result_rows, redact=False) -> dict:
    results = {r["id"]: r for r in result_rows}
    items = []
    for e in expected_rows:
        r = results.get(e["id"])
        items.append({**e, "got": got_verdict(r), "row": r})
    valid = [i for i in items if i["got"] in VERDICTS]
    conf = [i for i in valid if i["got"] in CONFIDENT]
    wrong_conf = [i for i in conf if i["got"] != i["expected"]]
    decidable = [i for i in valid if i["expected"] in CONFIDENT]
    high = [i for i in valid if i.get("label_confidence", "high") == "high"]

    matrix = {e: Counter() for e in VERDICTS}
    for i in valid:
        matrix[i["expected"]][i["got"]] += 1
    by_cat = defaultdict(lambda: {"n": 0, "exact": 0, "confident_wrong": 0})
    for i in valid:
        c = by_cat[i["category"]]
        c["n"] += 1
        c["exact"] += i["got"] == i["expected"]
        c["confident_wrong"] += i in wrong_conf

    points = []
    for i in decidable:
        rp = risk_point(i["row"])
        if rp:
            points.append((rp[1], rp[0] != i["expected"]))
    points.sort(key=lambda x: -x[0])   # стабільне: рівні упевненості лишаються у вхідному порядку
    risk = []
    for level in COVERAGE_LEVELS:
        k = max(1, round(level * len(points))) if points else 0
        errs = sum(w for _, w in points[:k])
        risk.append({"coverage": level, "n": k, "errors": errs, **{x: share(errs, k)[x] for x in ("p", "lo", "hi")}})

    return {
        "n_items": len(items), "n_valid": len(valid),
        "n_error": sum(i["got"] == ERROR for i in items), "n_no_result": sum(i["got"] == NO_RESULT for i in items),
        "n_no_claims": sum(i["got"] == NO_CLAIMS for i in items),
        "coverage": share(len(conf), len(valid)),
        "coverage_decidable": share(sum(i["got"] in CONFIDENT for i in decidable), len(decidable)),
        "accuracy_confident": share(len(conf) - len(wrong_conf), len(conf)),
        "confident_error_rate": share(len(wrong_conf), len(valid)),
        "exact_match": share(sum(i["got"] == i["expected"] for i in valid), len(valid)),
        "exact_match_high_confidence_labels": share(sum(i["got"] == i["expected"] for i in high), len(high)),
        "abstains_when_expected": share(sum(i["got"] == "НЕДОСТАТНЬО ДОКАЗІВ" for i in valid if i["expected"] == "НЕДОСТАТНЬО ДОКАЗІВ"),
                                        sum(i["expected"] == "НЕДОСТАТНЬО ДОКАЗІВ" for i in valid)),
        "matrix": {e: dict(c) for e, c in matrix.items()},
        "by_category": dict(by_cat), "risk_coverage": risk, "risk_points": len(points),
        "confident_wrong": [{"id": i["id"], "text": "" if redact else i["text"], "expected": i["expected"], "got": i["got"]} for i in wrong_conf],
        "problems": [{"id": i["id"], "got": i["got"], "error": (i["row"] or {}).get("error")}
                     for i in items if i["got"] not in VERDICTS],
    }


def pct(s) -> str:
    if s["p"] is None:
        return "—"
    return f"{s['p'] * 100:.0f} % ({s['k']}/{s['n']}), 95 % ДІ {s['lo'] * 100:.0f}–{s['hi'] * 100:.0f} %"


def render(m: dict, expected_path="", results_path="") -> str:
    L = ["# Sieve: результати на розміченому наборі", "",
         f"Набір: `{expected_path}` · результати: `{results_path}`", "",
         f"Тверджень у наборі: {m['n_items']}; оцінено: {m['n_valid']}; помилок запуску: {m['n_error']}; "
         f"без результату: {m['n_no_result']}; без виділених тверджень: {m['n_no_claims']}.", ""]
    if m["n_valid"] < 200:
        L += [f"> **Вибірка мала ({m['n_valid']}).** Інтервали широкі: різниці в кілька пунктів нічого не доводять, "
              "а позначка «не калібровано» для порогів лишається (див. bench/README.md).", ""]
    L += ["## Головні показники", "",
          "| Показник | Значення |", "|---|---|",
          f"| Покриття (упевнений вердикт серед усіх оцінених) | {pct(m['coverage'])} |",
          f"| Покриття на твердженнях з визначеною відповіддю (правда/хиба) | {pct(m['coverage_decidable'])} |",
          f"| Точність упевнених вердиктів | {pct(m['accuracy_confident'])} |",
          f"| **Впевнені помилки** (серед усіх оцінених) | {pct(m['confident_error_rate'])} |",
          f"| Збіг з очікуваним (усі чотири вердикти) | {pct(m['exact_match'])} |",
          f"| Те саме, лише для позначок із високою певністю | {pct(m['exact_match_high_confidence_labels'])} |",
          f"| «Недостатньо доказів» там, де це очікувалось | {pct(m['abstains_when_expected'])} |", ""]
    L += ["## Матриця помилок (рядок — очікуване, стовпець — отримане)", "",
          "| очікуване \\ отримане | " + " | ".join(VERDICTS) + " |", "|---|" + "---|" * len(VERDICTS)]
    for e in VERDICTS:
        L.append(f"| {e} | " + " | ".join(str(m["matrix"].get(e, {}).get(g, 0)) for g in VERDICTS) + " |")
    L += ["", "## За категоріями", "", "| Категорія | Тверджень | Збіг | Впевнені помилки |", "|---|---|---|---|"]
    for cat, c in sorted(m["by_category"].items()):
        L.append(f"| {cat} | {c['n']} | {c['exact']} | {c['confident_wrong']} |")
    L += ["", "## Ризик і покриття", "",
          f"Лише твердження з відомою відповіддю й одним перевіреним твердженням ({m['risk_points']}). "
          "Упевненість — P(хибне) з L9, вона не калібрована. Показано частку помилок серед найупевненіших.", "",
          "| Покриття | Тверджень | Помилок | Частка помилок |", "|---|---|---|---|"]
    for r in m["risk_coverage"]:
        L.append(f"| {r['coverage'] * 100:.0f} % | {r['n']} | {r['errors']} | "
                 + ("—" if r["p"] is None else f"{r['p'] * 100:.0f} % (95 % ДІ {r['lo'] * 100:.0f}–{r['hi'] * 100:.0f} %)") + " |")
    L += ["", "## Впевнені помилки (розбирати першими)", ""]
    L += [f"- `{w['id']}` очікувалось {w['expected']}, отримано {w['got']}" + (f": {w['text']}" if w["text"] else "")
          for w in m["confident_wrong"]] \
        or ["Немає."]
    if m["problems"]:
        L += ["", "## Не оцінено", ""] + [f"- `{p['id']}`: {p['got']}" + (f" ({p['error']})" if p["error"] else "")
                                         for p in m["problems"]]
    return "\n".join(L) + "\n"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--report", help="записати звіт у Markdown")
    ap.add_argument("--json", help="записати показники у JSON")
    ap.add_argument("--redact", action="store_true",
                    help="без текстів тверджень у звіті й JSON (лише id): для прихованого набору, звіт можна показувати")
    a = ap.parse_args(argv)
    m = evaluate(read_jsonl(a.expected), read_jsonl(a.results), redact=a.redact)
    text = render(m, a.expected, a.results)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
