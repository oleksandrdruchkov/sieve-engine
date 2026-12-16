"""
Перевірка формату прихованого набору БЕЗ показу його вмісту: друкує лише кількості й id рядків із проблемами.

    python3 bench/check_hidden.py bench/hidden/hidden.jsonl [--dev bench/dev.jsonl]

Помилки (код виходу 1) — файл не придатний: не JSON, немає поля, невідомий вердикт, дубльований id чи текст.
Попередження — набір придатний, але слабкий: мало тверджень, перекіс вердиктів, збіг тексту з dev-набором.
Нічого не надсилається в мережу. Тексти тверджень не друкуються.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

VERDICTS = ("ПІДТВЕРДЖЕНО", "СПРОСТОВАНО", "НЕДОСТАТНЬО ДОКАЗІВ", "НЕ ПЕРЕВІРЯЄТЬСЯ")
REQUIRED = ("id", "text", "expected", "category", "time_dependent", "label_confidence", "split")
CATEGORIES = {"після відсічення": (30, 35), "підступне": (15, None), "проста правда й хиба": (20, None),
              "складене": (8, None), "недостатньо доказів": (10, None), "норма чи думка": (8, None),
              "арифметика й одиниці": (8, None)}
MIN_ITEMS = 100


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def check(rows_raw, dev_texts=()):
    """rows_raw: [(номер_рядка, текст_рядка)]. -> (errors, warnings, summary); у повідомленнях лише номери рядків і id."""
    errors, warnings, rows = [], [], []
    for n, line in rows_raw:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            errors.append(f"рядок {n}: не JSON")
            continue
        if not isinstance(row, dict):
            errors.append(f"рядок {n}: очікувався об'єкт JSON")
            continue
        row["_n"] = n
        rows.append(row)
    seen_id, seen_text = {}, {}
    dev_norm = {norm(t) for t in dev_texts}
    overlap = []
    for r in rows:
        n, rid = r["_n"], r.get("id", "?")
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            errors.append(f"рядок {n} ({rid}): немає полів {', '.join(missing)}")
            continue
        if not isinstance(r["text"], str) or len(r["text"].split()) < 3:
            errors.append(f"рядок {n} ({rid}): text порожній або надто короткий")
        if r["expected"] not in VERDICTS:
            errors.append(f"рядок {n} ({rid}): expected має бути одним із {', '.join(VERDICTS)}")
        if r["label_confidence"] not in ("high", "medium"):
            errors.append(f"рядок {n} ({rid}): label_confidence має бути high або medium")
        if r["split"] != "hidden":
            errors.append(f"рядок {n} ({rid}): split має бути hidden")
        if not isinstance(r["time_dependent"], bool):
            errors.append(f"рядок {n} ({rid}): time_dependent має бути true або false")
        if r["id"] in seen_id:
            errors.append(f"рядок {n}: id {rid} уже є в рядку {seen_id[r['id']]}")
        seen_id.setdefault(r["id"], n)
        if isinstance(r["text"], str):
            key = norm(r["text"])
            if key in seen_text:
                errors.append(f"рядок {n} ({rid}): текст повторює рядок {seen_text[key]}")
            seen_text.setdefault(key, n)
            if key in dev_norm:
                overlap.append(rid)
        if not r.get("basis"):
            warnings.append(f"рядок {n} ({rid}): немає basis (де ви перевірили відповідь)")
    if overlap:
        warnings.append(f"збігаються з dev-набором (моделі їх бачили): {', '.join(map(str, overlap[:10]))}"
                        + (f" та ще {len(overlap) - 10}" if len(overlap) > 10 else ""))
    ok = [r for r in rows if r.get("expected") in VERDICTS]
    by_exp, by_cat = Counter(r["expected"] for r in ok), Counter(r.get("category", "?") for r in ok)
    if len(ok) < MIN_ITEMS:
        warnings.append(f"тверджень {len(ok)}, а потрібно щонайменше {MIN_ITEMS}")
    for v, c in by_exp.items():
        if len(ok) and c / len(ok) > 0.45:
            warnings.append(f"перекіс: {v} становить {c / len(ok) * 100:.0f} % (бажано не більше 45 %)")
    for v in VERDICTS:
        if not by_exp.get(v):
            warnings.append(f"немає жодного рядка з вердиктом {v}")
    for cat, (lo, hi) in CATEGORIES.items():
        c = by_cat.get(cat, 0)
        if c < lo:
            warnings.append(f"категорія «{cat}»: {c}, а бажано щонайменше {lo}")
        elif hi and c > hi:
            warnings.append(f"категорія «{cat}»: {c}, а бажано не більше {hi}")
    for cat in by_cat:
        if cat not in CATEGORIES:
            warnings.append(f"невідома категорія «{cat}» ({by_cat[cat]}): допустимі {', '.join(CATEGORIES)}")
    td = sum(1 for r in ok if r.get("time_dependent") is True)
    med = sum(1 for r in ok if r.get("label_confidence") == "medium")
    if len(ok) and med / len(ok) > 0.15:
        warnings.append(f"спірних позначок (medium) {med} з {len(ok)}; бажано до 15 %")
    summary = {"n": len(ok), "by_expected": dict(by_exp), "by_category": dict(by_cat), "time_dependent": td,
               "medium": med, "dev_overlap": len(overlap)}
    return errors, warnings, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--dev", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev.jsonl"))
    a = ap.parse_args(argv)
    with open(a.path, encoding="utf-8") as f:
        raw = list(enumerate(f.read().splitlines(), 1))
    dev = []
    if os.path.exists(a.dev):
        with open(a.dev, encoding="utf-8") as f:
            dev = [json.loads(line)["text"] for line in f if line.strip()]
    errors, warnings, s = check(raw, dev)
    print(f"Тверджень: {s['n']}; залежних від часу: {s['time_dependent']}; спірних позначок: {s['medium']}")
    print("За очікуваним: " + ", ".join(f"{k} {v}" for k, v in sorted(s["by_expected"].items())))
    print("За категоріями: " + ", ".join(f"{k} {v}" for k, v in sorted(s["by_category"].items())))
    for e in errors:
        print("ПОМИЛКА:", e)
    for w in warnings:
        print("Попередження:", w)
    print("Підсумок: " + ("файл придатний" if not errors else f"{len(errors)} помилок, виправте їх")
          + (f"; попереджень {len(warnings)}" if warnings else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
