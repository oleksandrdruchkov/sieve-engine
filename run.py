"""
Консольний запускач Sieve без Streamlit: читає твердження з JSONL, пише результати в JSONL.

    python3 run.py --claims claims.jsonl --out results.jsonl [--mode Факти] [--resume]
    python3 run.py --claims claims.jsonl --out results.jsonl --snapshot snap/ --snapshot-mode record
    python3 run.py --claims claims.jsonl --out results.jsonl --snapshot snap/ --snapshot-mode replay   # без мережі

Рядок claims.jsonl: {"id": "t1", "text": "…", "mode": "Факти"}   (mode необов'язковий: «Автоматично», «План», «Факти»)
Ключі беруться зі змінних середовища GROQ_API_KEY, NVIDIA_API_KEY, GEMINI_API_KEY (у replay не потрібні).
Рядок results.jsonl: id, mode, facts (вердикти й докази), plan (P початкове/кінцеве, застосовані мутації),
log, calls (модель, температура, затримка, хеш промпту — без текстів і ключів), error.
"""
import argparse
import json
import os
import sys
import time

import engine as eng
from snapshot import Snapshot


def summarize(result) -> dict:
    facts = None
    if result.facts:
        facts = [{"claim_id": c.claim["claim_id"], "statement": c.claim["statement"], "kind": c.claim["kind"],
                  "verdict": c.verdict, "p_false": c.p_false, "warnings": c.warnings,
                  "evidence": [{"domain": e.get("domain"), "url": e.get("url"), "stance": e.get("stance"),
                                "verified": bool(e.get("verified")), "reason": e.get("reason", "")}
                               for e in c.evidence]} for c in result.facts["checks"]]
    plan = None
    if result.plan:
        sv = result.plan.get("sieve")
        plan = {"requirements": len(result.plan["requirements"]), "nodes": len(result.plan["graph_0"]),
                "attacked": sorted(result.plan["attacks"]),
                "p_start": getattr(sv, "p_start", None), "p_end": getattr(sv, "p_end", None),
                "applied": list(getattr(sv, "applied", None) or [])}
    return {"facts": facts, "plan": plan, "log": [list(x) for x in result.log], "calls": result.calls}


def read_claims(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise SystemExit(f"{path}:{n}: не JSON ({e})")
            if not isinstance(row, dict) or not str(row.get("text", "")).strip():
                raise SystemExit(f"{path}:{n}: потрібен об'єкт із непорожнім полем text")
            row.setdefault("id", f"line-{n}")
            items.append(row)
    ids = [r["id"] for r in items]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: id мають бути унікальними")
    return items


def run_file(claims_path, out_path, make_engine, default_mode="Факти", resume=False, focus="") -> dict:
    """make_engine() -> Engine (новий на кожен рядок: у нього власні журнал і лічильники викликів)."""
    items = read_claims(claims_path)
    done = set()
    if resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    stats = {"total": len(items), "skipped": len(done & {i["id"] for i in items}), "ok": 0, "errors": 0}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)   # напр. bench/runs/ немає в репозиторії
    with open(out_path, "a" if resume else "w", encoding="utf-8") as out:
        for it in items:
            if it["id"] in done:
                continue
            mode = it.get("mode", default_mode)
            row = {"id": it["id"], "mode": mode, "error": None}
            t0 = time.time()
            try:
                row.update(summarize(make_engine().run(it["text"], mode, it.get("focus", focus))))
                stats["ok"] += 1
            except Exception as e:   # один збійний рядок не зупиняє весь прогін
                row["error"] = f"{type(e).__name__}: {e}"
                stats["errors"] += 1
            row["seconds"] = round(time.time() - t0, 2)
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            out.flush()
    return stats


def parse_model(value):
    provider, _, name = value.partition(":")
    if provider not in ("groq", "nvidia") or not name:
        raise argparse.ArgumentTypeError("формат: постачальник:модель, напр. groq:openai/gpt-oss-120b")
    return provider, name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="Факти", choices=eng.MODES)
    ap.add_argument("--resume", action="store_true", help="дописувати в --out, пропускаючи вже пораховані id")
    ap.add_argument("--snapshot", help="каталог знімка викликів (модель, пошук, сторінки)")
    ap.add_argument("--snapshot-mode", default="record", choices=("record", "replay"))
    ap.add_argument("--max-nodes", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--build-model", type=parse_model)
    ap.add_argument("--attack-model", type=parse_model)
    ap.add_argument("--verify-model", type=parse_model)
    ap.add_argument("--focus", default="", help="фокус атаки для режиму плану")
    a = ap.parse_args(argv)

    keys = {"groq": os.environ.get("GROQ_API_KEY"), "nvidia": os.environ.get("NVIDIA_API_KEY")}
    search_key = os.environ.get("GEMINI_API_KEY")
    replay = bool(a.snapshot) and a.snapshot_mode == "replay"
    if not replay and not any(keys.values()):
        raise SystemExit("Потрібен GROQ_API_KEY або NVIDIA_API_KEY (або --snapshot з --snapshot-mode replay).")
    other = "nvidia" if keys["nvidia"] else "groq"
    models = {"build": a.build_model or ("groq", eng.MODELS["groq"][0]),
              "attack": a.attack_model or (other, eng.MODELS[other][0]),
              "verify": a.verify_model or (other, eng.MODELS[other][0])}

    def make():
        snap = Snapshot(a.snapshot, a.snapshot_mode) if a.snapshot else Snapshot()
        return eng.Engine(keys, models, search_key=search_key, temperature=a.temperature,
                          max_nodes=a.max_nodes, snapshot=snap)

    stats = run_file(a.claims, a.out, make, a.mode, a.resume, a.focus)
    print(f"Рядків: {stats['total']}, пропущено (вже є): {stats['skipped']}, готово: {stats['ok']}, "
          f"з помилкою: {stats['errors']}. Результат: {a.out}")
    return 1 if stats["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
