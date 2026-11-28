"""Міні-валідатор підмножини JSON Schema, якою користуються схеми (копія з test_fidelity.py)."""
import json
import os
import re
from datetime import datetime

SCHEMA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_seeker_schemas.json"),
                        encoding="utf-8"))


def resolve(r):
    node = SCHEMA
    for part in r[2:].split("/"):
        node = node[part]
    return node


def check(inst, sch, path="$"):
    if "$ref" in sch:
        return check(inst, resolve(sch["$ref"]), path)
    errs, t = [], sch.get("type")
    if t:
        ok = {"string": isinstance(inst, str),
              "integer": isinstance(inst, int) and not isinstance(inst, bool),
              "number": isinstance(inst, (int, float)) and not isinstance(inst, bool),
              "boolean": isinstance(inst, bool), "object": isinstance(inst, dict),
              "array": isinstance(inst, list), "null": inst is None}[t]
        if not ok:
            return [f"{path}: очікувався {t}"]
    if "enum" in sch and inst not in sch["enum"]:
        errs.append(f"{path}: {inst!r} не з enum")
    if "const" in sch and inst != sch["const"]:
        errs.append(f"{path}: очікувалась константа {sch['const']!r}")
    if isinstance(inst, str):
        if "pattern" in sch and not re.search(sch["pattern"], inst):
            errs.append(f"{path}: не збігається з pattern")
        if len(inst) < sch.get("minLength", 0):
            errs.append(f"{path}: закоротка")
        if sch.get("format") == "date-time":
            try:
                datetime.fromisoformat(inst.replace("Z", "+00:00"))
            except ValueError:
                errs.append(f"{path}: не date-time")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        for k, bad in (("minimum", lambda a, b: a < b), ("maximum", lambda a, b: a > b),
                       ("exclusiveMinimum", lambda a, b: a <= b),
                       ("exclusiveMaximum", lambda a, b: a >= b)):
            if k in sch and bad(inst, sch[k]):
                errs.append(f"{path}: порушено {k}")
    if isinstance(inst, list):
        if len(inst) < sch.get("minItems", 0):
            errs.append(f"{path}: замало елементів")
        if "items" in sch:
            for i, x in enumerate(inst):
                errs += check(x, sch["items"], f"{path}[{i}]")
    if isinstance(inst, dict):
        for r in sch.get("required", []):
            if r not in inst:
                errs.append(f"{path}: відсутнє поле '{r}'")
        props = sch.get("properties", {})
        for k, v in inst.items():
            if k in props:
                errs += check(v, props[k], f"{path}.{k}")
            elif sch.get("additionalProperties") is False:
                errs.append(f"{path}: зайве поле '{k}'")
    for sub in sch.get("allOf", []):
        errs += check(inst, sub, path)
    if "if" in sch and not check(inst, sch["if"], path):
        errs += check(inst, sch["then"], path)
    return errs


def ref(n): return {"$ref": f"#/$defs/{n}"}
