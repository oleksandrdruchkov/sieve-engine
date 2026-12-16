"""
Знімок зовнішніх викликів: запис і відтворення відповідей моделей, пошуку та сторінок.

Навіщо: видача пошуку й тексти сторінок змінюються, відповіді моделей теж. Бенчмарк (Е2) без знімка міряв би
дрейф вебу, а не зміни в логіці. Режими:
  record — викликати справжню функцію й зберегти результат (або помилку) у каталог;
  replay — брати лише з каталогу; відсутній запис — SnapshotMiss (мережа не викликається ніколи);
  off    — нічого не робити (за замовчуванням).

Запис = файл {kind}-{sha256 ключа}.json. Ключ: llm — постачальник, модель, температура, json_mode, повідомлення;
search — промпт і модель пошуку; fetch — адреса. Ключі API в запис не потрапляють.
"""
import hashlib
import json
import os
import time


class SnapshotMiss(RuntimeError):
    """У режимі replay немає запису для цього виклику."""


class ReplayedError(Exception):
    """Відтворена помилка: зберігає ім'я типу й код HTTP, з яких fetch_error_reason будує причину."""

    def __init__(self, type_name, message, status_code=None):
        super().__init__(message)
        self.type_name = type_name
        if status_code:
            self.response = type("Resp", (), {"status_code": status_code})()


def _replayed_error(rec):
    # імена на кшталт ReadTimeout використовує fetch_error_reason («timeout» у назві типу)
    cls = type(rec["error_type"], (ReplayedError,), {})
    return cls(rec["error_type"], rec.get("error", ""), rec.get("status_code"))


def key_hash(kind: str, parts) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(f"{kind}\n{raw}".encode("utf-8")).hexdigest()


class Snapshot:
    def __init__(self, directory=None, mode="off"):
        if mode not in ("off", "record", "replay"):
            raise ValueError(f"невідомий режим знімка: {mode}")
        if mode != "off" and not directory:
            raise ValueError("для record/replay потрібен каталог знімка")
        self.dir, self.mode = directory, mode
        if mode == "record":
            os.makedirs(directory, exist_ok=True)

    def _path(self, kind, parts):
        return os.path.join(self.dir, f"{kind}-{key_hash(kind, parts)}.json")

    def call(self, kind: str, parts, fn):
        """Виконати fn() за правилами режиму. Повертає результат fn або кидає його помилку."""
        if self.mode == "off":
            return fn()
        path = self._path(kind, parts)
        if self.mode == "replay":
            if not os.path.exists(path):
                raise SnapshotMiss(f"немає запису {kind} у знімку: {os.path.basename(path)}")
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            if "error_type" in rec:
                raise _replayed_error(rec)
            return rec["result"]
        t0 = time.time()
        error = None
        try:
            result = fn()
            rec = {"kind": kind, "result": result}
        except Exception as e:  # помилку теж записуємо: відтворення має давати ту саму причину відмови
            error = e
            code = getattr(getattr(e, "response", None), "status_code", None)
            rec = {"kind": kind, "error_type": type(e).__name__, "error": str(e)[:500], "status_code": code}
        rec["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rec["latency_s"] = round(time.time() - t0, 3)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        if error is not None:
            raise error
        return result
