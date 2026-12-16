"""
Запуск app.py у Streamlit AppTest з підставними моделлю, пошуком і сторінками (без мережі):
перевіряє, що інтерфейс після винесення оркестрації в engine.py працює для фактів і для плану.
Запуск:  python3 test_app.py   (потрібен streamlit, див. requirements.txt)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAILS = []


def expect(name, cond, detail=""):
    print(("   ✓ " if cond else "   ✗ ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    print("streamlit не встановлено — пропущено")
    sys.exit(0)

import fact_route as fr  # noqa: E402
import llm_providers as llm  # noqa: E402

from testkit import PAGE, SEARCH_RESP, fake_chat  # noqa: E402


llm.chat = fake_chat
fr.gemini_search = lambda key, model, prompt, **k: SEARCH_RESP
fr.http_fetch = lambda url: (url, PAGE)


def start():
    at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=60)
    at.secrets["GROQ_API_KEY"] = "test"
    at.secrets["GEMINI_API_KEY"] = "test"
    return at.run()


print("A1. Запуск без введеного тексту")
at = start()
expect("застосунок стартує без винятків", not at.exception, str(at.exception))

print("A2. Режим «Факти»")
at = start()
at.text_area[0].set_value("Ейфелеву вежу збудували у 1889 році.")
at.radio(key="mode").set_value("Факти")
at.button[0].click()
at.run()
expect("без винятків", not at.exception, str(at.exception))
fs = at.session_state["fact_state"]
expect("вердикт ПІДТВЕРДЖЕНО у стані сесії", fs and fs["checks"][0].verdict == "ПІДТВЕРДЖЕНО",
       str(fs and fs["checks"][0].verdict))
expect("результат показано на сторінці", any("Перевірка фактів" in str(s.value) for s in at.subheader))

print("A3. Режим «План»")
at = start()
at.text_area[0].set_value("Сервіс платежів: p99<50ms, Redis-кеш")
at.radio(key="mode").set_value("План")
at.button[0].click()
at.run()
expect("без винятків", not at.exception, str(at.exception))
gs = at.session_state["graph_state"]
expect("граф, атака і сито в стані сесії", gs and "n-1" in gs["attacks"] and gs.get("sieve") is not None)
expect("прапорець завершення виставлено", at.session_state["analysis_complete"] is True)

print()
print("Підсумок: " + ("усе пройдено" if not FAILS else f"ПРОВАЛЕНО {len(FAILS)}: " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
