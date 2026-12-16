import json
import traceback

import streamlit as st

import engine as eng
import fact_route as fr
import llm_providers as llm

import truth_seeker_fidelity as fid
from sieve_pipeline import (consent_from_answers,
                            pick_questions, attack_report, condition_conflicts, confirm,
                            describe_mutation, judge_verdicts_from, plan_nodes, HOLDS_UA, ROLE_UA)

st.set_page_config(page_title="Sieve Engine: Workbench", page_icon="⚖️", layout="wide")
st.title("⚖️ Sieve Engine: Інтерактивний Аудит Гіпотез")
st.caption("Детерміноване Сито логічного виведення та захисту бізнес-вимог від ерозії")

# ==================== Ініціалізація ====================
def secret(name):
    try:
        return st.secrets.get(name)  # локально без secrets.toml `in st.secrets` падає
    except Exception:
        return None


KEYS = {"groq": secret("GROQ_API_KEY"), "nvidia": secret("NVIDIA_API_KEY")}
# Gemini — не суддя, а лише пошук джерел у гілці фактів (Google Search)
SEARCH_KEY = secret("GEMINI_API_KEY")
SEARCH_MODEL = eng.SEARCH_MODEL
MODELS = eng.MODELS
LABEL = {"groq": "Groq", "nvidia": "NVIDIA"}
available = [p for p in llm.PROVIDERS if KEYS[p]]
client = bool(available)
if not KEYS["groq"]:
    st.warning("⚠️ Не налаштовано GROQ_API_KEY у вкладці Secrets.")
if not KEYS["nvidia"]:
    st.caption("ℹ️ Додайте NVIDIA_API_KEY у Secrets, щоб атакувати й перевіряти іншою моделлю, ніж будує граф.")
else:
    st.caption("ℹ️ Безкоштовний доступ NVIDIA — лише для тестування. Не вводьте персональні чи конфіденційні дані.")

for key, default in {"graph_state": None, "analysis_complete": False, "run_log": [], "fact_state": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ==================== Допоміжні функції ====================
# extract_json / normalize_graph винесено в sieve_pipeline.py (тестується в test_pipeline.py)


def log(kind, text):
    st.session_state.run_log.append((kind, text))


# ==================== ПАНЕЛЬ ВВЕДЕННЯ ====================
st.subheader("📋 Конфігурація аналізу")


def pick_model(title, key, prefer):
    """Постачальник і модель для однієї ролі; prefer — бажаний постачальник, якщо для нього є ключ."""
    opts = available or ["groq"]
    c1, c2 = st.columns(2)
    with c1:
        prov = st.selectbox(f"{title}: постачальник", opts, index=opts.index(prefer) if prefer in opts else 0,
                            format_func=LABEL.get, key=f"{key}_prov")
    with c2:
        name = st.selectbox(f"{title}: модель", MODELS[prov], index=0, key=f"{key}_model")
    return prov, name


other = "nvidia" if "nvidia" in available else "groq"
st.caption("Роль кожної моделі окремо: незалежна модель для атаки й перевірки зменшує ризик, "
           "що помилки графа підтвердить та сама модель.")
active_model = pick_model("Граф і класифікація", "m_build", "groq")
attack_model = pick_model("Red Team", "m_attack", other)
verify_model = pick_model("Перевірка змінених тверджень", "m_verify", other)
if attack_model == active_model:
    st.caption("⚠️ Red Team — та сама модель, що будує граф: її помилки можуть самі себе підтвердити.")
col_temp, col_max = st.columns(2)
with col_temp:
    temperature = st.slider("Температура атаки (дослідницькість):", 0.0, 1.0, 0.5)
with col_max:
    max_nodes = st.number_input("Макс. вузлів для атаки:", 1, 30, 8)
    # температура діє лише на атаку; декомпозиція завжди 0.1

st.divider()
st.subheader("🎯 Гіпотеза для аналізу")
user_hypothesis = st.text_area(
    "Введіть вашу гіпотезу, план або ситуацію (широкий діапазон):",
    height=150,
    placeholder="Приклад: Сервіс платежів на Go+Postgres, Redis-кеш для ідемпотентності, p99<50ms, бюджет $400/міс...",
)

st.divider()
st.subheader("🔥 Параметри Red Team атаки")
st.caption("Red Team бачить гіпотезу, усі вимоги і твердження вузла; відповідає українською, "
           "не вигадує джерел і пропонує мутацію, яку сито перевіряє на поступки.")
attack_focus = st.text_area(
    "Фокус атаки (необов'язково):",
    height=100,
    placeholder="Напр.: перевір кожне число на реалістичність для Дубліна і порахуй найгірший сценарій",
)

st.divider()
col_btn_run, col_btn_clear = st.columns([3, 1])
with col_btn_run:
    btn_run_analysis = st.button("▶️ Запустити Повний Аналіз (Decompose + Red Team + Sieve)", type="primary", use_container_width=True)
with col_btn_clear:
    btn_clear = st.button("🔄 Очистити", use_container_width=True)
mode = st.radio("Що перевіряти:", ("Автоматично", "План", "Факти"), horizontal=True, key="mode",
                help="План — мета і спосіб її досягти (Red Team, поступки, Gate). Факти — твердження про світ: "
                     "кожне перевіряється за джерелами з пошуку Google, а цитати — на самих сторінках.")
force_plan = mode == "План"


def reset_choices():
    for k in [k for k in st.session_state.keys() if k.startswith(("ok_", "conf_"))]:
        del st.session_state[k]


if btn_clear:
    st.session_state.graph_state = None
    st.session_state.analysis_complete = False
    st.session_state.run_log = []
    st.session_state.fact_state = None
    reset_choices()
    st.rerun()

# ==================== Рушій (engine.py): вся оркестрація без Streamlit ====================
DECISIONS = eng.DECISIONS   # питання «так / ні / не знаю» про зміну плану


def make_engine(status=None):
    return eng.Engine(KEYS, {"build": active_model, "attack": attack_model, "verify": verify_model},
                      search_key=SEARCH_KEY, search_model=SEARCH_MODEL, temperature=temperature,
                      max_nodes=int(max_nodes), status=status)



# ==================== ОСНОВНИЙ ПОТІК ====================
if btn_run_analysis:
    st.session_state.run_log = []
    st.session_state.graph_state = None
    st.session_state.analysis_complete = False
    st.session_state.fact_state = None
    reset_choices()

    if not client:
        st.error("❌ Налаштуйте GROQ_API_KEY або NVIDIA_API_KEY у Secrets перед запуском.")
    elif not user_hypothesis.strip():
        st.error("❌ Введіть текст гіпотези перед аналізом.")
    else:
        with st.status("⏳ Аналіз...", expanded=True) as box:
            result = make_engine(lambda text: box.update(label=text)).run(user_hypothesis, mode, attack_focus)
            box.update(label="✅ Аналіз завершено", state="complete", expanded=False)
        st.session_state.run_log = list(result.log)
        st.session_state.fact_state = result.facts
        st.session_state.graph_state = result.plan
        st.session_state.analysis_complete = result.plan is not None


# ==================== ЖУРНАЛ ЗАПУСКУ ====================
for kind, text in st.session_state.run_log:
    if kind == "code":
        with st.expander("Деталі (сира відповідь / traceback)"):
            st.code(text)
    else:
        getattr(st, kind)(text)

# ==================== РЕЗУЛЬТАТИ: ФАКТИ ====================
facts_state = st.session_state.fact_state
if facts_state:
    st.divider()
    st.subheader("🔎 Перевірка фактів")
    st.caption(f"Пошук: Google Search у {facts_state['model']}. Доказ рахується лише тоді, коли застосунок сам "
               f"знайшов цитату на сторінці (T3). Для вердикту потрібні щонайменше 3 незалежні домени; "
               "поріг не калібровано.")
    icon = {"ПІДТВЕРДЖЕНО": "✅", "СПРОСТОВАНО": "❌", "НЕДОСТАТНЬО ДОКАЗІВ": "🟡",
            "НЕ ПЕРЕВІРЯЄТЬСЯ": "⚪", "ПОМИЛКА ПОШУКУ": "⚠️"}
    summary = fr.fact_summary(facts_state["checks"])
    if summary:
        st.markdown("**Підсумок:** " + " · ".join(f"{icon.get(v, '')} {v.lower()}: {n}" for v, n in summary.items()))
    if summary.get("ПОМИЛКА ПОШУКУ"):
        st.caption("⚠️ Для частини тверджень пошук не відповів (навіть після повтору). Запустіть ще раз.")
    st.download_button("📥 Завантажити звіт перевірки фактів", key="dl_facts", file_name="sieve_facts.md",
                       data=fr.fact_report(facts_state.get("text", ""), facts_state["checks"], facts_state["model"],
                                           facts_state.get("created", ""), facts_state.get("warnings", ())))
    for chk in facts_state["checks"]:
        c = chk.claim
        p = f" · P(хибне) {chk.p_false * 100:.0f}%" if chk.p_false is not None else ""
        with st.expander(f"{icon.get(chk.verdict, '')} {c['claim_id']}: {c['statement']} — {chk.verdict}{p}",
                         expanded=c["kind"] in ("FACT", fr.MATH)):
            if not c["quote_in_text"]:
                st.caption("🔎 Цього формулювання немає у вашому тексті — перевірте, чи модель правильно його зрозуміла.")
            for w in chk.warnings:
                st.caption(f"ℹ️ {w}")
            if c["kind"] == fr.MATH:
                st.caption("🧮 Арифметика: результат обчислено застосунком (детерміновано), джерела не потрібні.")
            if c["kind"] == "FACT" and not chk.evidence and chk.verdict != "ПОМИЛКА ПОШУКУ":
                st.write("Джерел, які пройшли перевірку, немає.")
            for e in chk.evidence:
                mark = "✅ цитату знайдено на сторінці" if e.get("verified") else f"❌ {e.get('reason', '')}"
                stance = {"SUPPORTS": "підтверджує", "REFUTES": "спростовує", "UNCLEAR": "не вирішує"}[e["stance"]]
                st.markdown(f"- **{stance}** · [{e['title'] or e['domain']}]({e['url']}) · {mark}  \n  _«{e['quote']}»_")

# ==================== РЕЗУЛЬТАТИ ====================
state = st.session_state.graph_state
if st.session_state.analysis_complete and state and state.get("sieve"):
    run = state["sieve"]
    req_by_id = {r["id"]: r for r in state["requirements"]}
    # Fidelity перераховується при кожній зміні галочок (це дешево і детерміновано)
    confirmed = [rid for rid in req_by_id if st.session_state.get(f"conf_{rid}")]
    reqs = confirm(state["requirements"], confirmed)
    # Умови мутацій, що суперечать критеріям вимог, — детермінований висновок для судді fidelity
    cond_conflicts = condition_conflicts(state["requirements"], state["graph_0"], run.graph_n)
    verdicts = judge_verdicts_from(cond_conflicts)
    # Зачеплені мутаціями MUST без вердикту судді: людина-суддя підтверджує, що вимога збережена
    for rid in req_by_id:
        if rid not in verdicts and st.session_state.get(f"keep_{rid}"):
            verdicts[rid] = {"status": "PRESERVED", "quote": "підтверджено користувачем"}
    try:
        probe = fid.fidelity(reqs, state["graph_0"], run.graph_n, run.ledger, judge_verdicts=verdicts)
        approved = {c["concession_id"] for c in probe.concessions if st.session_state.get(f"ok_{c['concession_id']}")}
        approved |= consent_from_answers(run, probe.concessions)
        res = fid.fidelity(reqs, state["graph_0"], run.graph_n, run.ledger, approved=approved, judge_verdicts=verdicts)
    except Exception as e:
        st.error(f"❌ Помилка в fid.fidelity: {type(e).__name__}: {e}")
        st.code(traceback.format_exc())
        st.stop()

    st.divider()
    st.subheader("📊 Результати Аналізу")
    gate_val = res.gate["result"]
    impossible = [c for c in state.get("req_conflicts", []) if c["source"] == "CHECKED"
                  and req_by_id[c["a"]]["priority"] == req_by_id[c["b"]]["priority"] == "MUST"]
    for c in impossible:
        st.error(f"⛔ MUST-вимоги {c['a']} і {c['b']} несумісні: {c['reason']}. Такий план не може виконатися "
                 "повністю — спершу змініть одну з вимог.")
    if run.lost:
        st.error(f"⛔ Після мутацій не лишилося жодного твердження для MUST-вимог: {', '.join(run.lost)}. "
                 "P(успіх) = 0: план більше не веде до мети.")
    c1, c2, c3 = st.columns(3)
    c1.metric("P(успіх) плану", f"{run.p_end * 100:.1f}%", f"{(run.p_end - run.p_start) * 100:+.1f}% після мутацій")
    c2.metric("Сито Здорового Глузду (Gate)", gate_val)
    c3.metric("Alignment Score", f"{res.alignment_score * 100:.1f}%")
    st.caption(f"P(успіх) до атак з урахуванням відкритих ризиків: {run.p_start * 100:.1f}%. "
               "Оцінки ймовірностей дає LLM (рівень доказів T4) — це орієнтир, а не перевірений факт.")
    if gate_val != "PASS" and gate_val != "PASS_WITH_CONSENT":
        st.caption("P(успіх) рахується для плану ПІСЛЯ мутацій. Поки Gate не пройдено, цей план "
                   "не відповідає вашим вимогам, тож число стосується іншого, послабленого плану.")
    if run.unverified:
        st.caption(f"Змінені, але повторно не перевірені вузли: {', '.join(run.unverified)} — ризик лишився як був.")

    if gate_val == "FAIL":
        st.error("❌ План відхилено: мутації послаблюють MUST-вимоги, і ви цього не погодили.")
    elif gate_val == "NEEDS_REVIEW":
        st.warning("🟡 Потрібна перевірка: підтвердьте вимоги нижче або перегляньте зачеплені вимоги.")
    elif not state["attacks"]:
        st.warning("🟡 Жодного твердження не перевірено — «пройшов» тут нічого не означає.")
    elif gate_val == "PASS_WITH_CONSENT":
        st.success("✅ План пройшов із вашою згодою на поступки.")
    else:
        st.success("✅ План пройшов без поступок.")
    if run.questions:
        st.warning("❓ Є питання про зміни плану без відповіді (нижче). Поки ви не відповіли, висновок "
                   "стосується плану без запропонованих змін, а ризик, який їх спричинив, лишається відкритим.")
    for r in res.gate.get("reasons", []):
        st.markdown(f"- **{r.get('rule', '?')}** ({r.get('requirement_id', '')}): {r.get('detail', '')}")

    # --- Конфлікти
    for c in cond_conflicts:
        st.error(f"⛔ Мутація у {c['node_id']} суперечить вимозі {c['requirement_id']}: умова «{c['condition']}» "
                 f"несумісна з «{c['criterion']}». Сито вважає {c['requirement_id']} відкинутою (DROPPED).")
    rc = state.get("req_conflicts", [])
    if rc:
        st.divider()
        st.subheader("⚠️ Вимоги, що можуть суперечити одна одній")
        for c in rc:
            tag = "перевірено застосунком" if c["source"] == "CHECKED" else "оцінка моделі (T4), перевірте самі"
            ta, tb = req_by_id[c["a"]]["text"], req_by_id[c["b"]]["text"]
            st.warning(f"**{c['a']}** «{ta}» ↔ **{c['b']}** «{tb}»: {c['reason']} _({tag})_")

    # --- Питання до користувача (фаза 2)
    answered = state.setdefault("answered", {})
    open_qs = [q for q in pick_questions(state["graph_0"], state["attacks"], state["requirements"], run, limit=3 + len(answered))
               if q["id"] not in answered][:3]
    if open_qs:
        st.divider()
        st.subheader("❓ Питання до вас")
        st.caption("Сито не вгадує те, що знаєте лише ви. Про власні обставини ваша відповідь — факт; "
                   "про світ — ні: там потрібне джерело (режим «Факти»). «Не знаю» — нормальна відповідь.")
        for q in open_qs:
            if q["kind"] in DECISIONS:
                st.radio(("🔒 " if q["kind"] == "RELAX_CONSTRAINT" else "🧭 ") + q["text"], ("Не знаю", "Так", "Ні"), horizontal=True, key=f"ans_{q['id']}")
            else:
                st.text_input(f"🙋 {q['node_id']}: {q['text']}", key=f"ans_{q['id']}",
                              placeholder="Ваша відповідь або «не знаю»")
        if st.button("🔁 Перерахувати з відповідями", type="primary"):
            to_attack = set()
            for q in open_qs:
                ans = str(st.session_state.get(f"ans_{q['id']}") or "").strip()
                if not ans or ans.lower() in ("не знаю", "незнаю"):
                    continue
                answered[q["id"]] = ans
                if q["kind"] in DECISIONS:
                    if ans == "Так":
                        state.setdefault("allow_relax", set()).add(q["id"])
                    elif ans == "Ні":
                        # відмова — теж знання: Red Team шукатиме інший спосіб
                        state.setdefault("answers", {}).setdefault(q["node_id"], []).append(
                            (q["text"], "Ні, не приймаю — шукай інший спосіб"))
                        to_attack.add(q["node_id"])
                else:
                    state.setdefault("answers", {}).setdefault(q["node_id"], []).append((q["text"], ans))
                    to_attack.add(q["node_id"])
            engine = make_engine()
            for nid in sorted(to_attack):
                with st.spinner(f"⏳ Атакую {nid} з урахуванням ваших відповідей..."):
                    engine.attack_node(state, nid)
            with st.spinner("⏳ Перевіряю змінені твердження..."):
                engine.reattack_changed(state, sorted(to_attack))
            engine.compute_sieve(state)
            st.session_state.run_log.extend(engine.log_items)
            if state.get("sieve"):
                log("info", f"🔁 Перераховано з вашими відповідями: застосовано мутацій — {len(state['sieve'].applied)}"
                            + (f", повторно атаковано: {', '.join(sorted(to_attack))}" if to_attack else "") + ".")
            st.session_state.graph_state = state
            st.rerun()
    if answered:
        with st.expander(f"Висновки спираються на ваші відповіді ({len(answered)})"):
            for nid, pairs in sorted(state.get("answers", {}).items()):
                for qq, aa in pairs:
                    st.markdown(f"- **{nid}** · {qq} — _{aa}_")
            for nid in run.relaxed or []:
                st.markdown(f"- **{nid}** · змінено за вашою згодою: "
                            + describe_mutation(state["graph_0"][nid], run.graph_n.get(nid)))

    # --- Поступки
    st.divider()
    st.subheader("🤝 Поступки (ціна реалістичнішого плану)")
    if not res.concessions:
        st.write("Мутації не послабили жодної вимоги.")
    for c in res.concessions:
        rtext = req_by_id.get(c["requirement_id"], {}).get("text", "")
        dp = f" · ΔP {c['delta_p'] * 100:+.1f}%" if "delta_p" in c else ""
        line = f"**{c['requirement_id']} [{c['priority']}]** {rtext}: {fid._describe(c)}{dp}"
        if c["needs_user_decision"]:
            st.checkbox(f"Погоджуюсь — {line}", key=f"ok_{c['concession_id']}")
        else:
            note = " (запас, на вимогу не впливає)" if c["effect_on_requirement"] == "NONE" else ""
            st.markdown(f"- {line}{note}")

    # --- Зачеплені MUST без вердикту судді
    pending = [it["requirement_id"] for it in res.requirements
               if it.get("judge_pending") and req_by_id[it["requirement_id"]]["priority"] == "MUST"]
    pending += [rid for rid in req_by_id if st.session_state.get(f"keep_{rid}") and rid not in pending]
    if pending:
        st.divider()
        st.subheader("⚖️ Чи збережено вимоги, які змінили мутації?")
        st.caption("Сито бачить, що вузли цих вимог змінено, але не може саме вирішити, чи зміст збережено.")
        for rid in sorted(set(pending)):
            st.checkbox(f"{rid}: «{req_by_id[rid]['text']}» — після змін вимога досі виконується", key=f"keep_{rid}")

    # --- Підтвердження виведених MUST
    inferred = [r for r in state["requirements"] if r["priority"] == "MUST" and r["source"] != "USER_STATED"]
    if inferred:
        st.divider()
        st.subheader("✅ Підтвердіть вимоги, які модель вивела сама")
        for r in inferred:
            crit = "; ".join(f"{q['metric']} {q['comparator']} {q['value']:g} {q['unit']}" for q in r["criteria"])
            st.checkbox(f"{r['id']}: {r['text']}" + (f" ({crit})" if crit else ""), key=f"conf_{r['id']}")

    # --- Вимоги
    st.divider()
    st.subheader("📋 Вимоги та їх покриття")
    for it in res.requirements:
        status = it["status"]
        color = {"PRESERVED": "green", "WEAKENED": "orange"}.get(status, "red")
        st.markdown(f"**[{it['priority']}] {req_by_id[it['requirement_id']]['text']}** — "
                    f":{color}[{status}] (Покриття: {it['coverage'] * 100:.0f}%)")

    # --- Red Team
    st.divider()
    st.subheader("🔥 Red Team Аналіз")
    ids = list(state["attacks"])
    if ids:
        bad_math = sum(len(state["attacks"][n].get("arithmetic_errors", [])) for n in ids)
        if bad_math:
            st.error(f"🧮 У відповідях Red Team знайдено помилок у розрахунках: {bad_math}. "
                     "Перевірте мутації на позначених вкладках, перш ніж погоджувати поступки.")
        tabs = st.tabs([f"{nid}{' 🔎' if state['graph_0'][nid].get('source') != 'USER_STATED' else ''}"
                        f"{' ✎' if nid in run.applied else ''}"
                        f"{' 🧮' if state['attacks'][nid].get('arithmetic_errors') else ''}" for nid in ids])
        for idx, (tab, nid) in enumerate(zip(tabs, ids)):
            a, node = state["attacks"][nid], state["graph_0"][nid]
            with tab:
                st.markdown(f"**Твердження:** {node['statement']}")
                if node.get("source") != "USER_STATED":
                    st.caption("🔎 Виведено моделлю: у вашому тексті цього немає. Перевірте, чи план справді це передбачає.")
                prior = (f"у P(успіх) входить лише апріорна оцінка моделі q = {node['q']:g}"
                         if nid in plan_nodes(state["graph_0"]) and node.get("q") is not None
                         else "у P(успіх) не входить")
                if a.get("relevance") == "NONE":
                    st.caption(f"📎 Red Team: на вимоги плану не впливає — не атаковано; ризик не рахується, {prior}.")
                elif a.get("relevance_conflict"):
                    st.warning(f"⚠️ Не перевірено: {a['relevance_conflict']}. Ризик не оцінено, {prior}. "
                               "Повторіть атаку на цей вузол.")
                elif a.get("p_attack") is not None:
                    st.caption(f"Ризик для плану через цей вузол (оцінка LLM, T4): {a['p_attack'] * 100:.0f}%")
                if a.get("node_role") or a.get("claim_holds"):
                    st.caption(f"Роль вузла: {ROLE_UA.get(a.get('node_role'), 'не вказано')}; "
                               f"твердження за аналізом: {HOLDS_UA.get(a.get('claim_holds'), 'не вказано')}")
                if a.get("stance_conflict"):
                    st.error(f"⚠️ Неузгоджено: {a['stance_conflict']}. Мутацію з цієї атаки не застосовано.")
                st.info(a["analysis"] or "—")
                for e in a.get("arithmetic_errors", []):
                    actual = f"{e['actual']:,.2f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")
                    st.error(f"🧮 Помилка в розрахунку: «{e['expression']}» — насправді {actual}")
                if a.get("facts"):
                    st.markdown("**Факти, на які спирається аналіз** (джерело вказала модель, застосунок не перевіряв):")
                    for f in a["facts"]:
                        st.markdown(f"- {f['text']} — _{f['basis']}_")
                if a.get("assumptions"):
                    st.markdown("**Припущення (перевірити):**")
                    for x in a["assumptions"]:
                        st.markdown(f"- {x}")
                if a.get("requirement_issue"):
                    ri = a["requirement_issue"]
                    st.warning(f"Зауваження до вимоги {ri['requirement_id']}: {ri['issue']}")
                if a.get("alternatives"):
                    st.markdown("**Інші способи (рішення за вами):**")
                    for x in a["alternatives"]:
                        st.markdown(f"- {x}")
                if a.get("answers"):
                    st.markdown("**Ваші відповіді (висновок спирається на них):**")
                    for qq, aa in a["answers"]:
                        st.markdown(f"- {qq} — _{aa}_")
                if nid in run.applied:
                    st.warning("Мутація: " + describe_mutation(node, run.graph_n.get(nid)))
                    ra = state.get("reattacks", {}).get(nid)
                    if ra and ra.get("p_attack") is not None:
                        st.caption(f"Повторна атака на змінене твердження: ризик для плану {ra['p_attack'] * 100:.0f}%. "
                                   + (ra.get("analysis") or "")[:400])
                elif nid in (run.blocked or {}):
                    st.error("Мутацію не застосовано: " + run.blocked[nid])
                elif a.get("mutation"):
                    st.caption("Запропонована мутація нічого не змінює у вузлі — не застосовано.")
                for w in a.get("warnings", []):
                    st.caption(f"⚠️ {w}")
                st.download_button("📥 Завантажити звіт атаки", key=f"dl_{idx}", file_name=f"redteam_{nid}.md",
                                   data=attack_report(node, a, run))

    with st.expander("Звіт сита і Ledger мутацій"):
        st.code(fid.render_tradeoffs(res, reqs))
        st.download_button("📥 Ledger (JSON)", key="dl_ledger", file_name="sieve_ledger.json",
                           data=json.dumps(run.ledger, ensure_ascii=False, indent=2))
