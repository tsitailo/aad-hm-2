"""Plan-and-Execute граф: planner → executor → (hitl | pause) → replanner.

Planner одразу складає список кроків (structured output Plan).
Executor виконує один крок і один tool. Replanner після кожного кроку
повертає ReplanDecision: continue, replan або finish.
Стан пишеться у файл agent_state.db через SqliteSaver, тому процес можна
зупинити і продовжити з тим самим thread_id.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from hitl import RISKY_TOOLS, make_hitl_node, transfer_funds
from knowledge import get_knowledge_base, search_knowledge
from llm import ROOT, default_llm
from tools import TOOLS

DB_PATH = ROOT / "agent_state.db"
MAX_STEPS = 8

ALL_TOOLS = [*TOOLS, search_knowledge, transfer_funds]
TOOLS_BY_NAME = {tool.name: tool for tool in ALL_TOOLS}

TOOL_GUIDE = """
Доступні інструменти (один виклик = один крок):
- get_exchange_rate(base, target) — курс між двома валютами, без конкретної суми.
- convert_currency(amount, from_currency, to_currency) — скільки вийде з конкретної суми.
- calculate_loan_payment(principal, annual_rate, years) — ануїтетний платіж і переплата.
- calculate_compound_interest(principal, annual_rate, years, compounds_per_year=12, monthly_contribution=0) — депозит.
- search_knowledge(query) — довідка з бази знань: гарантія вкладів, податок, визначення, правила.
  Не для курсів, конвертації, кредиту, депозиту і переказу.
- transfer_funds(from_account, to_account, amount, currency) — незворотний переказ.
  Лише якщо крок прямо вимагає переказати гроші.
Валюти: USD, EUR, UAH, GBP, PLN, JPY. Ставка — у відсотках (18 означає 18%).
""".strip()


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[str] = Field(
        description=(
            "Кроки формату tool_name(аргументи). Числа з запиту копіюй буквально. "
            "Невідоме значення пиши лише як <попередній_результат>. "
            "Голе ім'я інструмента без дужок заборонене."
        )
    )


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue = виконати наступний крок, replan = замінити залишок плану, finish = ціль досягнута"
    )
    updated_steps: list[str] = Field(
        default_factory=list,
        description=(
            "Нові ЗАЛИШКОВІ кроки формату tool_name(аргументи), тільки якщо action=replan. "
            "Невідоме значення — лише <попередній_результат>. Для continue і finish — порожній список."
        ),
    )
    reasoning: str = Field(description="Коротке пояснення рішення")


class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool
    pending_action: dict | None
    replan_log: list[str]
    pause_after_steps: int | None
    resume_pause_done: bool


_conn: sqlite3.Connection | None = None
_saver: SqliteSaver | None = None
_app = None


PLACEHOLDER = "<попередній_результат>"
_ANGLE = re.compile(r"<[^>]+>")


def normalize_step(step: str) -> str:
    """Один і той самий плейсхолдер, незалежно від того, як модель його назвала."""
    compact = " ".join(step.strip().split())
    return _ANGLE.sub(PLACEHOLDER, compact)


def normalize_steps(steps: list[str]) -> list[str]:
    return [normalize_step(step) for step in steps if step and step.strip()]


def apply_replan(plan: list[str], current_step: int, updated_steps: list[str]) -> list[str]:
    """Замінити лише хвіст плану. Уже виконані кроки не переграються.

    Якщо модель все ж повернула план із початку, збіжний префікс відкидається.
    """
    done = list(plan[:current_step])
    fresh = normalize_steps(updated_steps)
    if fresh[: len(done)] == done:
        fresh = fresh[len(done) :]
    return done + fresh


def initial_state(user_text: str) -> PlanExecuteState:
    return {
        "messages": [HumanMessage(content=user_text)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "pending_action": None,
        "replan_log": [],
        "pause_after_steps": None,
        "resume_pause_done": False,
    }


def _user_text(state: PlanExecuteState) -> str:
    for message in state.get("messages") or []:
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _call_tool(name: str, args: dict) -> str:
    tool_fn = TOOLS_BY_NAME.get(name)
    if tool_fn is None:
        return f"Невідомий інструмент: {name}"
    try:
        return f"{name}: {tool_fn.invoke(args)}"
    except Exception as error:  # noqa: BLE001 — текст помилки валідації йде в results
        return f"{name}: помилка: {error}"


def _as_model(raw: Any, model: type[BaseModel]) -> BaseModel:
    if isinstance(raw, model):
        return raw
    if isinstance(raw, dict):
        return model.model_validate(raw)
    raise TypeError(f"Очікувався {model.__name__}, отримано {type(raw).__name__}")


def route_after_executor(state: PlanExecuteState) -> Literal["hitl", "pause", "replanner"]:
    """Ризикова заявка йде на підтвердження, пауза демо — у окремий вузол."""
    if state.get("pending_action"):
        return "hitl"
    if state.get("completed"):
        return "replanner"
    pause_after = state.get("pause_after_steps")
    if (
        pause_after
        and state.get("current_step") == pause_after
        and not state.get("resume_pause_done")
    ):
        return "pause"
    return "replanner"


def build_graph(llm=None):
    """Зібрати StateGraph без checkpointer. Компіляція — у get_app()."""
    llm = llm or default_llm()
    # function_calling, а не json_schema: OpenRouter не завжди має endpoint parse.
    planner_llm = llm.with_structured_output(Plan, method="function_calling")
    replanner_llm = llm.with_structured_output(ReplanDecision, method="function_calling")
    llm_with_tools = llm.bind_tools(
        ALL_TOOLS, tool_choice="required", parallel_tool_calls=False
    )
    hitl_node = make_hitl_node(TOOLS_BY_NAME)

    def planner_node(state: PlanExecuteState) -> dict:
        """Скласти повний план до першого tool call."""
        user = _user_text(state)
        prompt = (
            "Склади план фінансової задачі. Кожен крок виконується окремим інструментом.\n"
            f"{TOOL_GUIDE}\n\n"
            "Правила:\n"
            "- Стільки кроків, скільки різних викликів потрібно: зазвичай 1-4, не більше 5.\n"
            "- Не додавай крок «відповісти користувачу» — підсумок зробить replanner.\n"
            "- Не закладай гілки якщо/інакше. Плануй пряму послідовність. "
            "Якщо після результатів хвіст виявиться хибним, його замінить replanner.\n"
            "- Якщо аргумент залежить від результату попереднього tool, це наступний крок.\n"
            "- Довідка про правила і визначення — search_knowledge. "
            "Курс, сума, кредит, депозит — відповідний калькулятор, не база знань.\n"
            "- Переказ — лише якщо користувач просить переказати гроші, і тоді крок "
            "має містити назву transfer_funds і всі параметри.\n"
            "- Формат кроку строго tool_name(аргументи). Голе ім'я без дужок заборонене.\n"
            "- Числа, валюти й рахунки з запиту копіюй буквально.\n"
            "- Якщо значення ще невідоме, пиши рівно <попередній_результат>. "
            "Інші плейсхолдери (<UAH сума>, <результат>, <UAH_result>) заборонені.\n"
            "Приклад:\n"
            "convert_currency(10000, USD, UAH)\n"
            "calculate_compound_interest(10000, 4, 5, 12, 0)\n"
            "calculate_compound_interest(<попередній_результат>, 14, 5, 12, 0)\n"
            "convert_currency(<попередній_результат>, UAH, USD)\n\n"
            f"Запит користувача:\n{user}"
        )
        plan = _as_model(planner_llm.invoke(prompt), Plan)
        steps = normalize_steps(plan.steps)
        if not steps:
            steps = [user]
        listing = "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
        return {
            "goal": plan.goal,
            "plan": steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "pending_action": None,
            "replan_log": [],
            "resume_pause_done": False,
            "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{listing}")],
        }

    def executor_node(state: PlanExecuteState, config: RunnableConfig) -> dict:
        """Виконати один крок. Ризиковий tool не викликається — лише зберігається заявка."""
        pause_after = (config.get("configurable") or {}).get("pause_after_steps")
        step_idx = int(state.get("current_step") or 0)
        plan = list(state.get("plan") or [])
        if step_idx >= MAX_STEPS or step_idx >= len(plan):
            return {"completed": True, "pause_after_steps": pause_after, "pending_action": None}

        current = plan[step_idx]
        prompt = (
            "Виконай поточний крок одним інструментом.\n"
            f"Ціль: {state.get('goal')}\n"
            f"Крок {step_idx + 1}: {current}\n"
            f"Запит користувача: {_user_text(state)}\n"
            f"Попередні результати: {state.get('results') or []}\n\n"
            f"{TOOL_GUIDE}\n\n"
            "Числа бери лише з кроку, запиту або попередніх результатів. Курс не вигадуй.\n"
            "Якщо сума в гривнях уже порахована конвертацією, підстав саме її, "
            "а не початкову суму в доларах.\n"
            "search_knowledge — лише для довідки з бази. transfer_funds — лише якщо цей крок про переказ."
        )
        response = llm_with_tools.invoke(prompt)
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            result = _message_text(response) or "Інструмент не викликано"
            text = f"Крок {step_idx + 1}: {result}"
            return {
                "pause_after_steps": pause_after,
                "pending_action": None,
                "current_step": step_idx + 1,
                "results": [*(state.get("results") or []), text],
                "messages": [AIMessage(content=text)],
            }

        call = calls[0]
        name = call.get("name")
        args = call.get("args") or {}
        if name in RISKY_TOOLS:
            return {
                "pause_after_steps": pause_after,
                "pending_action": {"name": name, "args": args},
                "messages": [
                    AIMessage(content=f"Крок {step_idx + 1} очікує підтвердження: {name} {args}")
                ],
            }

        result = _call_tool(name, args)
        text = f"Крок {step_idx + 1}: {result}"
        return {
            "pause_after_steps": pause_after,
            "pending_action": None,
            "current_step": step_idx + 1,
            "results": [*(state.get("results") or []), text],
            "messages": [AIMessage(content=text)],
        }

    def pause_node(state: PlanExecuteState) -> dict:
        """Зупинка посередині плану. Другий процес продовжує той самий thread_id."""
        interrupt(
            {
                "type": "pause",
                "message": "Зупинка посередині плану для демонстрації persistence.",
                "current_step": state.get("current_step"),
                "plan": state.get("plan"),
                "results": state.get("results"),
            }
        )
        return {
            "resume_pause_done": True,
            "messages": [AIMessage(content="Продовження після відновлення checkpoint.")],
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        """Вирішити, чи хвіст плану ще актуальний."""
        step_idx = int(state.get("current_step") or 0)
        plan = list(state.get("plan") or [])
        log = list(state.get("replan_log") or [])
        if step_idx >= MAX_STEPS:
            log.append("finish: досягнуто ліміт кроків")
            return {
                "completed": True,
                "replan_log": log,
                "messages": [AIMessage(content="Зупинено: ліміт кроків.")],
            }

        remaining = plan[step_idx:]
        numbered = "\n".join(f"{index}. {step}" for index, step in enumerate(plan, 1)) or "порожньо"
        done_results = "\n".join(state.get("results") or []) or "ще немає"
        prompt = (
            "Оціни прогрес плану фінансового агента і поверни рішення.\n"
            f"Ціль: {state.get('goal')}\n"
            f"Запит користувача: {_user_text(state)}\n"
            f"План:\n{numbered}\n"
            f"Виконано кроків: {step_idx} з {len(plan)}\n"
            f"Результати:\n{done_results}\n"
            f"Залишилось: {remaining or 'немає'}\n\n"
            "Правила:\n"
            "- finish — лише якщо результати вже закривають ціль АБО залишок порожній "
            "і нові кроки не потрібні.\n"
            "- continue — якщо наступний залишковий крок досі правильний. "
            "Не став finish, поки є потрібні кроки.\n"
            "- replan — якщо результат зробив хвіст хибним, зайвим або недостатнім. "
            "updated_steps — це ТІЛЬКИ нові залишкові кроки, без уже виконаних, "
            "у форматі tool_name(аргументи). Невідоме значення — лише <попередній_результат>.\n"
            "- Якщо запит просить розбити вклад, коли сума перевищує ліміт із результатів, "
            "а в хвості досі один депозит на всю суму — обери replan і заміни хвіст "
            "на окремі розрахунки депозиту в межах ліміту і на залишок.\n"
            "- Якщо останній результат містить «Відхилено оператором» — finish. "
            "Не плануй новий переказ і не шукай ліміт.\n"
            "- Якщо переказ уже має status transferred, навіть з іншою сумою, ніж у запиті, — finish. "
            "Суму змінила людина під час підтвердження."
        )
        decision = _as_model(replanner_llm.invoke(prompt), ReplanDecision)
        log.append(f"{decision.action}: {decision.reasoning}")
        note = AIMessage(content=f"Replanner: {decision.action}. {decision.reasoning}")
        last_result = (state.get("results") or [""])[-1]
        # Відмова людини остаточна: інакше модель починає дробити той самий переказ.
        if "Відхилено оператором" in last_result:
            log.append("finish: ризикову дію відхилено людиною, повторні перекази не плануються")
            return {
                "completed": True,
                "replan_log": log,
                "messages": [note, AIMessage(content="Переказ не виконано: людина відхилила дію.")],
            }
        # Edit уже змінив параметри і переказ пройшов. Не доганяти початкову суму.
        if '"status": "transferred"' in last_result and decision.action == "replan":
            log.append("finish: переказ уже виконано з параметрами, які підтвердила людина")
            return {
                "completed": True,
                "replan_log": log,
                "messages": [note, AIMessage(content="Переказ виконано з підтвердженими параметрами.")],
            }

        if decision.action == "replan" and decision.updated_steps:
            new_plan = apply_replan(plan, step_idx, decision.updated_steps)
            return {
                "plan": new_plan,
                "completed": False,
                "replan_log": log,
                "messages": [note],
            }
        if decision.action == "finish" or not remaining:
            return {
                "completed": True,
                "replan_log": log,
                "messages": [note],
            }
        return {"completed": False, "replan_log": log, "messages": [note]}

    def should_end(state: PlanExecuteState) -> Literal["executor", "end"]:
        if state.get("completed"):
            return "end"
        if int(state.get("current_step") or 0) >= len(state.get("plan") or []):
            return "end"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("hitl", hitl_node)
    graph.add_node("pause", pause_node)
    graph.add_node("replanner", replanner_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor",
        route_after_executor,
        {"hitl": "hitl", "pause": "pause", "replanner": "replanner"},
    )
    graph.add_edge("hitl", "replanner")
    graph.add_edge("pause", "replanner")
    graph.add_conditional_edges("replanner", should_end, {"executor": "executor", "end": END})
    return graph


def get_saver() -> SqliteSaver:
    """Файловий checkpointer. З'єднання живе весь процес."""
    global _conn, _saver
    if _saver is None:
        _conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _saver = SqliteSaver(_conn)
        _saver.setup()
    return _saver


def get_app():
    """Скомпільований граф з SqliteSaver. База знань створюється при першому зверненні."""
    global _app
    if _app is None:
        get_knowledge_base()
        _app = build_graph().compile(checkpointer=get_saver())
    return _app


def thread_config(thread_id: str, **configurable: Any) -> dict:
    return {
        "configurable": {"thread_id": thread_id, **configurable},
        "recursion_limit": 40,
    }


def format_state(values: dict | None) -> str:
    values = values or {}
    lines = [
        f"goal: {values.get('goal')}",
        f"current_step: {values.get('current_step')}",
        f"completed: {values.get('completed')}",
        f"pending_action: {values.get('pending_action')}",
        "plan:",
    ]
    for index, step in enumerate(values.get("plan") or [], 1):
        lines.append(f"  {index}. {step}")
    lines.append("results:")
    for item in values.get("results") or []:
        lines.append(f"  - {item}")
    lines.append("replan_log:")
    for item in values.get("replan_log") or []:
        lines.append(f"  - {item}")
    return "\n".join(lines)


def interrupt_payload(snapshot) -> dict | None:
    """Дістати value з interrupt, якщо граф зараз стоїть."""
    found = list(getattr(snapshot, "interrupts", None) or [])
    if not found:
        for task in getattr(snapshot, "tasks", None) or []:
            found.extend(getattr(task, "interrupts", None) or [])
    if not found:
        return None
    value = getattr(found[0], "value", found[0])
    return value if isinstance(value, dict) else {"message": str(value)}


def _print_update(node: str, update: Any) -> None:
    if not isinstance(update, dict):
        return
    if node == "planner" and update.get("plan"):
        print(f"Ціль: {update.get('goal')}")
        for index, step in enumerate(update["plan"], 1):
            print(f"  {index}. {step}")
    if node == "replanner":
        log = update.get("replan_log") or []
        if log:
            print(f"Replanner: {log[-1]}")
        if "plan" in update:
            print("Оновлений план:")
            for index, step in enumerate(update["plan"], 1):
                print(f"  {index}. {step}")
    if node in ("executor", "hitl") and update.get("results"):
        print(update["results"][-1])
    if node == "pause":
        print("Паузу знято, виконання продовжується з checkpoint.")


def drive(app, config: dict, graph_input, on_interrupt=None, stop_on_pause: bool = True) -> dict:
    """Крутити граф до кінця. На interrupt або зупинитись (пауза), або передати рішення людини."""
    current = graph_input
    while True:
        for chunk in app.stream(current, config, stream_mode="updates"):
            for node, update in chunk.items():
                _print_update(node, update)
        snapshot = app.get_state(config)
        payload = interrupt_payload(snapshot)
        if payload is None:
            return dict(snapshot.values)
        print("INTERRUPT:")
        print(payload.get("message") or payload)
        if payload.get("type") == "pause" and stop_on_pause:
            return dict(snapshot.values)
        if on_interrupt is None:
            raise RuntimeError("Граф очікує рішення людини, а обробник interrupt не задано.")
        decision = on_interrupt(payload)
        print(f"RESUME: {decision}")
        current = Command(resume=decision)
