"""Демонстрація плану, agentic RAG і HITL (approve / reject / edit).

Запуск:
    python demo.py plan
    python demo.py rag
    python demo.py hitl
    python demo.py all
"""

from __future__ import annotations

import sys

from hitl import EXECUTED
from knowledge import get_knowledge_base, search_knowledge
from plan_execute import drive, format_state, get_app, thread_config


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _reject_unexpected(payload: dict) -> dict:
    print("Неочікувана ризикова дія в цьому сценарії, відхиляю.")
    return {"decision": "reject", "reason": "Цей сценарій не підтверджує переказ"}


def _run_text(app, thread_id: str, text: str, on_interrupt) -> dict:
    from plan_execute import initial_state

    print("\n" + "=" * 72)
    print(f"thread_id={thread_id}")
    print(text)
    print("=" * 72)
    values = drive(app, thread_config(thread_id), initial_state(text), on_interrupt=on_interrupt)
    print("-" * 72)
    print(format_state(values))
    return values


def _tools_used(values: dict) -> str:
    return "\n".join(values.get("results") or [])


def run_plan(app) -> None:
    _run_text(
        app,
        "plan-simple",
        "Скільки євро я отримаю за 1500 доларів США? Потрібна конвертація суми.",
        _reject_unexpected,
    )
    _run_text(
        app,
        "plan-complex",
        "Порівняй два вклади на 5 років без щомісячних поповнень: 10000 USD під 4% річних "
        "і еквівалент цієї суми в гривнях під 14% річних. Спочатку конвертуй 10000 USD у UAH, "
        "потім порахуй обидва депозити зі щомісячною капіталізацією, потім переведи гривневий "
        "підсумок назад у USD, щоб порівняти в одній валюті.",
        _reject_unexpected,
    )
    _run_text(
        app,
        "plan-replan",
        "Конвертуй 20000 USD у гривні. Потім знайди в базі знань мирний ліміт гарантування "
        "вкладів ФГВФО. Далі заплануй один депозит під 14% на 2 роки на всю отриману суму. "
        "Якщо сума в гривнях більша за ліміт із бази знань, хвіст плану треба замінити: "
        "замість одного депозиту порахуй два окремі депозити під 14% на 2 роки — "
        "перший на суму ліміту, другий на залишок.",
        _reject_unexpected,
    )


def run_rag(app) -> None:
    base = get_knowledge_base()
    print(f"\nKnowledge base: {base.count()} documents")
    print("--- прямий пошук, без LLM ---")
    print(search_knowledge.invoke({"query": "ліміт гарантування вкладів і податок на відсотки"}))

    knowledge = _run_text(
        app,
        "rag-knowledge",
        "Який ліміт гарантування вкладів ФГВФО у мирний час і чи оподатковується відсоток "
        "за депозитом? Відповідай лише за базою знань. Нічого не конвертуй і кредит не рахуй.",
        _reject_unexpected,
    )
    calc = _run_text(
        app,
        "rag-calc",
        "Скільки євро вийде з 1500 доларів? Потрібна саме конвертація суми. "
        "Довідка з бази знань не потрібна.",
        _reject_unexpected,
    )
    knowledge_trace = _tools_used(knowledge)
    calc_trace = _tools_used(calc)
    print("--- вибір інструмента ---")
    print(
        "RAG-запит викликав search_knowledge:"
        f" {'search_knowledge' in knowledge_trace}"
    )
    print(f"RAG-запит не конвертував: {'convert_currency' not in knowledge_trace}")
    print(f"Запит на суму викликав convert_currency: {'convert_currency' in calc_trace}")
    print(f"Запит на суму не йшов у базу знань: {'search_knowledge' not in calc_trace}")


def _only_transfer(decision: str, reason: str = "", args: dict | None = None):
    """Перший переказ отримує рішення людини. Наступні в цьому сценарії відхиляються."""
    answered = {"done": False}

    def handler(payload: dict) -> dict:
        if payload.get("action") != "transfer_funds":
            return {"decision": "reject", "reason": "очікувався transfer_funds"}
        if answered["done"]:
            return {"decision": "reject", "reason": "Рішення людини вже прийнято"}
        answered["done"] = True
        result = {"decision": decision}
        if reason:
            result["reason"] = reason
        if args is not None:
            result["args"] = args
        return result

    return handler


def run_hitl(app) -> None:
    before = len(EXECUTED)
    approved = _run_text(
        app,
        "hitl-approve",
        "Перекажи 5000 UAH з рахунку UA123456 на рахунок UA654321. "
        "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds.",
        _only_transfer("approve"),
    )
    approve_line = "\n".join(approved.get("results") or [])
    approve_ok = len(EXECUTED) == before + 1 and '"status": "transferred"' in approve_line
    print(f"APPROVE: tool виконано = {approve_ok}")

    before = len(EXECUTED)
    rejected = _run_text(
        app,
        "hitl-reject",
        "Перекажи 20000 UAH з рахунку UA111111 на рахунок UA222222. "
        "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds.",
        _only_transfer("reject", reason="Занадто велика сума для цього підтвердження"),
    )
    reject_line = "\n".join(rejected.get("results") or [])
    reject_ok = (
        len(EXECUTED) == before
        and "Відхилено оператором" in reject_line
        and '"status": "transferred"' not in reject_line
    )
    print(f"REJECT: tool не виконано = {reject_ok}")

    before = len(EXECUTED)
    edited = _run_text(
        app,
        "hitl-edit",
        "Перекажи 5000 EUR з рахунку UA999001 на рахунок UA999002. "
        "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds.",
        _only_transfer(
            "edit",
            args={
                "from_account": "UA999001",
                "to_account": "UA999002",
                "amount": 1500,
                "currency": "EUR",
            },
        ),
    )
    edit_line = "\n".join(edited.get("results") or [])
    edit_ok = (
        len(EXECUTED) == before + 1
        and EXECUTED[-1]["amount"] == 1500
        and EXECUTED[-1]["currency"] == "EUR"
        and '"status": "transferred"' in edit_line
    )
    print(f"EDIT: виконано зі зміненою сумою 1500 EUR = {edit_ok}")


def main() -> None:
    _utf8()
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    app = get_app()
    if command in ("plan", "all"):
        run_plan(app)
    if command in ("rag", "all"):
        run_rag(app)
    if command in ("hitl", "all"):
        run_hitl(app)
    if command not in ("plan", "rag", "hitl", "all"):
        raise SystemExit("Команди: plan, rag, hitl, all")


if __name__ == "__main__":
    main()
