"""Відновлення стану з файлу agent_state.db і незалежні thread_id.

Два окремі процеси:
    python demo_persistence.py start
    python demo_persistence.py resume

Незалежні сесії в одному процесі:
    python demo_persistence.py threads
"""

from __future__ import annotations

import sys

from langgraph.types import Command

from plan_execute import (
    DB_PATH,
    drive,
    format_state,
    get_app,
    initial_state,
    interrupt_payload,
    thread_config,
)

PAUSE_QUERY = (
    "Спочатку дізнайся курс євро до гривні інструментом get_exchange_rate, "
    "а потім окремим кроком конвертуй 1000 EUR у UAH інструментом convert_currency. "
    "Це мають бути два різні кроки."
)
THREAD_ID = "persist-001"


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _reject_unexpected(payload: dict) -> dict:
    print("Неочікувана ризикова дія, відхиляю.")
    return {"decision": "reject", "reason": "Сценарій persistence не підтверджує переказ"}


def start() -> None:
    app = get_app()
    config = thread_config(THREAD_ID, pause_after_steps=1)
    print(f"Старт thread_id={THREAD_ID}. Зупинка після першого кроку.")
    print(PAUSE_QUERY)
    values = drive(app, config, initial_state(PAUSE_QUERY), on_interrupt=_reject_unexpected)
    snapshot = app.get_state(config)
    print("-" * 72)
    print(f"База: {DB_PATH}")
    print(f"next: {snapshot.next}")
    print(format_state(values))
    payload = interrupt_payload(snapshot)
    paused = bool(payload and payload.get("type") == "pause")
    print(f"PAUSE: граф стоїть на interrupt і кроків виконано {values.get('current_step')} = {paused}")
    print("Процес завершується. Checkpoint лишається у файлі.")


def resume() -> None:
    app = get_app()
    config = thread_config(THREAD_ID)
    snapshot = app.get_state(config)
    print(f"Новий процес. Читаю {DB_PATH}, thread_id={THREAD_ID}")
    print(f"next до resume: {snapshot.next}")
    print(format_state(snapshot.values))
    if not snapshot.values:
        raise SystemExit("Checkpoint порожній. Спочатку запустіть: python demo_persistence.py start")
    print("-" * 72)
    print("Продовжую з того самого місця.")
    final = drive(
        app,
        config,
        Command(resume={"continued": True}),
        on_interrupt=_reject_unexpected,
    )
    print("-" * 72)
    print(format_state(final))
    restored = int(snapshot.values.get("current_step") or 0)
    finished = int(final.get("current_step") or 0) > restored and bool(final.get("completed"))
    print(
        f"RESUME: було кроків {restored}, стало {final.get('current_step')}, "
        f"completed={final.get('completed')} = {finished}"
    )


def threads() -> None:
    app = get_app()
    tasks = [
        ("session-a", "Скільки злотих вийде зі 100 доларів? Потрібна конвертація."),
        (
            "session-b",
            "Який щомісячний платіж за кредитом 100000 грн під 18% на 2 роки?",
        ),
    ]
    for thread_id, text in tasks:
        print("\n" + "=" * 72)
        print(f"thread_id={thread_id}")
        print(text)
        drive(app, thread_config(thread_id), initial_state(text), on_interrupt=_reject_unexpected)

    print("\n" + "=" * 72)
    print("Стани двох сесій після завершення (читаються з одного файлу незалежно):")
    states = []
    for thread_id, _text in tasks:
        values = app.get_state(thread_config(thread_id)).values
        print(f"\n--- {thread_id} ---")
        print(format_state(values))
        states.append(values)
    independent = states[0].get("plan") != states[1].get("plan") and states[0].get("results") != states[1].get("results")
    print(f"\nTHREADS: плани і результати різні = {independent}")


def main() -> None:
    _utf8()
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "start":
        start()
    elif command == "resume":
        resume()
    elif command == "threads":
        threads()
    else:
        raise SystemExit("Команди: start, resume, threads")


if __name__ == "__main__":
    main()
