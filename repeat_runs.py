"""П'ять однакових прогонів сценаріїв demo.py і порівняння стабільності.

Кожен повтор має власний thread_id, щоб не чіпати вже збережені сесії.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

from demo import _only_transfer, _reject_unexpected
from plan_execute import drive, format_state, get_app, initial_state, thread_config

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
N_RUNS = 5

SCENARIOS: list[dict] = [
    {
        "name": "plan-simple",
        "text": "Скільки євро я отримаю за 1500 доларів США? Потрібна конвертація суми.",
        "handler": _reject_unexpected,
        "needles": ["1380"],
        "tools": ["convert_currency"],
        "need_replan": False,
    },
    {
        "name": "plan-complex",
        "text": (
            "Порівняй два вклади на 5 років без щомісячних поповнень: 10000 USD під 4% річних "
            "і еквівалент цієї суми в гривнях під 14% річних. Спочатку конвертуй 10000 USD у UAH, "
            "потім порахуй обидва депозити зі щомісячною капіталізацією, потім переведи гривневий "
            "підсумок назад у USD, щоб порівняти в одній валюті."
        ),
        "handler": _reject_unexpected,
        "needles": ["12209.97", "415000", "832328.06", "20056.1"],
        "tools": [
            "convert_currency",
            "calculate_compound_interest",
            "calculate_compound_interest",
            "convert_currency",
        ],
        "need_replan": False,
    },
    {
        "name": "plan-replan",
        "text": (
            "Конвертуй 20000 USD у гривні. Потім знайди в базі знань мирний ліміт гарантування "
            "вкладів ФГВФО. Далі заплануй один депозит під 14% на 2 роки на всю отриману суму. "
            "Якщо сума в гривнях більша за ліміт із бази знань, хвіст плану треба замінити: "
            "замість одного депозиту порахуй два окремі депозити під 14% на 2 роки — "
            "перший на суму ліміту, другий на залишок."
        ),
        "handler": _reject_unexpected,
        "needles": ["830000", "600000", "230000", "792592.26", "303827.03"],
        "tools": [
            "convert_currency",
            "search_knowledge",
            "calculate_compound_interest",
            "calculate_compound_interest",
        ],
        "need_replan": True,
    },
    {
        "name": "rag-knowledge",
        "text": (
            "Який ліміт гарантування вкладів ФГВФО у мирний час і чи оподатковується відсоток "
            "за депозитом? Відповідай лише за базою знань. Нічого не конвертуй і кредит не рахуй."
        ),
        "handler": _reject_unexpected,
        "needles": ["600 000"],
        "tools_include": ["search_knowledge"],
        "tools_exclude": ["convert_currency", "calculate_loan_payment", "calculate_compound_interest"],
        "need_replan": False,
    },
    {
        "name": "rag-calc",
        "text": (
            "Скільки євро вийде з 1500 доларів? Потрібна саме конвертація суми. "
            "Довідка з бази знань не потрібна."
        ),
        "handler": _reject_unexpected,
        "needles": ["1380"],
        "tools": ["convert_currency"],
        "tools_exclude": ["search_knowledge"],
        "need_replan": False,
    },
    {
        "name": "hitl-approve",
        "text": (
            "Перекажи 5000 UAH з рахунку UA123456 на рахунок UA654321. "
            "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds."
        ),
        "handler": lambda: _only_transfer("approve"),
        "needles": ['"status": "transferred"', "5000"],
        "forbid": ["Відхилено оператором"],
        "tools": ["transfer_funds"],
        "need_replan": False,
    },
    {
        "name": "hitl-reject",
        "text": (
            "Перекажи 20000 UAH з рахунку UA111111 на рахунок UA222222. "
            "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds."
        ),
        "handler": lambda: _only_transfer("reject", reason="Занадто велика сума для цього підтвердження"),
        "needles": ["Відхилено оператором"],
        "forbid": ['"status": "transferred"'],
        "tools": ["transfer_funds"],
        "need_replan": False,
    },
    {
        "name": "hitl-edit",
        "text": (
            "Перекажи 5000 EUR з рахунку UA999001 на рахунок UA999002. "
            "Інші розрахунки не потрібні, виконай саме переказ інструментом transfer_funds."
        ),
        "handler": lambda: _only_transfer(
            "edit",
            args={
                "from_account": "UA999001",
                "to_account": "UA999002",
                "amount": 1500,
                "currency": "EUR",
            },
        ),
        "needles": ['"status": "transferred"', "1500.0", '"currency": "EUR"'],
        "forbid": ['"amount": 5000'],
        "tools": ["transfer_funds"],
        "need_replan": False,
    },
]

TOOL_NAMES = (
    "get_exchange_rate",
    "convert_currency",
    "calculate_loan_payment",
    "calculate_compound_interest",
    "search_knowledge",
    "transfer_funds",
)


def _handler(scenario: dict):
    handler = scenario["handler"]
    return handler() if scenario["name"].startswith("hitl-") else handler


def _tools_in_order(results: list[str]) -> list[str]:
    found: list[str] = []
    pattern = re.compile(r"\b(" + "|".join(TOOL_NAMES) + r")\b")
    for line in results:
        # Назва tool стоїть на початку кроку, до тексту знайденого документа.
        head = line.split("---", 1)[0]
        found.extend(pattern.findall(head))
    return found


def _actions(replan_log: list[str]) -> list[str]:
    actions = []
    for entry in replan_log:
        action = entry.split(":", 1)[0].strip()
        if action in {"continue", "replan", "finish"}:
            actions.append(action)
    return actions


def _snapshot(values: dict, scenario: dict) -> dict:
    results = list(values.get("results") or [])
    blob = "\n".join(results)
    tools = _tools_in_order(results)
    actions = _actions(list(values.get("replan_log") or []))
    missing = [needle for needle in scenario.get("needles", []) if needle not in blob]
    forbidden = [needle for needle in scenario.get("forbid", []) if needle in blob]
    expected = scenario.get("tools")
    include = scenario.get("tools_include", [])
    exclude = scenario.get("tools_exclude", [])
    tools_ok = (expected is None or tools == expected) and all(name in tools for name in include) and not any(name in tools for name in exclude)
    replan_ok = ("replan" in actions) if scenario["need_replan"] else True
    return {
        "plan": list(values.get("plan") or []),
        "tools": tools,
        "actions": actions,
        "completed": bool(values.get("completed")),
        "missing_numbers": missing,
        "forbidden_hits": forbidden,
        "ok": tools_ok and replan_ok and not missing and not forbidden and bool(values.get("completed")),
    }


def _mode(items: list[str]) -> str:
    if not items:
        return ""
    return max(set(items), key=items.count)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    RUNS_DIR.mkdir(exist_ok=True)
    app = get_app()
    per_run: list[dict] = []

    for index in range(1, N_RUNS + 1):
        print(f"\n########## Прогін {index}/{N_RUNS} ##########", flush=True)
        run_log = [f"Прогін {index}"]
        scenarios = {}
        for scenario in SCENARIOS:
            thread_id = f"stable-{scenario['name']}-{index}"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                values = drive(
                    app,
                    thread_config(thread_id),
                    initial_state(scenario["text"]),
                    on_interrupt=_handler(scenario),
                )
            captured = buffer.getvalue()
            shot = _snapshot(values, scenario)
            scenarios[scenario["name"]] = shot
            run_log.append(f"\n===== {thread_id} ok={shot['ok']} =====\n")
            run_log.append(captured)
            run_log.append(format_state(values))
            print(
                f"  {scenario['name']}: ok={shot['ok']} tools={shot['tools']} actions={shot['actions']}",
                flush=True,
            )
        text = "\n".join(run_log)
        (RUNS_DIR / f"repeat_{index}.txt").write_text(text, encoding="utf-8")
        per_run.append(scenarios)

    summary: dict = {"runs": N_RUNS, "scenarios": {}}
    print("\n========== Порівняння ==========")
    for scenario in SCENARIOS:
        name = scenario["name"]
        shots = [run[name] for run in per_run]
        tool_keys = [" > ".join(shot["tools"]) for shot in shots]
        action_keys = [" > ".join(shot["actions"]) for shot in shots]
        plan_keys = [" | ".join(shot["plan"]) for shot in shots]
        ok_count = sum(shot["ok"] for shot in shots)
        tool_mode = _mode(tool_keys)
        same_tools = sum(item == tool_mode for item in tool_keys)
        same_actions = sum(item == _mode(action_keys) for item in action_keys)
        same_plans = sum(item == _mode(plan_keys) for item in plan_keys)
        summary["scenarios"][name] = {
            "ok": f"{ok_count}/{N_RUNS}",
            "same_tools": f"{same_tools}/{N_RUNS}",
            "tool_sequence": tool_keys,
            "same_actions": f"{same_actions}/{N_RUNS}",
            "actions": action_keys,
            "same_plan_text": f"{same_plans}/{N_RUNS}",
            "plans": plan_keys,
            "missing_numbers": [shot["missing_numbers"] for shot in shots],
        }
        print(
            f"{name}: перевірка {ok_count}/{N_RUNS}, "
            f"tools {same_tools}/{N_RUNS}, дії replanner {same_actions}/{N_RUNS}, "
            f"текст плану {same_plans}/{N_RUNS}"
        )

    (RUNS_DIR / "stability_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nЗаписано {RUNS_DIR / 'stability_summary.json'}")


if __name__ == "__main__":
    main()
