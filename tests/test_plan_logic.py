"""Чисті рішення графа: хвіст плану і маршрути після executor."""

from plan_execute import PlanExecuteState, apply_replan, normalize_step, route_after_executor


def test_placeholder_synonyms_collapse_to_one_token():
    assert normalize_step("calculate_compound_interest(<UAH сума>, 14, 5)") == (
        "calculate_compound_interest(<попередній_результат>, 14, 5)"
    )
    assert normalize_step("convert_currency(<UAH_result>, UAH, USD)") == (
        "convert_currency(<попередній_результат>, UAH, USD)"
    )


def test_replan_replaces_only_remaining_steps():
    plan = apply_replan(
        ["конвертація", "один депозит на всю суму"],
        1,
        ["депозит на ліміт", "депозит на залишок"],
    )
    assert plan == ["конвертація", "депозит на ліміт", "депозит на залишок"]


def test_replan_drops_duplicated_prefix():
    plan = apply_replan(
        ["конвертація", "один депозит"],
        1,
        ["конвертація", "депозит на ліміт"],
    )
    assert plan == ["конвертація", "депозит на ліміт"]


def test_route_to_hitl_when_transfer_is_pending():
    state: PlanExecuteState = {"pending_action": {"name": "transfer_funds", "args": {}}}
    assert route_after_executor(state) == "hitl"


def test_route_to_pause_once_after_requested_step():
    state: PlanExecuteState = {
        "pending_action": None,
        "completed": False,
        "current_step": 1,
        "pause_after_steps": 1,
        "resume_pause_done": False,
    }
    assert route_after_executor(state) == "pause"
    state["resume_pause_done"] = True
    assert route_after_executor(state) == "replanner"
