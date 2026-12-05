"""Ризиковий переказ і рішення людини: approve / reject / edit.

transfer_funds нічого не списує з реального банку. Це незворотна дія в сценарії
агента, тому виконати її можна лише після interrupt() у вузлі підтвердження.
Сам interrupt живе в окремому вузлі графа: після resume вузол стартує спочатку,
і якби виклик LLM був у тому самому вузлі, модель могла б запропонувати іншу дію.
"""

from __future__ import annotations

import hashlib

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tools import _dump, _validate_currency_code

# Фактично виконані перекази (тіло функції). Відхилений виклик сюди не потрапляє.
EXECUTED: list[dict] = []

RISKY_TOOLS = {"transfer_funds"}


class TransferFundsInput(BaseModel):
    """Параметри переказу між рахунками."""

    model_config = ConfigDict(str_strip_whitespace=True)

    from_account: str = Field(description="Рахунок відправника, щонайменше 4 літери або цифри, напр. UA123456")
    to_account: str = Field(description="Рахунок отримувача, щонайменше 4 літери або цифри")
    amount: float = Field(description="Сума переказу, додатне число")
    currency: str = Field(description="ISO-код валюти переказу: USD, EUR, UAH, GBP, PLN або JPY")

    @field_validator("from_account", "to_account")
    @classmethod
    def check_account(cls, v: str) -> str:
        account = v.strip().upper()
        if len(account) < 4 or not account.isalnum():
            raise ValueError(
                "Рахунок має містити щонайменше 4 латинські літери або цифри, "
                f"отримано: '{v}'"
            )
        return account

    @field_validator("amount")
    @classmethod
    def check_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума переказу має бути додатною, отримано: {v}")
        if v > 1e9:
            raise ValueError("Сума переказу перевищує ліміт 1 000 000 000")
        return v

    @field_validator("currency")
    @classmethod
    def check_currency(cls, v: str) -> str:
        return _validate_currency_code(v)

    @model_validator(mode="after")
    def check_different_accounts(self) -> "TransferFundsInput":
        if self.from_account == self.to_account:
            raise ValueError("Рахунки відправника і отримувача мають відрізнятися")
        return self


@tool(args_schema=TransferFundsInput)
def transfer_funds(from_account: str, to_account: str, amount: float, currency: str) -> str:
    """Переказати гроші з одного рахунку на інший. РИЗИКОВА незворотна дія.

    Викликайте ЛИШЕ коли користувач прямо просить виконати переказ
    (переказати, відправити, списати гроші з рахунку на рахунок).
    Не викликайте для курсів, конвертації, кредиту, депозиту чи довідки.
    Людина має підтвердити параметри, перш ніж переказ вважатиметься виконаним.

    Args:
        from_account: Рахунок відправника.
        to_account: Рахунок отримувача.
        amount: Сума.
        currency: Валюта переказу.

    Returns:
        JSON зі status=transferred, сумою, валютою і номером операції.
    """
    reference = hashlib.sha256(
        f"{from_account}|{to_account}|{amount}|{currency}".encode()
    ).hexdigest()[:8].upper()
    record = {
        "status": "transferred",
        "from_account": from_account,
        "to_account": to_account,
        "amount": amount,
        "currency": currency,
        "reference": reference,
    }
    EXECUTED.append(record)
    return _dump(record)


def _invoke_tool(tools_by_name: dict, name: str | None, args: dict) -> str:
    tool_fn = tools_by_name.get(name or "")
    if tool_fn is None:
        return f"Невідомий інструмент: {name}"
    try:
        return str(tool_fn.invoke(args))
    except Exception as error:  # noqa: BLE001 — помилка валідації має лишитись у результаті кроку
        return f"Переказ не виконано, помилка валідації: {error}"


def make_hitl_node(tools_by_name: dict):
    """Вузол, який зупиняє граф перед ризиковим tool і виконує його лише після згоди."""

    def hitl_node(state: dict) -> dict:
        pending = state.get("pending_action") or {}
        name = pending.get("name")
        args = dict(pending.get("args") or {})
        approval = interrupt(
            {
                "type": "approval",
                "action": name,
                "args": args,
                "message": (
                    "Підтвердіть ризикову дію:\n"
                    f"Tool: {name}\n"
                    f"Параметри: {args}\n"
                    "Рішення: approve (виконати), reject (скасувати) "
                    "або edit (виконати з новими args)."
                ),
            }
        )
        if not isinstance(approval, dict):
            approval = {"decision": "reject", "reason": str(approval)}

        decision = approval.get("decision")
        if decision == "approve":
            result = _invoke_tool(tools_by_name, name, args)
        elif decision == "edit":
            result = _invoke_tool(tools_by_name, name, dict(approval.get("args") or args))
        else:
            reason = approval.get("reason") or "без пояснення"
            result = f"Відхилено оператором: {reason}"

        step_idx = int(state.get("current_step") or 0)
        text = f"Крок {step_idx + 1}: {name}: {result}"
        return {
            "current_step": step_idx + 1,
            "results": [*(state.get("results") or []), text],
            "pending_action": None,
            "messages": [AIMessage(content=text)],
        }

    return hitl_node
