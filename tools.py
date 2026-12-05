"""Завдання 1. Фінансові інструменти (tools) з Pydantic v2 схемами.

Кожен інструмент має:
  * BaseModel зі схемою параметрів (Field(description=...) — LLM читає ці описи);
  * field_validator / model_validator для перевірки вхідних даних;
  * докладний docstring, з якого LLM розуміє, КОЛИ використовувати tool.

Дані курсів — детерміновані mock-значення, щоб тест-кейси мали перевірюваний
очікуваний результат (у реальному проєкті тут був би виклик API банку / НБУ).
"""

from __future__ import annotations

import json

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ── Mock-дані ────────────────────────────────────────────────────────────────
# Скільки одиниць валюти дають за 1 USD (фіксований «знімок» ринку).
USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.92,
    "UAH": 41.5,
    "GBP": 0.79,
    "PLN": 3.98,
    "JPY": 151.2,
}
SUPPORTED_CURRENCIES = tuple(USD_RATES)
RATES_SOURCE = "mock-fx-snapshot-2026-11-30"


def _validate_currency_code(value: str) -> str:
    """Спільна перевірка ISO-коду валюти: 3 літери, підтримувана валюта."""
    code = value.strip().upper()
    if len(code) != 3 or not code.isalpha():
        raise ValueError(
            f"Код валюти має складатися з 3 латинських літер (ISO 4217), отримано: '{value}'"
        )
    if code not in USD_RATES:
        raise ValueError(
            f"Валюта '{code}' не підтримується. Доступні: {', '.join(SUPPORTED_CURRENCIES)}"
        )
    return code


def _rate(base: str, target: str) -> float:
    """Крос-курс base→target через USD."""
    return USD_RATES[target] / USD_RATES[base]


def _dump(data: dict) -> str:
    """Tools повертають компактний JSON — LLM легко його читає."""
    return json.dumps(data, ensure_ascii=False)


# ── Tool 1: курс валют ───────────────────────────────────────────────────────
class ExchangeRateInput(BaseModel):
    """Параметри запиту курсу валют."""

    model_config = ConfigDict(str_strip_whitespace=True)

    base: str = Field(description="ISO-код валюти, яку продаємо, напр. 'USD'")
    target: str = Field(description="ISO-код валюти, яку купуємо, напр. 'UAH'")

    @field_validator("base", "target")
    @classmethod
    def check_code(cls, v: str) -> str:
        return _validate_currency_code(v)

    @model_validator(mode="after")
    def check_different(self) -> "ExchangeRateInput":
        if self.base == self.target:
            raise ValueError("Валюти base і target мають відрізнятися")
        return self


@tool(args_schema=ExchangeRateInput)
def get_exchange_rate(base: str, target: str) -> str:
    """Отримати поточний обмінний курс між двома валютами.

    Використовуйте, коли користувач питає «який курс», «скільки коштує 1 євро
    у гривнях» тощо, або коли курс потрібен для подальших розрахунків.
    Підтримувані валюти: USD, EUR, UAH, GBP, PLN, JPY.

    Приклад: get_exchange_rate(base="EUR", target="UAH") -> 1 EUR = 45.1087 UAH

    Returns:
        JSON з полями base, target, rate (скільки target за 1 base), source.
    """
    return _dump({
        "base": base,
        "target": target,
        "rate": round(_rate(base, target), 4),
        "source": RATES_SOURCE,
    })


# ── Tool 2: конвертація суми ─────────────────────────────────────────────────
class ConvertCurrencyInput(BaseModel):
    """Параметри конвертації суми з однієї валюти в іншу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    amount: float = Field(description="Сума для конвертації (додатне число), напр. 1500")
    from_currency: str = Field(description="ISO-код вихідної валюти, напр. 'USD'")
    to_currency: str = Field(description="ISO-код цільової валюти, напр. 'EUR'")

    @field_validator("amount")
    @classmethod
    def check_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума має бути додатною, отримано: {v}")
        if v > 1e9:
            raise ValueError("Сума перевищує ліміт 1 000 000 000")
        return v

    @field_validator("from_currency", "to_currency")
    @classmethod
    def check_code(cls, v: str) -> str:
        return _validate_currency_code(v)

    @model_validator(mode="after")
    def check_different(self) -> "ConvertCurrencyInput":
        if self.from_currency == self.to_currency:
            raise ValueError("Вихідна та цільова валюти мають відрізнятися")
        return self


@tool(args_schema=ConvertCurrencyInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати конкретну суму з однієї валюти в іншу за поточним курсом.

    Використовуйте, коли треба дізнатися, скільки буде X одиниць валюти A у
    валюті B (напр. «скільки євро я отримаю за 1500 доларів»). Для конвертації
    в кілька валют викликайте tool окремо для кожної цільової валюти.

    Приклад: convert_currency(amount=1500, from_currency="USD", to_currency="EUR")

    Returns:
        JSON з полями amount, from_currency, to_currency, rate, result, source.
    """
    rate = _rate(from_currency, to_currency)
    return _dump({
        "amount": amount,
        "from_currency": from_currency,
        "to_currency": to_currency,
        "rate": round(rate, 4),
        "result": round(amount * rate, 2),
        "source": RATES_SOURCE,
    })


# ── Tool 3: кредитний калькулятор ────────────────────────────────────────────
class LoanPaymentInput(BaseModel):
    """Параметри ануїтетного кредиту."""

    principal: float = Field(description="Сума кредиту (тіло), напр. 500000")
    annual_rate: float = Field(description="Річна процентна ставка у відсотках, напр. 18 для 18%")
    years: int = Field(description="Строк кредиту в роках (1-40)")

    @field_validator("principal")
    @classmethod
    def check_principal(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума кредиту має бути додатною, отримано: {v}")
        return v

    @field_validator("annual_rate")
    @classmethod
    def check_rate(cls, v: float) -> float:
        if not 0 <= v <= 100:
            raise ValueError(f"Річна ставка має бути в діапазоні 0-100 %, отримано: {v}")
        return v

    @field_validator("years")
    @classmethod
    def check_years(cls, v: int) -> int:
        if not 1 <= v <= 40:
            raise ValueError(f"Строк кредиту має бути від 1 до 40 років, отримано: {v}")
        return v


def loan_payment(principal: float, annual_rate: float, years: int) -> dict:
    """Чиста функція розрахунку ануїтету (перевикористовується в тестах)."""
    n = years * 12
    r = annual_rate / 100 / 12
    monthly = principal / n if r == 0 else principal * r / (1 - (1 + r) ** -n)
    total = monthly * n
    return {
        "principal": principal,
        "annual_rate": annual_rate,
        "years": years,
        "months": n,
        "monthly_payment": round(monthly, 2),
        "total_paid": round(total, 2),
        "overpayment": round(total - principal, 2),
    }


@tool(args_schema=LoanPaymentInput)
def calculate_loan_payment(principal: float, annual_rate: float, years: int) -> str:
    """Розрахувати щомісячний платіж за ануїтетним кредитом та загальну переплату.

    Використовуйте для питань про кредит, іпотеку, автокредит: «який буде
    щомісячний платіж», «скільки я переплачу». Ставка передається у відсотках
    (18 означає 18% річних). Сума — у валюті кредиту.

    Приклад: calculate_loan_payment(principal=500000, annual_rate=18, years=5)

    Returns:
        JSON з полями monthly_payment, total_paid, overpayment, months.
    """
    return _dump(loan_payment(principal, annual_rate, years))


# ── Tool 4: складні відсотки / депозит ───────────────────────────────────────
class CompoundInterestInput(BaseModel):
    """Параметри депозиту зі складними відсотками."""

    principal: float = Field(description="Початкова сума вкладу, напр. 10000")
    annual_rate: float = Field(description="Річна ставка у відсотках, напр. 4.5 для 4.5%")
    years: int = Field(description="Строк вкладу в роках (1-50)")
    compounds_per_year: int = Field(
        default=12,
        description="Частота капіталізації на рік: 1 (щорічно), 4 (щокварталу), 12 (щомісяця), 365 (щодня)",
    )
    monthly_contribution: float = Field(
        default=0, description="Щомісячне поповнення вкладу (0, якщо поповнень немає)"
    )

    @field_validator("principal")
    @classmethod
    def check_principal(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума вкладу має бути додатною, отримано: {v}")
        return v

    @field_validator("annual_rate")
    @classmethod
    def check_rate(cls, v: float) -> float:
        if not 0 <= v <= 100:
            raise ValueError(f"Річна ставка має бути в діапазоні 0-100 %, отримано: {v}")
        return v

    @field_validator("years")
    @classmethod
    def check_years(cls, v: int) -> int:
        if not 1 <= v <= 50:
            raise ValueError(f"Строк вкладу має бути від 1 до 50 років, отримано: {v}")
        return v

    @field_validator("compounds_per_year")
    @classmethod
    def check_compounds(cls, v: int) -> int:
        if v not in (1, 4, 12, 365):
            raise ValueError(f"compounds_per_year має бути одним із 1, 4, 12, 365; отримано: {v}")
        return v

    @field_validator("monthly_contribution")
    @classmethod
    def check_contribution(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Щомісячне поповнення не може бути від'ємним, отримано: {v}")
        return v


def compound_interest(
    principal: float,
    annual_rate: float,
    years: int,
    compounds_per_year: int = 12,
    monthly_contribution: float = 0,
) -> dict:
    """Чиста функція розрахунку депозиту (помісячна симуляція)."""
    balance = principal
    # Ефективна місячна ставка, еквівалентна заданій частоті капіталізації
    monthly_rate = (1 + annual_rate / 100 / compounds_per_year) ** (compounds_per_year / 12) - 1
    for _ in range(years * 12):
        balance = balance * (1 + monthly_rate) + monthly_contribution
    invested = principal + monthly_contribution * years * 12
    return {
        "principal": principal,
        "annual_rate": annual_rate,
        "years": years,
        "compounds_per_year": compounds_per_year,
        "monthly_contribution": monthly_contribution,
        "final_balance": round(balance, 2),
        "total_invested": round(invested, 2),
        "interest_earned": round(balance - invested, 2),
    }


@tool(args_schema=CompoundInterestInput)
def calculate_compound_interest(
    principal: float,
    annual_rate: float,
    years: int,
    compounds_per_year: int = 12,
    monthly_contribution: float = 0,
) -> str:
    """Розрахувати майбутню суму депозиту/інвестиції зі складними відсотками.

    Використовуйте для питань «скільки я матиму через N років», «який дохід
    дасть депозит», порівняння депозитів у різних валютах. Ставка у відсотках.
    Розрахунок ведеться у валюті вкладу; для порівняння різних валют спочатку
    отримайте курс (get_exchange_rate / convert_currency).

    Приклад: calculate_compound_interest(principal=10000, annual_rate=4, years=5)

    Returns:
        JSON з полями final_balance, total_invested, interest_earned.
    """
    return _dump(
        compound_interest(principal, annual_rate, years, compounds_per_year, monthly_contribution)
    )


# Список усіх tools для bind_tools / ToolNode
TOOLS = [get_exchange_rate, convert_currency, calculate_loan_payment, calculate_compound_interest]


if __name__ == "__main__":
    # Швидка демонстрація: успішні та неуспішні виклики
    print(get_exchange_rate.invoke({"base": "eur", "target": " UAH "}))
    print(convert_currency.invoke({"amount": 1500, "from_currency": "USD", "to_currency": "PLN"}))
    print(calculate_loan_payment.invoke({"principal": 500000, "annual_rate": 18, "years": 5}))
    print(calculate_compound_interest.invoke({"principal": 10000, "annual_rate": 4, "years": 5}))
    for bad in [
        lambda: convert_currency.invoke({"amount": -5, "from_currency": "USD", "to_currency": "EUR"}),
        lambda: get_exchange_rate.invoke({"base": "BTC", "target": "USD"}),
        lambda: calculate_loan_payment.invoke({"principal": 1000, "annual_rate": 150, "years": 5}),
    ]:
        try:
            bad()
        except Exception as e:  # noqa: BLE001 — демонстрація
            print(f"Validation error (очікувано): {type(e).__name__}: {e}".splitlines()[0])
            print("   ", str(e).splitlines()[1:3])
