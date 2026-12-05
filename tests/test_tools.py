"""Unit-тести інструментів (Завдання 1): валідні та невалідні входи."""

import json

import pytest
from pydantic import ValidationError

from tools import (
    CompoundInterestInput,
    ConvertCurrencyInput,
    ExchangeRateInput,
    LoanPaymentInput,
    calculate_compound_interest,
    calculate_loan_payment,
    convert_currency,
    get_exchange_rate,
)


# ── get_exchange_rate ────────────────────────────────────────────────────────
def test_exchange_rate_ok_and_normalizes_case():
    data = json.loads(get_exchange_rate.invoke({"base": " eur ", "target": "uah"}))
    assert data["base"] == "EUR" and data["target"] == "UAH"
    assert data["rate"] == pytest.approx(45.1087, abs=1e-4)


@pytest.mark.parametrize("base,target,msg", [
    ("BTC", "USD", "не підтримується"),
    ("US", "EUR", "3 латинських"),
    ("USD", "USD", "відрізнятися"),
])
def test_exchange_rate_invalid(base, target, msg):
    with pytest.raises(ValidationError, match=msg):
        ExchangeRateInput(base=base, target=target)


# ── convert_currency ─────────────────────────────────────────────────────────
def test_convert_ok():
    data = json.loads(convert_currency.invoke(
        {"amount": 1500, "from_currency": "USD", "to_currency": "EUR"}))
    assert data["result"] == pytest.approx(1380.0)


@pytest.mark.parametrize("amount,msg", [(-5, "додатною"), (0, "додатною"), (2e9, "ліміт")])
def test_convert_invalid_amount(amount, msg):
    with pytest.raises(ValidationError, match=msg):
        ConvertCurrencyInput(amount=amount, from_currency="USD", to_currency="EUR")


def test_tool_invoke_raises_on_invalid():
    # Через tool.invoke валідація теж спрацьовує (ToolNode перетворить це на ToolMessage)
    with pytest.raises(ValidationError):
        convert_currency.invoke({"amount": -1, "from_currency": "USD", "to_currency": "EUR"})


# ── calculate_loan_payment ───────────────────────────────────────────────────
def test_loan_ok():
    data = json.loads(calculate_loan_payment.invoke(
        {"principal": 500000, "annual_rate": 18, "years": 5}))
    assert data["monthly_payment"] == pytest.approx(12696.71, abs=0.01)
    assert data["overpayment"] == pytest.approx(261802.82, abs=0.1)


def test_loan_zero_rate():
    data = json.loads(calculate_loan_payment.invoke(
        {"principal": 12000, "annual_rate": 0, "years": 1}))
    assert data["monthly_payment"] == 1000


@pytest.mark.parametrize("kwargs,msg", [
    ({"principal": -1, "annual_rate": 10, "years": 5}, "додатною"),
    ({"principal": 1000, "annual_rate": 150, "years": 5}, "0-100"),
    ({"principal": 1000, "annual_rate": 10, "years": 0}, "від 1 до 40"),
])
def test_loan_invalid(kwargs, msg):
    with pytest.raises(ValidationError, match=msg):
        LoanPaymentInput(**kwargs)


# ── calculate_compound_interest ──────────────────────────────────────────────
def test_compound_ok():
    data = json.loads(calculate_compound_interest.invoke(
        {"principal": 10000, "annual_rate": 4, "years": 5}))
    # Щомісячна капіталізація: 10000 * (1 + 0.04/12)^60
    assert data["final_balance"] == pytest.approx(10000 * (1 + 0.04 / 12) ** 60, abs=0.01)


def test_compound_with_contributions():
    data = json.loads(calculate_compound_interest.invoke(
        {"principal": 1000, "annual_rate": 0, "years": 1, "monthly_contribution": 100}))
    assert data["final_balance"] == 2200
    assert data["interest_earned"] == 0


@pytest.mark.parametrize("kwargs,msg", [
    ({"compounds_per_year": 7}, "1, 4, 12, 365"),
    ({"monthly_contribution": -10}, "ємним"),
    ({"years": 60}, "від 1 до 50"),
])
def test_compound_invalid(kwargs, msg):
    base = {"principal": 1000, "annual_rate": 5, "years": 5}
    with pytest.raises(ValidationError, match=msg):
        CompoundInterestInput(**{**base, **kwargs})


def test_schemas_have_descriptions():
    # LLM обирає tool за описами — кожне поле повинно мати description
    for t in (get_exchange_rate, convert_currency, calculate_loan_payment,
              calculate_compound_interest):
        assert t.description
        for name, prop in t.args.items():
            assert prop.get("description"), f"{t.name}.{name} без description"
