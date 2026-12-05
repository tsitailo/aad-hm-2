"""Валідація ризикового переказу. Граф і LLM не потрібні."""

import json

import pytest
from pydantic import ValidationError

from hitl import TransferFundsInput, transfer_funds


def test_transfer_ok():
    data = json.loads(
        transfer_funds.invoke(
            {
                "from_account": " ua123456 ",
                "to_account": "UA654321",
                "amount": 5000,
                "currency": "uah",
            }
        )
    )
    assert data["status"] == "transferred"
    assert data["from_account"] == "UA123456"
    assert data["currency"] == "UAH"
    assert data["amount"] == 5000


@pytest.mark.parametrize(
    "payload, message",
    [
        (
            {"from_account": "UA1", "to_account": "UA654321", "amount": 10, "currency": "UAH"},
            "щонайменше 4",
        ),
        (
            {"from_account": "UA123456", "to_account": "UA123456", "amount": 10, "currency": "UAH"},
            "відрізнятися",
        ),
        (
            {"from_account": "UA123456", "to_account": "UA654321", "amount": -5, "currency": "UAH"},
            "додатною",
        ),
        (
            {"from_account": "UA123456", "to_account": "UA654321", "amount": 10, "currency": "BTC"},
            "не підтримується",
        ),
    ],
)
def test_transfer_invalid(payload, message):
    with pytest.raises(ValidationError, match=message):
        TransferFundsInput(**payload)
