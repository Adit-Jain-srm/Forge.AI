from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeBackend  # noqa: E402

from forgeai import llm  # noqa: E402
from forgeai.config import get_settings  # noqa: E402
from forgeai.retrieval import index as index_mod  # noqa: E402

HR_LEAVE = """Annual Leave Policy

Full-time staff accrue 22 working days of annual leave per calendar year.

A maximum of 5 unused days may be carried into the next year with manager approval.

Leave requests of 5 or more consecutive days require at least 14 calendar days notice.

Part-time staff accrue annual leave proportional to contracted hours.

Sick Leave

Staff receive 10 paid sick days per year.

Absences of more than 2 consecutive working days require a medical certificate.

Unused sick days do not carry over into the following calendar year.

Parental Leave

Primary caregivers receive 16 weeks of paid parental leave.

Secondary caregivers receive 4 weeks of paid parental leave.

Adoption leave mirrors primary caregiver parental leave at 16 weeks paid.
"""

HR_EXPENSES = """Expense Policy

Expense claims must be submitted within 30 days of the transaction date.

Meal limits while travelling are USD 60 per day domestic and USD 85 per day international.

Alcohol is not reimbursable except when hosting external customers with director approval.

Ride-hail after 21:00 local time is reimbursable up to USD 40 with manager approval.

Home office stipend of USD 250 is available once per 24 months.

Gifts valued over USD 75 from vendors require Compliance approval.

Conflicts of interest must be disclosed to Compliance within 7 days.

Train fares for client visits are reimbursable at standard class only.

Overnight hotels are capped at USD 180 per night without VP approval.
"""

CATALOGUE = """sku,description,unit_price_usd
SP-1001,Main seawater pump impeller,420.00
SP-2101,Fuel injector nozzle set,1180.00
SP-5501,Purifier bowl disc stack,2100.00
"""


@pytest.fixture(autouse=True)
def fake_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGEAI_CACHE_DIR", str(tmp_path / "cache"))
    get_settings.cache_clear()
    backend = FakeBackend()
    llm.set_backend(backend)
    index_mod._CACHE.clear()
    yield backend
    llm.set_backend(None)
    get_settings.cache_clear()


@pytest.fixture
def corpus(tmp_path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave_policy.md").write_text(HR_LEAVE, encoding="utf-8")
    (docs / "expense_policy.txt").write_text(HR_EXPENSES, encoding="utf-8")
    (docs / "catalogue.csv").write_text(CATALOGUE, encoding="utf-8")
    return docs
