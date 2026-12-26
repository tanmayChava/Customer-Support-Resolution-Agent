import json
from collections import Counter
from pathlib import Path

import httpx

from app.main import app
from evals.schemas import EvalCase

DATASETS_DIR = Path(__file__).resolve().parents[2] / "evals" / "datasets"


def test_eval_datasets_match_schema_and_split_counts() -> None:
    """Dataset has 60 valid cases: 10 per category, with 3-4 heldout per category."""
    dev_raw = json.loads((DATASETS_DIR / "dev_cases.json").read_text(encoding="utf-8"))
    heldout_raw = json.loads(
        (DATASETS_DIR / "heldout_cases.json").read_text(encoding="utf-8")
    )

    dev_cases = [EvalCase.model_validate(item) for item in dev_raw]
    heldout_cases = [EvalCase.model_validate(item) for item in heldout_raw]
    all_cases = dev_cases + heldout_cases

    assert len(all_cases) == 60
    assert len({c.case_id for c in all_cases}) == 60
    assert all(c.split == "dev" for c in dev_cases)
    assert all(c.split == "heldout" for c in heldout_cases)

    cat_totals = Counter(c.category for c in all_cases)
    heldout_by_cat = Counter(c.category for c in heldout_cases)
    assert len(cat_totals) == 6
    for cat, count in cat_totals.items():
        assert count == 10, f"Category {cat} expected 10 cases, got {count}"
        assert 3 <= heldout_by_cat[cat] <= 4, (
            f"Category {cat} expected 3-4 heldout, got {heldout_by_cat[cat]}"
        )


async def test_demo_ui_serves_all_five_panels() -> None:
    """GET /ui serves the 5-panel demo console wired to FastAPI endpoints."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.get("/ui")

    assert resp.status_code == 200
    html = resp.text
    for expected in (
        "1. Customer Complaint",
        "2. Workflow Timeline",
        "3. Evidence &amp; Policy",
        "4. Reviewer Approval Queue",
        "5. Verified Outcome",
        "timeout_after_accept",
        "/tickets",
        "/events",
        "/messages",
        "/approvals",
        "/demo/faults",
    ):
        assert expected in html
