"""FastAPI & HTMX routes for longitudinal evaluation runs, diffing, and regression gates."""

from __future__ import annotations

from typing import Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance_copilot.config import UPL_DISCLAIMER_TEXT
from compliance_copilot.db.models import EvalCaseResultRow
from compliance_copilot.evals.gate import GateVerdict, evaluate_regression_gate
from compliance_copilot.evals.runner import (
    EvalRunRecord,
    compute_run_diff,
    list_eval_runs,
    load_eval_run,
)

router = APIRouter()


class EvalRunsResponse(BaseModel):
    runs: list[EvalRunRecord]
    count: int


def _session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    return cast(async_sessionmaker[AsyncSession], request.app.state.session_factory)


def _templates(request: Request) -> Jinja2Templates:
    return cast(Jinja2Templates, request.app.state.templates)


async def _resolve_pair(
    session_factory: async_sessionmaker[AsyncSession],
    run_a: str | None,
    run_b: str | None,
) -> tuple[EvalRunRecord, EvalRunRecord]:
    if run_a is not None and run_b is not None:
        rec_a = await load_eval_run(session_factory, run_a)
        rec_b = await load_eval_run(session_factory, run_b)
        if rec_a is None or rec_b is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested eval run ID(s) not found.",
            )
        return rec_a, rec_b

    recent = await list_eval_runs(session_factory, limit=2)
    if len(recent) < 2 and (run_a is None or run_b is None):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="At least 2 persisted eval runs are required to compute a diff.",
        )

    rec_b = recent[0] if run_b is None else await load_eval_run(session_factory, run_b)
    rec_a = recent[1] if run_a is None else await load_eval_run(session_factory, run_a)
    if rec_a is None or rec_b is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested eval run ID(s) not found.",
        )
    return rec_a, rec_b


@router.get("/api/v1/evals/runs", response_model=EvalRunsResponse)
async def get_eval_runs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> EvalRunsResponse:
    """List persisted evaluation runs ordered newest-first."""
    runs = await list_eval_runs(_session_factory(request), limit=limit)
    return EvalRunsResponse(runs=runs, count=len(runs))


@router.get("/api/v1/evals/diff")
async def get_eval_diff(
    request: Request,
    run_a: Annotated[str | None, Query()] = None,
    run_b: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """Compute metric deltas (run_b - run_a), defaulting to the latest 2 runs if omitted."""
    rec_a, rec_b = await _resolve_pair(_session_factory(request), run_a, run_b)
    diff = compute_run_diff(rec_a, rec_b)
    gate = evaluate_regression_gate(candidate=rec_b, baseline=rec_a)
    diff["gate_verdict"] = gate.model_dump(mode="json")
    return diff


@router.get("/ui/evals", response_class=HTMLResponse)
async def eval_dashboard(
    request: Request,
    run_a: Annotated[str | None, Query()] = None,
    run_b: Annotated[str | None, Query()] = None,
) -> HTMLResponse:
    """Render the longitudinal evaluation & drift diff HTMX/Jinja2 dashboard."""
    sf = _session_factory(request)
    runs = await list_eval_runs(sf, limit=25)

    diff: dict[str, Any] | None = None
    gate_verdict: GateVerdict | None = None
    candidate_run_id: str | None = None
    case_results: list[EvalCaseResultRow] = []

    if len(runs) >= 2 or (run_a is not None and run_b is not None):
        try:
            rec_a, rec_b = await _resolve_pair(sf, run_a, run_b)
            diff = compute_run_diff(rec_a, rec_b)
            gate_verdict = evaluate_regression_gate(candidate=rec_b, baseline=rec_a)
            candidate_run_id = rec_b.run_id
        except HTTPException:
            diff = None
            if runs:
                gate_verdict = evaluate_regression_gate(candidate=runs[0], baseline=None)
                candidate_run_id = runs[0].run_id
    elif runs:
        gate_verdict = evaluate_regression_gate(candidate=runs[0], baseline=None)
        candidate_run_id = runs[0].run_id

    if candidate_run_id is not None:
        async with sf() as db_sess:
            case_results = list(
                (
                    await db_sess.scalars(
                        select(EvalCaseResultRow)
                        .where(EvalCaseResultRow.eval_run_id == candidate_run_id)
                        .order_by(EvalCaseResultRow.case_id.asc())
                    )
                ).all()
            )

    return _templates(request).TemplateResponse(
        request=request,
        name="eval_dashboard.html",
        context={
            "disclaimer": UPL_DISCLAIMER_TEXT,
            "runs": runs,
            "diff": diff,
            "gate_verdict": gate_verdict,
            "candidate_run_id": candidate_run_id,
            "case_results": case_results,
        },
    )
