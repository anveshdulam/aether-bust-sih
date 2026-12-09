"""Phase 2 Forecast Reliability Index & Indian District aggregation endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool

from app.ml.reliability import FRI_TIERS, summarize_fri_grid
from app.models.common import VarCode
from app.services.district_service import summarize_districts
from app.services.run_service import RunService, get_run_service

router = APIRouter(tags=["reliability"])


@router.get("/reliability-summary", summary="4-tier Forecast Reliability Index breakdown for a layer")
async def reliability_summary(
    run_id: Annotated[str, Query(min_length=1)],
    variable: VarCode,
    lead_time: Annotated[int, Query(ge=1, le=10)],
    svc: RunService = Depends(get_run_service),
) -> dict:
    p_bust = await run_in_threadpool(svc.layer_grid, run_id, variable, "p_bust", lead_time)
    summary = await run_in_threadpool(summarize_fri_grid, p_bust)
    return {
        "run_id": run_id,
        "variable": variable,
        "lead_time": int(lead_time),
        "calibrated": bool(svc.runner.calibrator.is_active),
        "tiers_spec": list(FRI_TIERS),
        **summary,
    }


@router.get("/district-summary", summary="Indian district-level NWP reliability breakdown")
async def district_summary(
    run_id: Annotated[str, Query(min_length=1)],
    variable: VarCode,
    lead_time: Annotated[int, Query(ge=1, le=10)],
    limit: Annotated[int, Query(ge=1, le=50)] = 32,
    svc: RunService = Depends(get_run_service),
) -> dict:
    p_bust = await run_in_threadpool(svc.layer_grid, run_id, variable, "p_bust", lead_time)
    conf = await run_in_threadpool(svc.layer_grid, run_id, variable, "confidence", lead_time)
    err = await run_in_threadpool(svc.layer_grid, run_id, variable, "error", lead_time)
    rows = await run_in_threadpool(summarize_districts, p_bust, conf, err)
    return {
        "run_id": run_id,
        "variable": variable,
        "lead_time": int(lead_time),
        "total": len(rows),
        "items": rows[:limit],
    }
