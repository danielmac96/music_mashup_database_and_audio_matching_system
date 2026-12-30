"""The learning loop's endpoints (matcher/learning.py, readme §5.8).

GET  /api/learning                     what Settings' Learning readout shows
POST /api/learning/retrain             train now (a job; shadow-evaluated)
POST /api/learning/rollback            the model active before this one (a job)
POST /api/learning/activate/{id}       activate one model (a job; re-blends)
POST /api/learning/deactivate          the rules alone (a job; re-blends)
"""
from __future__ import annotations

import threading

from fastapi import APIRouter, HTTPException

from api import jobs
from api.workers import learning_worker

router = APIRouter()


@router.get("")
def learning_status() -> dict:
    from matcher.learning import status
    return status()


@router.post("/retrain")
def retrain() -> dict:
    return {"job_id": learning_worker.start_retrain("manual")}


def _switch(model_id, rollback=False) -> dict:
    job_id = jobs.new_job(kind="learn", message="Queued model change")
    threading.Thread(target=learning_worker.switch, args=(job_id, model_id, rollback),
                     daemon=True, name="learning-switch").start()
    return {"job_id": job_id}


@router.post("/rollback")
def rollback() -> dict:
    return _switch(None, rollback=True)


@router.post("/activate/{model_id}")
def activate(model_id: int) -> dict:
    from database.models import get_conn
    conn = get_conn()
    try:
        if not conn.execute("SELECT 1 FROM models WHERE id=?", (model_id,)).fetchone():
            raise HTTPException(status_code=404, detail="model not found")
    finally:
        conn.close()
    return _switch(model_id)


@router.post("/deactivate")
def deactivate() -> dict:
    return _switch(None)
