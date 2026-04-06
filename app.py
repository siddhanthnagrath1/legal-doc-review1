"""
FastAPI server exposing the Legal Document Review environment
over HTTP following the OpenEnv interface spec.

Endpoints:
  POST /reset           → StepResult
  POST /step            → StepResult
  GET  /state           → LegalState
  GET  /health          → {"status": "ok"}
  GET  /tasks           → list of task metadata
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from env import LegalAction, LegalDocReviewEnv, StepResult
from env.contracts import TASK_REGISTRY
from env.models import LegalState

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Legal Document Review — OpenEnv",
    description=(
        "An OpenEnv-compliant environment for evaluating AI agents on "
        "real-world legal document review tasks."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Session store (simple in-memory; one env per session_id)
# ---------------------------------------------------------------------------

_sessions: Dict[str, LegalDocReviewEnv] = {}
_DEFAULT_SESSION = "default"


def _get_env(session_id: str) -> LegalDocReviewEnv:
    if session_id not in _sessions:
        raise HTTPException(
            status_code=400,
            detail=f"Session '{session_id}' not found. Call /reset first.",
        )
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: str = "task_easy"
    session_id: str = _DEFAULT_SESSION


class StepRequest(BaseModel):
    action: LegalAction
    session_id: str = _DEFAULT_SESSION


class StateRequest(BaseModel):
    session_id: str = _DEFAULT_SESSION


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "legal-doc-review-openenv"}


@app.get("/tasks")
def list_tasks() -> Dict[str, Any]:
    return {
        tid: {
            "id": cfg["id"],
            "difficulty": cfg["difficulty"],
            "description": cfg["description"],
            "max_steps": cfg["max_steps"],
            "required_actions": cfg["required_actions"],
        }
        for tid, cfg in TASK_REGISTRY.items()
    }


@app.post("/reset", response_model=StepResult)
def reset(req: ResetRequest) -> StepResult:
    """Start a new episode for the given task."""
    try:
        env = LegalDocReviewEnv(task_id=req.task_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    result = env.reset()
    _sessions[req.session_id] = env
    return result


@app.post("/step", response_model=StepResult)
def step(req: StepRequest) -> StepResult:
    """Execute one action and advance the episode."""
    env = _get_env(req.session_id)
    return env.step(req.action)


@app.get("/state")
def state(session_id: str = _DEFAULT_SESSION) -> LegalState:
    """Return the full internal state (for monitoring)."""
    env = _get_env(session_id)
    return env.state()


@app.post("/close")
def close(session_id: str = _DEFAULT_SESSION) -> Dict[str, str]:
    """Clean up a session."""
    if session_id in _sessions:
        _sessions[session_id].close()
        del _sessions[session_id]
    return {"status": "closed", "session_id": session_id}


# ---------------------------------------------------------------------------
# Gradio UI (HF Spaces friendly)
# ---------------------------------------------------------------------------

def build_gradio_ui():
    """Minimal Gradio demo for Hugging Face Spaces."""
    try:
        import gradio as gr
        import json

        def run_demo(task_id: str):
            env = LegalDocReviewEnv(task_id=task_id)
            result = env.reset()
            obs = result.observation
            return (
                f"**Task:** {obs.task_description}\n\n"
                f"**Contract Preview (first chunk):**\n"
                f"```\n{obs.document_chunks[0].text[:600]}...\n```\n\n"
                f"**Required Actions:** {TASK_REGISTRY[task_id]['required_actions']}\n"
                f"**Max Steps:** {obs.max_steps}"
            )

        demo = gr.Interface(
            fn=run_demo,
            inputs=gr.Dropdown(
                choices=list(TASK_REGISTRY.keys()),
                value="task_easy",
                label="Select Task",
            ),
            outputs=gr.Markdown(label="Environment Preview"),
            title="⚖️ Legal Document Review — OpenEnv",
            description=(
                "An OpenEnv-compliant benchmark for evaluating AI agents on "
                "legal contract analysis. Three tasks: easy → medium → hard.\n\n"
                "**API Endpoints:** `/reset` · `/step` · `/state` · `/tasks`"
            ),
        )
        return demo
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))

    # Mount Gradio if available
    gradio_app = build_gradio_ui()
    if gradio_app is not None:
        try:
            from gradio.routes import mount_gradio_app
            app = mount_gradio_app(app, gradio_app, path="/")
        except Exception:
            pass  # Gradio mount failed — serve API only

    uvicorn.run(app, host="0.0.0.0", port=port)
