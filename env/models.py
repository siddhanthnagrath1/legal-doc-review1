"""
Typed Pydantic models for the Legal Document Review environment.
Implements the OpenEnv spec: Observation, Action, Reward, State.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Action space
# ---------------------------------------------------------------------------

class ActionType(str, Enum):
    EXTRACT_PARTIES      = "extract_parties"       # Identify contracting parties
    EXTRACT_DATES        = "extract_dates"          # Identify key dates
    EXTRACT_OBLIGATIONS  = "extract_obligations"    # List obligations per party
    FLAG_RISK_CLAUSES    = "flag_risk_clauses"      # Flag risky / unusual clauses
    CLASSIFY_CONTRACT    = "classify_contract"      # Classify contract type
    SUMMARIZE            = "summarize"              # Produce executive summary
    IDENTIFY_MISSING     = "identify_missing"       # Identify missing standard clauses
    FINISH               = "finish"                 # Signal task completion


class LegalAction(BaseModel):
    """Single action the agent takes in the environment."""

    action_type: ActionType = Field(
        ..., description="Which operation the agent is performing"
    )
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Action-specific data. "
            "extract_parties  -> {parties: [{name, role}]} "
            "extract_dates    -> {dates: [{label, date_str}]} "
            "extract_obligations -> {obligations: [{party, obligation}]} "
            "flag_risk_clauses   -> {clauses: [{title, severity, reason}]} "
            "classify_contract   -> {contract_type: str} "
            "summarize           -> {summary: str} "
            "identify_missing    -> {missing: [str]} "
            "finish              -> {} "
        ),
    )

    model_config = ConfigDict(use_enum_values=True)


# ---------------------------------------------------------------------------
# Observation space
# ---------------------------------------------------------------------------

class DocumentChunk(BaseModel):
    chunk_id: int
    text: str
    section: Optional[str] = None


class LegalObservation(BaseModel):
    """What the agent sees at each step."""

    task_id: str = Field(..., description="Unique task identifier")
    task_description: str = Field(..., description="Natural-language task objective")
    document_chunks: List[DocumentChunk] = Field(
        ..., description="Visible portions of the contract"
    )
    actions_taken: List[str] = Field(
        default_factory=list,
        description="History of action types already performed this episode"
    )
    current_extractions: Dict[str, Any] = Field(
        default_factory=dict,
        description="Accumulated agent extractions so far"
    )
    step_number: int = Field(0, description="Current step in the episode")
    max_steps: int = Field(10, description="Maximum allowed steps")
    last_action_feedback: Optional[str] = Field(
        None, description="Feedback on the previous action"
    )
    done: bool = Field(False, description="Whether the episode has ended")


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------

class LegalReward(BaseModel):
    """Reward signal returned after each step."""

    step_reward: float = Field(..., ge=-1.0, le=1.0, description="Reward for this step")
    cumulative_reward: float = Field(..., description="Total reward so far")
    partial_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Breakdown of sub-scores (accuracy, completeness, etc.)"
    )
    feedback: str = Field("", description="Human-readable feedback")


# ---------------------------------------------------------------------------
# State (internal — not exposed directly to agent)
# ---------------------------------------------------------------------------

class LegalState(BaseModel):
    """Full internal environment state (returned by state() endpoint)."""

    task_id: str
    episode_id: str
    step: int
    contract_text: str
    ground_truth: Dict[str, Any]
    agent_extractions: Dict[str, Any]
    actions_taken: List[str]
    rewards_history: List[float]
    done: bool
    total_reward: float


# ---------------------------------------------------------------------------
# Step result
# ---------------------------------------------------------------------------

class StepResult(BaseModel):
    observation: LegalObservation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
