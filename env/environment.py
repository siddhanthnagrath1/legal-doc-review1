"""
LegalDocReviewEnv — OpenEnv-compliant legal document review environment.

Implements:
  reset()  → StepResult (initial observation)
  step()   → StepResult
  state()  → LegalState
  close()  → None
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .contracts import TASK_REGISTRY
from .graders import GRADERS
from .models import (
    ActionType,
    DocumentChunk,
    LegalAction,
    LegalObservation,
    LegalReward,
    LegalState,
    StepResult,
)


# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------

# Per-step rewards for completing an action type for the first time
ACTION_BASE_REWARDS: Dict[str, float] = {
    ActionType.CLASSIFY_CONTRACT:   0.05,
    ActionType.EXTRACT_PARTIES:     0.08,
    ActionType.EXTRACT_DATES:       0.06,
    ActionType.EXTRACT_OBLIGATIONS: 0.10,
    ActionType.FLAG_RISK_CLAUSES:   0.10,
    ActionType.IDENTIFY_MISSING:    0.06,
    ActionType.SUMMARIZE:           0.08,
    ActionType.FINISH:              0.00,  # terminal reward set via grader
}

PENALTY_DUPLICATE_ACTION = -0.02
PENALTY_FINISH_EARLY     = -0.10   # finishing before required actions done


class LegalDocReviewEnv:
    """
    Single-episode legal document review environment.
    One instance = one episode.
    """

    def __init__(self, task_id: str = "task_easy") -> None:
        if task_id not in TASK_REGISTRY:
            raise ValueError(
                f"Unknown task_id '{task_id}'. "
                f"Available: {list(TASK_REGISTRY.keys())}"
            )
        self._task_cfg = TASK_REGISTRY[task_id]
        self._task_id  = task_id
        self._episode_id: Optional[str] = None

        # Mutable episode state
        self._step: int = 0
        self._actions_taken: List[str] = []
        self._agent_extractions: Dict[str, Any] = {}
        self._rewards_history: List[float] = []
        self._total_reward: float = 0.0
        self._done: bool = False
        self._last_feedback: str = ""

    # -----------------------------------------------------------------------
    # OpenEnv interface
    # -----------------------------------------------------------------------

    def reset(self) -> StepResult:
        """Start a new episode and return the initial observation."""
        self._episode_id = str(uuid.uuid4())
        self._step = 0
        self._actions_taken = []
        self._agent_extractions = {}
        self._rewards_history = []
        self._total_reward = 0.0
        self._done = False
        self._last_feedback = "Episode started. Begin reviewing the contract."

        obs = self._build_observation()
        return StepResult(observation=obs, reward=0.0, done=False, info={})

    def step(self, action: LegalAction) -> StepResult:
        """Execute one action and return the new observation + reward."""
        if self._done:
            obs = self._build_observation()
            return StepResult(
                observation=obs,
                reward=0.0,
                done=True,
                info={"warning": "Episode already done; step ignored."},
            )

        self._step += 1
        action_type = action.action_type
        payload     = action.payload or {}

        # --- Compute step reward ---
        step_reward, feedback, grader_scores = self._compute_reward(action_type, payload)

        # --- Merge extractions ---
        self._merge_extractions(action_type, payload)
        self._actions_taken.append(action_type)
        self._rewards_history.append(step_reward)
        self._total_reward += step_reward
        self._last_feedback = feedback

        # --- Check done ---
        done = self._check_done(action_type)
        self._done = done

        obs = self._build_observation()
        info: Dict[str, Any] = {
            "grader_scores": grader_scores,
            "step": self._step,
            "total_reward": self._total_reward,
        }
        return StepResult(observation=obs, reward=step_reward, done=done, info=info)

    def state(self) -> LegalState:
        """Return full internal state (for monitoring / debugging)."""
        return LegalState(
            task_id=self._task_id,
            episode_id=self._episode_id or "",
            step=self._step,
            contract_text=self._task_cfg["contract"],
            ground_truth=self._task_cfg["ground_truth"],
            agent_extractions=self._agent_extractions,
            actions_taken=self._actions_taken,
            rewards_history=self._rewards_history,
            done=self._done,
            total_reward=self._total_reward,
        )

    def close(self) -> None:
        """Clean up resources (no-op for pure Python env)."""
        pass

    # -----------------------------------------------------------------------
    # Reward computation
    # -----------------------------------------------------------------------

    def _compute_reward(
        self, action_type: str, payload: Dict[str, Any]
    ) -> tuple[float, str, Dict]:
        grader_scores: Dict = {}

        # Penalise duplicate actions
        if action_type in self._actions_taken and action_type != ActionType.FINISH:
            return (
                PENALTY_DUPLICATE_ACTION,
                f"Duplicate action '{action_type}' penalised.",
                {},
            )

        # Max-steps penalty
        max_steps = self._task_cfg["max_steps"]
        if self._step > max_steps:
            return -0.05, "Exceeded max steps.", {}

        # FINISH action
        if action_type == ActionType.FINISH:
            return self._compute_finish_reward()

        # Base reward for the action type
        base = ACTION_BASE_REWARDS.get(action_type, 0.02)

        # Quality bonus: run grader sub-score for this specific action
        quality_bonus, feedback, grader_scores = self._quality_bonus(action_type, payload)

        step_reward = base + quality_bonus
        step_reward = round(max(-1.0, min(1.0, step_reward)), 4)
        return step_reward, feedback, grader_scores

    def _quality_bonus(
        self, action_type: str, payload: Dict[str, Any]
    ) -> tuple[float, str, Dict]:
        """Compute a quality bonus [0, 0.15] based on partial grader scoring."""
        gt = self._task_cfg["ground_truth"]

        if action_type == ActionType.CLASSIFY_CONTRACT:
            score, info = self._run_sub_grader("contract_type", payload.get("contract_type", ""), gt)
            return round(score * 0.15, 4), f"Type quality: {info}", {"contract_type": score}

        if action_type == ActionType.EXTRACT_PARTIES:
            from .graders import _score_parties
            score, info = _score_parties(payload.get("parties", []), gt["parties"])
            return round(score * 0.15, 4), f"Parties quality: {info}", {"parties": score}

        if action_type == ActionType.EXTRACT_DATES:
            from .graders import _score_dates
            score, info = _score_dates(payload.get("dates", []), gt.get("key_dates", []))
            return round(score * 0.12, 4), f"Dates quality: {info}", {"dates": score}

        if action_type == ActionType.EXTRACT_OBLIGATIONS:
            from .graders import _score_obligations
            score, info = _score_obligations(
                payload.get("obligations", []), gt.get("obligations", []))
            return round(score * 0.15, 4), f"Obligations quality: {info}", {"obligations": score}

        if action_type == ActionType.FLAG_RISK_CLAUSES:
            from .graders import _score_risk_clauses
            score, info = _score_risk_clauses(
                payload.get("clauses", []), gt.get("risk_clauses", []))
            return round(score * 0.15, 4), f"Risk clauses quality: {info}", {"risks": score}

        if action_type == ActionType.IDENTIFY_MISSING:
            from .graders import _score_missing_clauses
            score, info = _score_missing_clauses(
                payload.get("missing", []), gt.get("missing_clauses", []))
            return round(score * 0.12, 4), f"Missing clauses quality: {info}", {"missing": score}

        if action_type == ActionType.SUMMARIZE:
            from .graders import _score_summary
            score, info = _score_summary(
                payload.get("summary", ""), self._task_cfg["contract"])
            return round(score * 0.12, 4), f"Summary quality: {info}", {"summary": score}

        return 0.0, "Action recorded.", {}

    def _run_sub_grader(self, key: str, predicted: Any, gt: Dict) -> tuple[float, str]:
        """Run a targeted sub-grader for contract type."""
        from .graders import _score_contract_type
        if key == "contract_type":
            return _score_contract_type(predicted, gt)
        return 0.0, "unknown sub-grader"

    def _compute_finish_reward(self) -> tuple[float, str, Dict]:
        """Terminal reward: run the full task grader on accumulated extractions."""
        gt         = self._task_cfg["ground_truth"]
        grader_fn  = GRADERS[self._task_id]
        score, breakdown = grader_fn(
            self._agent_extractions, gt, self._task_cfg["contract"]
        )

        required = set(self._task_cfg["required_actions"])
        done_set  = set(self._actions_taken)
        missing_required = required - done_set

        # Penalise finishing before required actions are done
        early_penalty = PENALTY_FINISH_EARLY * len(missing_required) / max(len(required), 1)
        terminal_reward = round(max(-1.0, score + early_penalty), 4)

        feedback = (
            f"Episode finished. Grader score={score:.4f}. "
            f"Missing required actions: {missing_required or 'none'}. "
            f"Terminal reward={terminal_reward:.4f}."
        )
        return terminal_reward, feedback, breakdown

    # -----------------------------------------------------------------------
    # Extraction merging
    # -----------------------------------------------------------------------

    def _merge_extractions(self, action_type: str, payload: Dict[str, Any]) -> None:
        """Accumulate agent extractions into a unified dict."""
        if action_type == ActionType.CLASSIFY_CONTRACT:
            self._agent_extractions["contract_type"] = payload.get("contract_type", "")

        elif action_type == ActionType.EXTRACT_PARTIES:
            existing = self._agent_extractions.get("parties", [])
            new = payload.get("parties", [])
            # Merge by name (no duplicates)
            names = {p["name"].lower() for p in existing}
            for p in new:
                if p.get("name", "").lower() not in names:
                    existing.append(p)
                    names.add(p.get("name", "").lower())
            self._agent_extractions["parties"] = existing

        elif action_type == ActionType.EXTRACT_DATES:
            existing = self._agent_extractions.get("dates", [])
            existing.extend(payload.get("dates", []))
            self._agent_extractions["dates"] = existing

        elif action_type == ActionType.EXTRACT_OBLIGATIONS:
            existing = self._agent_extractions.get("obligations", [])
            existing.extend(payload.get("obligations", []))
            self._agent_extractions["obligations"] = existing

        elif action_type == ActionType.FLAG_RISK_CLAUSES:
            existing = self._agent_extractions.get("risk_clauses", [])
            existing.extend(payload.get("clauses", []))
            self._agent_extractions["risk_clauses"] = existing

        elif action_type == ActionType.SUMMARIZE:
            self._agent_extractions["summary"] = payload.get("summary", "")

        elif action_type == ActionType.IDENTIFY_MISSING:
            self._agent_extractions["missing"] = payload.get("missing", [])

    # -----------------------------------------------------------------------
    # Done condition
    # -----------------------------------------------------------------------

    def _check_done(self, action_type: str) -> bool:
        if action_type == ActionType.FINISH:
            return True
        if self._step >= self._task_cfg["max_steps"]:
            return True
        return False

    # -----------------------------------------------------------------------
    # Observation builder
    # -----------------------------------------------------------------------

    def _build_observation(self) -> LegalObservation:
        """Chunk the contract text and build the observation."""
        contract = self._task_cfg["contract"]
        chunks   = self._chunk_contract(contract)

        return LegalObservation(
            task_id=self._task_id,
            task_description=self._task_cfg["description"],
            document_chunks=chunks,
            actions_taken=list(self._actions_taken),
            current_extractions=dict(self._agent_extractions),
            step_number=self._step,
            max_steps=self._task_cfg["max_steps"],
            last_action_feedback=self._last_feedback,
            done=self._done,
        )

    def _chunk_contract(self, text: str) -> List[DocumentChunk]:
        """Split contract into numbered sections as chunks."""
        # Split on numbered sections (e.g. "1. SERVICES", "2. TERM")
        import re
        parts = re.split(r"\n(?=\d+\.\s+[A-Z])", text)
        chunks = []
        for i, part in enumerate(parts):
            section_match = re.match(r"(\d+\.\s+[A-Z ]+)", part)
            section = section_match.group(1).strip() if section_match else (
                "PREAMBLE" if i == 0 else f"SECTION_{i}"
            )
            chunks.append(DocumentChunk(chunk_id=i, text=part.strip(), section=section))
        return chunks
