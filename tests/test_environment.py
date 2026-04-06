"""
Tests for Legal Document Review OpenEnv.
Run with: python -m pytest tests/ -v
"""
import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from env import LegalDocReviewEnv, LegalAction, ActionType
from env.graders import grade_easy, grade_medium, grade_hard, _score_parties, _token_overlap
from env.contracts import TASK_REGISTRY, GROUND_TRUTH_EASY, GROUND_TRUTH_MEDIUM, GROUND_TRUTH_HARD


# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------

class TestUtils:
    def test_token_overlap_identical(self):
        assert _token_overlap("service agreement", "service agreement") == 1.0

    def test_token_overlap_zero(self):
        assert _token_overlap("apple", "orange") == 0.0

    def test_token_overlap_partial(self):
        score = _token_overlap("employment contract agreement", "service agreement")
        assert 0.0 < score < 1.0


# ---------------------------------------------------------------------------
# Grader tests
# ---------------------------------------------------------------------------

class TestGraderEasy:
    def test_perfect_score(self):
        extractions = {
            "contract_type": "service agreement",
            "parties": [
                {"name": "Acme Software Solutions Inc.", "role": "Service Provider"},
                {"name": "GlobalRetail Corp.", "role": "Client"},
            ],
            "dates": [
                {"label": "effective_date", "date_str": "January 15, 2024"},
                {"label": "term_length", "date_str": "12 months"},
            ],
        }
        score, breakdown = grade_easy(extractions, GROUND_TRUTH_EASY)
        assert score >= 0.8, f"Expected >= 0.8, got {score}"
        assert 0.0 <= score <= 1.0

    def test_empty_extractions(self):
        score, _ = grade_easy({}, GROUND_TRUTH_EASY)
        assert score == 0.0

    def test_partial_score(self):
        extractions = {
            "contract_type": "service agreement",
            "parties": [{"name": "Acme Software Solutions Inc.", "role": "Provider"}],
            # no dates
        }
        score, _ = grade_easy(extractions, GROUND_TRUTH_EASY)
        assert 0.0 < score < 1.0

    def test_score_in_range(self):
        for _ in range(3):
            score, _ = grade_easy(
                {"contract_type": "nda", "parties": [], "dates": []}, GROUND_TRUTH_EASY
            )
            assert 0.0 <= score <= 1.0


class TestGraderMedium:
    def test_perfect_obligations(self):
        gt_obligs = GROUND_TRUTH_MEDIUM["obligations"]
        extractions = {"obligations": gt_obligs}
        from env.graders import _score_obligations
        score, _ = _score_obligations(gt_obligs, gt_obligs)
        assert score >= 0.9

    def test_empty_medium(self):
        score, _ = grade_medium({}, GROUND_TRUTH_MEDIUM)
        assert score == 0.0

    def test_medium_score_range(self):
        extractions = {
            "contract_type": "employment agreement",
            "parties": GROUND_TRUTH_MEDIUM["parties"],
            "obligations": GROUND_TRUTH_MEDIUM["obligations"][:3],
            "risk_clauses": GROUND_TRUTH_MEDIUM["risk_clauses"][:2],
            "missing": GROUND_TRUTH_MEDIUM["missing_clauses"][:1],
        }
        score, _ = grade_medium(extractions, GROUND_TRUTH_MEDIUM)
        assert 0.0 <= score <= 1.0
        assert score > 0.3


class TestGraderHard:
    def test_hard_empty(self):
        score, _ = grade_hard({}, GROUND_TRUTH_HARD)
        assert score == 0.0

    def test_hard_full_extraction(self):
        extractions = {
            "contract_type": "asset purchase agreement",
            "parties": GROUND_TRUTH_HARD["parties"],
            "obligations": GROUND_TRUTH_HARD["obligations"],
            "dates": GROUND_TRUTH_HARD["key_dates"],
            "risk_clauses": GROUND_TRUTH_HARD["risk_clauses"],
            "missing": GROUND_TRUTH_HARD["missing_clauses"],
            "summary": (
                "This Asset Purchase Agreement involves Meridian Holdings Group LLC "
                "acquiring Cascade Analytics Inc. for a base price of $47,500,000 plus "
                "earnout of up to $12,500,000. The deal includes a $4,750,000 escrow, "
                "indemnification caps, a non-compete, and closing conditions. "
                "Notable risks include earnout manipulation and personal guarantee exposure."
            ),
        }
        score, breakdown = grade_hard(extractions, GROUND_TRUTH_HARD)
        assert score >= 0.7, f"Expected >= 0.7, got {score}. Breakdown: {breakdown}"
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Environment tests
# ---------------------------------------------------------------------------

class TestEnvironmentReset:
    def test_reset_returns_observation(self):
        env = LegalDocReviewEnv("task_easy")
        result = env.reset()
        assert result.observation is not None
        assert result.reward == 0.0
        assert result.done is False

    def test_reset_clears_state(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "service agreement"}
        ))
        env.reset()
        s = env.state()
        assert s.step == 0
        assert len(s.actions_taken) == 0

    def test_observation_has_chunks(self):
        env = LegalDocReviewEnv("task_easy")
        result = env.reset()
        assert len(result.observation.document_chunks) > 0

    def test_observation_has_task_description(self):
        env = LegalDocReviewEnv("task_medium")
        result = env.reset()
        assert "objectives" in result.observation.task_description.lower() or \
               len(result.observation.task_description) > 20

    def test_invalid_task_raises(self):
        with pytest.raises(ValueError):
            LegalDocReviewEnv("nonexistent_task")


class TestEnvironmentStep:
    def test_step_returns_reward(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        result = env.step(LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "service agreement"}
        ))
        assert result.reward > 0
        assert isinstance(result.reward, float)

    def test_duplicate_action_penalised(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "service agreement"}
        ))
        result = env.step(LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "service agreement"}
        ))
        assert result.reward < 0

    def test_finish_ends_episode(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(action_type=ActionType.CLASSIFY_CONTRACT,
                              payload={"contract_type": "service agreement"}))
        env.step(LegalAction(action_type=ActionType.EXTRACT_PARTIES,
                              payload={"parties": [{"name": "Acme Software Solutions Inc.", "role": "Service Provider"}]}))
        result = env.step(LegalAction(action_type=ActionType.FINISH, payload={}))
        assert result.done is True

    def test_step_after_done_ignored(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(action_type=ActionType.FINISH, payload={}))
        result = env.step(LegalAction(action_type=ActionType.CLASSIFY_CONTRACT,
                                       payload={"contract_type": "test"}))
        assert result.done is True

    def test_reward_in_range(self):
        env = LegalDocReviewEnv("task_medium")
        env.reset()
        for act in [ActionType.CLASSIFY_CONTRACT, ActionType.EXTRACT_PARTIES,
                    ActionType.EXTRACT_OBLIGATIONS, ActionType.FLAG_RISK_CLAUSES,
                    ActionType.IDENTIFY_MISSING]:
            result = env.step(LegalAction(action_type=act, payload={}))
            assert -1.0 <= result.reward <= 1.0

    def test_full_easy_episode(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(action_type=ActionType.CLASSIFY_CONTRACT,
                              payload={"contract_type": "service agreement"}))
        env.step(LegalAction(action_type=ActionType.EXTRACT_PARTIES,
                              payload={"parties": [
                                  {"name": "Acme Software Solutions Inc.", "role": "Service Provider"},
                                  {"name": "GlobalRetail Corp.", "role": "Client"},
                              ]}))
        env.step(LegalAction(action_type=ActionType.EXTRACT_DATES,
                              payload={"dates": [
                                  {"label": "effective_date", "date_str": "January 15, 2024"},
                                  {"label": "term_length", "date_str": "12 months"},
                              ]}))
        result = env.step(LegalAction(action_type=ActionType.FINISH, payload={}))
        assert result.done is True
        state = env.state()
        assert state.total_reward > 0


class TestEnvironmentState:
    def test_state_reflects_actions(self):
        env = LegalDocReviewEnv("task_easy")
        env.reset()
        env.step(LegalAction(action_type=ActionType.CLASSIFY_CONTRACT,
                              payload={"contract_type": "service agreement"}))
        s = env.state()
        assert "classify_contract" in s.actions_taken
        assert s.step == 1

    def test_state_contains_contract_text(self):
        env = LegalDocReviewEnv("task_hard")
        env.reset()
        s = env.state()
        assert len(s.contract_text) > 100

    def test_state_extractions_accumulate(self):
        env = LegalDocReviewEnv("task_medium")
        env.reset()
        env.step(LegalAction(action_type=ActionType.CLASSIFY_CONTRACT,
                              payload={"contract_type": "employment agreement"}))
        env.step(LegalAction(action_type=ActionType.EXTRACT_PARTIES,
                              payload={"parties": [{"name": "NovaTech Dynamics Ltd.", "role": "Employer"}]}))
        s = env.state()
        assert s.agent_extractions.get("contract_type") == "employment agreement"
        assert len(s.agent_extractions.get("parties", [])) == 1


# ---------------------------------------------------------------------------
# Task registry tests
# ---------------------------------------------------------------------------

class TestTaskRegistry:
    def test_three_tasks_exist(self):
        assert len(TASK_REGISTRY) >= 3

    def test_difficulty_progression(self):
        difficulties = {tid: TASK_REGISTRY[tid]["difficulty"] for tid in TASK_REGISTRY}
        assert "easy"   in difficulties.values()
        assert "medium" in difficulties.values()
        assert "hard"   in difficulties.values()

    def test_all_tasks_have_required_fields(self):
        required = ["id", "difficulty", "description", "contract", "ground_truth",
                    "required_actions", "max_steps"]
        for tid, cfg in TASK_REGISTRY.items():
            for field in required:
                assert field in cfg, f"Task '{tid}' missing field '{field}'"

    def test_ground_truth_valid(self):
        for tid, cfg in TASK_REGISTRY.items():
            gt = cfg["ground_truth"]
            assert "parties" in gt
            assert "contract_type" in gt
