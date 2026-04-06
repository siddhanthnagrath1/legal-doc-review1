#!/usr/bin/env python3
"""
validate.py — Pre-submission validation for Legal Document Review OpenEnv.

Checks:
  1. openenv.yaml is valid and complete
  2. Typed models import correctly
  3. reset() produces clean state
  4. step() works and returns rewards in [0, 1]
  5. state() returns full state
  6. All 3 tasks loadable with graders scoring [0, 1]
  7. Graders are deterministic (same input → same output)
  8. Dockerfile exists
  9. inference.py exists in root
  10. Required env vars documented

Usage:
  python validate.py
"""

from __future__ import annotations

import importlib
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = PASS if condition else FAIL
    line = f"  {status} {label}"
    if detail:
        line += f"  [{detail}]"
    print(line)
    return condition


def section(title: str) -> None:
    print(f"\n{'─'*50}")
    print(f"  {title}")
    print(f"{'─'*50}")


def run_validation() -> int:
    failures = 0

    # ------------------------------------------------------------------
    section("1. File Structure")
    # ------------------------------------------------------------------
    for fname in ["openenv.yaml", "Dockerfile", "inference.py",
                  "requirements.txt", "app.py"]:
        ok = os.path.exists(os.path.join(ROOT, fname))
        if not check(f"{fname} exists", ok):
            failures += 1

    env_dir = os.path.join(ROOT, "env")
    for fname in ["__init__.py", "models.py", "environment.py",
                  "graders.py", "contracts.py"]:
        ok = os.path.exists(os.path.join(env_dir, fname))
        if not check(f"env/{fname} exists", ok):
            failures += 1

    # ------------------------------------------------------------------
    section("2. openenv.yaml Validation")
    # ------------------------------------------------------------------
    yaml_path = os.path.join(ROOT, "openenv.yaml")
    try:
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)

        check("Has 'name' field", "name" in cfg, cfg.get("name", ""))
        check("Has 'version' field", "version" in cfg)
        check("Has 'tasks' field", "tasks" in cfg)
        check("Has 3+ tasks", len(cfg.get("tasks", [])) >= 3,
              f"found {len(cfg.get('tasks', []))}")
        check("Has 'action_space'", "action_space" in cfg)
        check("Has 'observation_space'", "observation_space" in cfg)
        check("Has 'reward' field", "reward" in cfg)
        check("Has 'endpoints'", "endpoints" in cfg)

        for task in cfg.get("tasks", []):
            tid = task.get("id", "?")
            check(f"Task '{tid}' has difficulty", "difficulty" in task)
            check(f"Task '{tid}' has max_steps", "max_steps" in task)
            check(f"Task '{tid}' has score_range", "score_range" in task)
    except Exception as e:
        print(f"  {FAIL} openenv.yaml parse error: {e}")
        failures += 1

    # ------------------------------------------------------------------
    section("3. Model Imports")
    # ------------------------------------------------------------------
    try:
        from env.models import (
            LegalAction, LegalObservation, LegalReward,
            LegalState, StepResult, ActionType
        )
        check("LegalAction importable", True)
        check("LegalObservation importable", True)
        check("LegalReward importable", True)
        check("LegalState importable", True)
        check("StepResult importable", True)
        check("ActionType enum importable", True)

        # Verify model instantiation
        action = LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "test"}
        )
        check("LegalAction instantiates correctly", action is not None)
    except Exception as e:
        print(f"  {FAIL} Model import error: {e}")
        failures += 3

    # ------------------------------------------------------------------
    section("4. Environment Interface (reset / step / state)")
    # ------------------------------------------------------------------
    try:
        from env import LegalDocReviewEnv, LegalAction, ActionType

        for task_id in ["task_easy", "task_medium", "task_hard"]:
            env = LegalDocReviewEnv(task_id)
            result = env.reset()

            ok_obs  = result.observation is not None
            ok_rew  = result.reward == 0.0
            ok_done = result.done is False
            check(f"[{task_id}] reset() returns valid StepResult",
                  ok_obs and ok_rew and ok_done)
            if not (ok_obs and ok_rew and ok_done):
                failures += 1

            # Step with a classify action
            step_result = env.step(LegalAction(
                action_type=ActionType.CLASSIFY_CONTRACT,
                payload={"contract_type": "test contract"}
            ))
            ok_reward = -1.0 <= step_result.reward <= 1.0
            check(f"[{task_id}] step() reward in [-1, 1]",
                  ok_reward, f"reward={step_result.reward:.4f}")
            if not ok_reward:
                failures += 1

            # State
            state = env.state()
            ok_state = (state.task_id == task_id and
                        state.step == 1 and
                        len(state.contract_text) > 100)
            check(f"[{task_id}] state() returns valid LegalState", ok_state)
            if not ok_state:
                failures += 1

            # Reset clears state
            env.reset()
            state2 = env.state()
            check(f"[{task_id}] reset() clears state",
                  state2.step == 0 and len(state2.actions_taken) == 0)

    except Exception as e:
        print(f"  {FAIL} Environment interface error: {e}")
        failures += 3

    # ------------------------------------------------------------------
    section("5. Grader Validation (determinism + range)")
    # ------------------------------------------------------------------
    try:
        from env.graders import grade_easy, grade_medium, grade_hard
        from env.contracts import (
            GROUND_TRUTH_EASY, GROUND_TRUTH_MEDIUM,
            GROUND_TRUTH_HARD, CONTRACT_HARD
        )

        graders = [
            ("task_easy",   lambda: grade_easy({}, GROUND_TRUTH_EASY)),
            ("task_medium", lambda: grade_medium({}, GROUND_TRUTH_MEDIUM)),
            ("task_hard",   lambda: grade_hard({}, GROUND_TRUTH_HARD, CONTRACT_HARD)),
        ]

        for name, fn in graders:
            score1, _ = fn()
            score2, _ = fn()
            check(f"[{name}] empty → score=0.0", score1 == 0.0, f"got {score1}")
            check(f"[{name}] score in [0, 1]", 0.0 <= score1 <= 1.0)
            check(f"[{name}] deterministic", score1 == score2,
                  f"{score1} vs {score2}")
            if score1 != 0.0 or not (0.0 <= score1 <= 1.0) or score1 != score2:
                failures += 1

        # Perfect score test — easy
        perfect_easy = {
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
        score, _ = grade_easy(perfect_easy, GROUND_TRUTH_EASY)
        check("task_easy perfect extraction → score ≥ 0.8",
              score >= 0.8, f"got {score:.4f}")
        if score < 0.8:
            failures += 1

    except Exception as e:
        print(f"  {FAIL} Grader validation error: {e}")
        failures += 1

    # ------------------------------------------------------------------
    section("6. Reward Shaping (partial progress)")
    # ------------------------------------------------------------------
    try:
        from env import LegalDocReviewEnv, LegalAction, ActionType

        env = LegalDocReviewEnv("task_easy")
        env.reset()

        rewards = []
        for act_type, payload in [
            (ActionType.CLASSIFY_CONTRACT,  {"contract_type": "service agreement"}),
            (ActionType.EXTRACT_PARTIES,    {"parties": [{"name": "Acme Software Solutions Inc.", "role": "Service Provider"}]}),
            (ActionType.EXTRACT_DATES,      {"dates": [{"label": "effective_date", "date_str": "January 15, 2024"}]}),
        ]:
            r = env.step(LegalAction(action_type=act_type, payload=payload)).reward
            rewards.append(r)

        non_zero = sum(1 for r in rewards if r != 0.0)
        check("Partial progress signals (non-zero rewards before FINISH)",
              non_zero >= 2, f"{non_zero}/3 non-zero")
        if non_zero < 2:
            failures += 1

        # Duplicate penalty
        r_dup = env.step(LegalAction(
            action_type=ActionType.CLASSIFY_CONTRACT,
            payload={"contract_type": "service agreement"}
        )).reward
        check("Duplicate action yields negative reward", r_dup < 0, f"reward={r_dup:.4f}")
        if r_dup >= 0:
            failures += 1

    except Exception as e:
        print(f"  {FAIL} Reward shaping check error: {e}")
        failures += 1

    # ------------------------------------------------------------------
    section("7. Task Registry")
    # ------------------------------------------------------------------
    try:
        from env.contracts import TASK_REGISTRY
        check("≥ 3 tasks registered", len(TASK_REGISTRY) >= 3,
              f"found {len(TASK_REGISTRY)}")
        difficulties = {cfg["difficulty"] for cfg in TASK_REGISTRY.values()}
        check("easy task present", "easy" in difficulties)
        check("medium task present", "medium" in difficulties)
        check("hard task present", "hard" in difficulties)

        for tid, cfg in TASK_REGISTRY.items():
            has_fields = all(
                k in cfg for k in
                ["id", "difficulty", "description", "contract",
                 "ground_truth", "required_actions", "max_steps"]
            )
            check(f"Task '{tid}' has all required fields", has_fields)
            if not has_fields:
                failures += 1
    except Exception as e:
        print(f"  {FAIL} Task registry error: {e}")
        failures += 1

    # ------------------------------------------------------------------
    section("8. inference.py Compliance Check")
    # ------------------------------------------------------------------
    inf_path = os.path.join(ROOT, "inference.py")
    try:
        with open(inf_path) as f:
            src = f.read()
        check("Uses OpenAI client",       "from openai import OpenAI" in src or "OpenAI(" in src)
        check("[START] log present",      "log_start" in src or "[START]" in src)
        check("[STEP] log present",       "log_step" in src or "[STEP]" in src)
        check("[END] log present",        "log_end" in src or "[END]" in src)
        check("Reads HF_TOKEN",           "HF_TOKEN" in src)
        check("Reads API_BASE_URL",       "API_BASE_URL" in src)
        check("Reads MODEL_NAME",         "MODEL_NAME" in src)
        check("Runs all 3 tasks",         "task_easy" in src and "task_medium" in src and "task_hard" in src)
    except Exception as e:
        print(f"  {FAIL} inference.py check error: {e}")
        failures += 1

    # ------------------------------------------------------------------
    section("Summary")
    # ------------------------------------------------------------------
    print()
    if failures == 0:
        print(f"  {PASS} All checks passed! Ready to submit.")
    else:
        print(f"  {FAIL} {failures} check(s) failed. Fix before submitting.")
    print()

    return failures


if __name__ == "__main__":
    sys.exit(run_validation())
