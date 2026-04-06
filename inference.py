"""
inference.py — Baseline inference script for Legal Document Review OpenEnv.

STDOUT FORMAT (mandatory):
  [START] task=<task_name> env=legal-doc-review model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Environment variables:
  API_BASE_URL   — LLM endpoint (default: https://router.huggingface.co/v1)
  MODEL_NAME     — Model identifier (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN       — API key
  TASK_NAME      — One of: task_easy, task_medium, task_hard (default: task_easy)
  ENV_BASE_URL   — Legal doc review env API (default: http://localhost:7860)
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME    = os.getenv("TASK_NAME", "task_easy")
BENCHMARK    = "legal-doc-review"
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")
SESSION_ID   = f"inference_{int(time.time())}"

# Task-specific step budgets (match environment max_steps)
MAX_STEPS_MAP = {
    "task_easy":   6,
    "task_medium": 10,
    "task_hard":   15,
}
MAX_STEPS = MAX_STEPS_MAP.get(TASK_NAME, 10)

SUCCESS_THRESHOLD = 0.30   # score ≥ 0.30 → success
TEMPERATURE       = 0.2
MAX_TOKENS        = 1800

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    # Sanitise action string (no newlines)
    action_safe = action.replace("\n", " ").replace("\r", "")[:120]
    print(
        f"[STEP] step={step} action={action_safe} reward={reward:.2f} "
        f"done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client
# ---------------------------------------------------------------------------

def env_reset(task_id: str) -> Dict[str, Any]:
    r = requests.post(
        f"{ENV_BASE_URL}/reset",
        json={"task_id": task_id, "session_id": SESSION_ID},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_step(action_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(
        f"{ENV_BASE_URL}/step",
        json={
            "action": {"action_type": action_type, "payload": payload},
            "session_id": SESSION_ID,
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_close() -> None:
    try:
        requests.post(
            f"{ENV_BASE_URL}/close",
            params={"session_id": SESSION_ID},
            timeout=10,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert legal document reviewer with deep knowledge of contract law.

    You operate within a structured environment. Each turn, you must output EXACTLY
    ONE action as a JSON object with this schema:
    {
      "action_type": "<one of the allowed types>",
      "payload": { ... action-specific fields ... }
    }

    ALLOWED ACTION TYPES and their payload schemas:

    1. classify_contract
       payload: {"contract_type": "string describing the contract type"}

    2. extract_parties
       payload: {"parties": [{"name": "...", "role": "..."}, ...]}

    3. extract_dates
       payload: {"dates": [{"label": "...", "date_str": "..."}, ...]}

    4. extract_obligations
       payload: {"obligations": [{"party": "...", "obligation": "..."}, ...]}

    5. flag_risk_clauses
       payload: {"clauses": [{"title": "...", "severity": "low|medium|high", "reason": "..."}, ...]}

    6. identify_missing
       payload: {"missing": ["clause name 1", "clause name 2", ...]}

    7. summarize
       payload: {"summary": "Executive summary of the contract in 2-4 sentences"}

    8. finish
       payload: {}

    RULES:
    - Output ONLY the JSON object. No preamble, no explanation, no markdown fences.
    - Be thorough and accurate — quality of extraction is scored.
    - Perform all required actions before calling finish.
    - Do NOT repeat an action type you have already performed.
    """
).strip()


# ---------------------------------------------------------------------------
# Action planner (LLM call)
# ---------------------------------------------------------------------------

def get_next_action(
    client: OpenAI,
    task_description: str,
    contract_text: str,
    actions_taken: List[str],
    current_extractions: Dict[str, Any],
    last_feedback: Optional[str],
    step: int,
    max_steps: int,
) -> tuple[str, Dict[str, Any], str]:
    """
    Ask the LLM for the next action.
    Returns (action_type, payload, raw_text).
    """
    # Build context
    # Include contract text only on first few steps; later just reference it
    if step <= 2:
        contract_block = f"\n## CONTRACT TEXT\n{contract_text}\n"
    else:
        contract_block = (
            "\n## CONTRACT TEXT\n"
            "(Already provided. Use your extractions so far.)\n"
        )

    extractions_block = json.dumps(current_extractions, indent=2) if current_extractions else "{}"

    user_msg = textwrap.dedent(
        f"""
        ## TASK
        {task_description}

        ## STEP INFO
        Step: {step} / {max_steps}
        Actions already taken: {actions_taken if actions_taken else "none"}
        Remaining steps: {max_steps - step}
        Last feedback: {last_feedback or "none"}

        ## CURRENT EXTRACTIONS
        {extractions_block}
        {contract_block}

        Choose your NEXT action and output it as a single JSON object.
        Prioritise actions you haven't taken yet that are required by the task.
        When all required actions are done, call finish.
        """
    ).strip()

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        raw = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", flush=True)
        return "finish", {}, "finish fallback"

    # Parse JSON
    action_type, payload = _parse_action(raw)
    return action_type, payload, raw


def _parse_action(raw: str) -> tuple[str, Dict[str, Any]]:
    """Extract action_type and payload from LLM response."""
    # Strip markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
    if text.endswith("```"):
        text = "\n".join(text.split("\n")[:-1])
    text = text.strip()

    # Find JSON object
    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end == -1:
        return "finish", {}

    try:
        obj = json.loads(text[start : end + 1])
        action_type = obj.get("action_type", "finish")
        payload     = obj.get("payload", {})
        return action_type, payload
    except json.JSONDecodeError:
        return "finish", {}


# ---------------------------------------------------------------------------
# Run one episode
# ---------------------------------------------------------------------------

def run_episode(client: OpenAI, task_id: str) -> tuple[float, bool, List[float], int]:
    """
    Run a full episode on one task.
    Returns (score, success, rewards_list, steps_taken).
    """
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    last_feedback = None

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Reset environment
        result = env_reset(task_id)
        obs    = result["observation"]
        done   = result.get("done", False)

        # Reconstruct full contract text from chunks
        contract_text = "\n\n".join(
            chunk["text"] for chunk in obs.get("document_chunks", [])
        )
        task_description = obs.get("task_description", "")
        max_steps = obs.get("max_steps", MAX_STEPS)

        for step in range(1, max_steps + 1):
            if done:
                break

            actions_taken       = obs.get("actions_taken", [])
            current_extractions = obs.get("current_extractions", {})
            last_feedback       = obs.get("last_action_feedback")

            # Get LLM decision
            action_type, payload, raw = get_next_action(
                client=client,
                task_description=task_description,
                contract_text=contract_text,
                actions_taken=actions_taken,
                current_extractions=current_extractions,
                last_feedback=last_feedback,
                step=step,
                max_steps=max_steps,
            )

            # Execute action
            error_msg = None
            try:
                result      = env_step(action_type, payload)
                obs         = result["observation"]
                reward      = float(result.get("reward", 0.0))
                done        = result.get("done", False)
                last_feedback = obs.get("last_action_feedback")
            except Exception as exc:
                error_msg = str(exc)[:80]
                reward    = -0.05
                done      = False

            rewards.append(reward)
            steps_taken = step
            action_label = f"{action_type}({json.dumps(payload)[:60]})"
            log_step(step=step, action=action_label, reward=reward, done=done, error=error_msg)

            if done:
                break

        # Compute normalised score
        # Score = sum of positive rewards / theoretical max
        # We use the grader's terminal reward as the primary signal
        positive_sum = sum(r for r in rewards if r > 0)
        # Max possible: every action contributes ~0.20 on average
        max_possible = len(rewards) * 0.20 if rewards else 1.0
        score = min(positive_sum / max_possible, 1.0) if max_possible > 0 else 0.0

        # If terminal reward (last reward) is available and large, prioritise it
        if rewards and abs(rewards[-1]) > 0.1:
            # Blend: 40% trajectory, 60% terminal
            terminal = max(rewards[-1], 0.0)
            score = 0.40 * score + 0.60 * terminal

        score = round(min(max(score, 0.0), 1.0), 4)
        success = score >= SUCCESS_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error: {exc}", flush=True)
        score = 0.0
        success = False

    finally:
        env_close()
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score, success, rewards, steps_taken


# ---------------------------------------------------------------------------
# Main: run all 3 tasks
# ---------------------------------------------------------------------------

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY or "dummy")

    tasks = ["task_easy", "task_medium", "task_hard"]
    all_scores = []

    for task_id in tasks:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'='*60}", flush=True)
        score, success, rewards, steps = run_episode(client, task_id)
        all_scores.append(score)
        print(f"[SUMMARY] task={task_id} score={score:.3f} success={str(success).lower()} steps={steps}",
              flush=True)
        time.sleep(1)  # brief pause between tasks

    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\n{'='*60}", flush=True)
    print(f"[FINAL] avg_score={avg_score:.3f} tasks={len(all_scores)} "
          f"scores={','.join(f'{s:.3f}' for s in all_scores)}", flush=True)


if __name__ == "__main__":
    main()
