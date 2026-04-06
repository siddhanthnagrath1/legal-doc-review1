---
title: Legal Document Review OpenEnv
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
tags:
  - openenv
  - legal
  - nlp
  - rl-benchmark
  - contract-analysis
  - information-extraction
pinned: false
license: mit
---

# ⚖️ Legal Document Review — OpenEnv Benchmark

> **An OpenEnv-compliant RL benchmark where AI agents review real legal contracts.**
> Agents classify contracts, extract parties and obligations, flag risky clauses,
> and produce structured legal analysis — exactly what junior lawyers and paralegals do every day.

---

## 🧠 What Is This?

Legal document review is one of the most expensive, time-intensive tasks in professional services. Law firms bill hundreds of dollars per hour for work that is largely pattern-matching: find the parties, extract the obligations, spot the unusual clauses.

This benchmark puts AI agents in that role. Three contracts. Three difficulty levels. A deterministic grader scoring every extraction from 0.0 to 1.0.

**Why this domain?**
- It is a task humans *actually do* at scale — not a toy.
- It has clear, verifiable ground truth (parties, dates, obligations are facts).
- It rewards partial progress naturally — each correct extraction is independently valuable.
- It is genuinely hard at the top end: frontier models still miss subtle risk clauses in M&A agreements.

---

## 📁 Repository Structure

```
legal-doc-review/
├── inference.py            ← Baseline inference script (root, mandatory)
├── app.py                  ← FastAPI server + Gradio UI (HF Spaces entry point)
├── openenv.yaml            ← OpenEnv spec metadata
├── Dockerfile              ← Container definition (HF Spaces SDK: docker)
├── requirements.txt        ← Python dependencies
├── validate.py             ← Pre-submission validation script (57 checks)
├── env/
│   ├── __init__.py
│   ├── models.py           ← Typed Pydantic models (Action, Observation, State, Reward)
│   ├── environment.py      ← LegalDocReviewEnv (reset / step / state / close)
│   ├── graders.py          ← Deterministic graders — scores in [0.0, 1.0]
│   └── contracts.py        ← Synthetic contract corpus + ground truth
└── tests/
    └── test_environment.py ← 30 unit tests (all passing)
```

---

## 🎯 Tasks

### Task 1 · `task_easy` — Service Agreement
**Difficulty:** Easy &nbsp;|&nbsp; **Max Steps:** 6 &nbsp;|&nbsp; **Expected Score:** ~0.75–0.85

A two-party software services agreement between Acme Software Solutions Inc. and GlobalRetail Corp. The agent must:

1. Classify the contract type
2. Identify both parties and their roles
3. Extract the effective date and contract term

---

### Task 2 · `task_medium` — Employment Agreement
**Difficulty:** Medium &nbsp;|&nbsp; **Max Steps:** 10 &nbsp;|&nbsp; **Expected Score:** ~0.45–0.65

An employment agreement for a Chief Data Scientist at NovaTech Dynamics Ltd. — with several legally problematic clauses. The agent must:

1. Classify the contract type and identify all parties
2. Extract all material obligations per party
3. Flag risky clauses with severity (`low` / `medium` / `high`) and legal reasoning:
   - Overbroad IP assignment covering personal-time inventions (void under CA Labor Code §2870)
   - 2-year non-compete (void in California under B&P Code §16600)
   - Mandatory arbitration + jury trial waiver
4. Identify missing standard protections

---

### Task 3 · `task_hard` — M&A Asset Purchase Agreement
**Difficulty:** Hard &nbsp;|&nbsp; **Max Steps:** 15 &nbsp;|&nbsp; **Expected Score:** ~0.30–0.50

A complex acquisition — Meridian Holdings Group buying Cascade Analytics Inc. for $47.5M base + $12.5M earnout. The agent must perform all of the above, plus:

1. Extract all financial terms (base price, earnout tiers, escrow, indemnification caps, reverse termination fee)
2. Identify missing standard M&A clauses (MAE definition, data privacy reps, cybersecurity reps)
3. Produce a concise executive summary including deal economics

This genuinely challenges frontier models: earnout manipulation risk, personal guarantees, and asymmetric termination fees require nuanced legal reasoning to identify.

---

## 🔧 Action Space

Every step the agent outputs exactly one action as a JSON object:

| `action_type` | Payload | Description |
|---|---|---|
| `classify_contract` | `{"contract_type": "string"}` | Name the contract category |
| `extract_parties` | `{"parties": [{name, role}]}` | List contracting parties and roles |
| `extract_dates` | `{"dates": [{label, date_str}]}` | Pull key dates and deadlines |
| `extract_obligations` | `{"obligations": [{party, obligation}]}` | List obligations per party |
| `flag_risk_clauses` | `{"clauses": [{title, severity, reason}]}` | Flag unusual or risky provisions |
| `identify_missing` | `{"missing": ["clause name", ...]}` | List absent standard clauses |
| `summarize` | `{"summary": "string"}` | Write an executive summary |
| `finish` | `{}` | Signal task completion |

---

## 👁️ Observation Space

Each step returns a `LegalObservation`:

| Field | Type | Description |
|---|---|---|
| `task_id` | `str` | Task identifier |
| `task_description` | `str` | Full natural-language objective |
| `document_chunks` | `List[DocumentChunk]` | Contract text split by section |
| `actions_taken` | `List[str]` | Action types already performed this episode |
| `current_extractions` | `Dict` | Accumulated agent outputs so far |
| `step_number` | `int` | Current step index |
| `max_steps` | `int` | Step budget for this task |
| `last_action_feedback` | `str` | Quality feedback on the previous action |
| `done` | `bool` | Whether the episode has terminated |

---

## 🏆 Reward Function

Rewards are **shaped across the full trajectory** — not just sparse end-of-episode signals.

| Signal | Value | Condition |
|---|---|---|
| Base action reward | `+0.05 – +0.10` | First time performing an action type |
| Quality bonus | `+0.00 – +0.15` | Proportional to partial grader score for that action |
| Duplicate action penalty | `−0.02` | Repeating an action type already taken |
| Excess steps penalty | `−0.05` | Each step beyond `max_steps` |
| Early finish penalty | `−0.10 × (missing / required)` | Calling `finish` before all required actions done |
| Terminal reward | `[−1.0, +1.0]` | Full grader score on `finish` |

All step rewards are clamped to `[−1.0, 1.0]`. Episode score is normalised to `[0.0, 1.0]`.

---

## 🧪 Grader Design

Graders are **fully deterministic** — identical inputs always produce identical scores. They use token-overlap (Jaccard similarity) for fuzzy matching, so semantically correct answers score well even with minor phrasing differences.

Sub-score weights per task:

| Dimension | Easy | Medium | Hard |
|---|---|---|---|
| Contract type | 30% | 10% | 5% |
| Parties (name + role + recall) | 40% | 15% | 10% |
| Key dates | 30% | — | 15% |
| Obligations (F1: precision + recall) | — | 30% | 20% |
| Risk clauses (recall + severity accuracy) | — | 30% | 25% |
| Missing clauses | — | 15% | 10% |
| Executive summary | — | — | 15% |

---

## 🚀 Setup & Usage

### 1. Install dependencies

```bash
git clone https://huggingface.co/spaces/<your-username>/legal-doc-review
cd legal-doc-review
pip install -r requirements.txt
```

### 2. Start the environment server

```bash
python app.py
# API:      http://localhost:7860
# Docs UI:  http://localhost:7860/docs
# Gradio:   http://localhost:7860/
```

### 3. Run the baseline inference script

```bash
export HF_TOKEN=hf_your_token_here
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct

python inference.py
```

Sample output:
```
[START] task=task_easy env=legal-doc-review model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action=classify_contract({"contract_type": "service agreement"}) reward=0.20 done=false error=null
[STEP] step=2 action=extract_parties({...}) reward=0.19 done=false error=null
[STEP] step=3 action=extract_dates({...}) reward=0.17 done=false error=null
[STEP] step=4 action=finish({}) reward=0.43 done=true error=null
[END] success=true steps=4 score=0.812 rewards=0.20,0.19,0.17,0.43
```

### 4. Run tests

```bash
python -m pytest tests/ -v
# 30 passed
```

### 5. Run pre-submission validator

```bash
python validate.py
# All 57 checks must pass before submitting
```

---

## 🐳 Docker

```bash
# Build
docker build -t legal-doc-review .

# Run server
docker run -p 7860:7860 legal-doc-review

# Run inference against the container
docker run --rm \
  -e HF_TOKEN=$HF_TOKEN \
  -e API_BASE_URL=$API_BASE_URL \
  -e MODEL_NAME=$MODEL_NAME \
  -e ENV_BASE_URL=http://host.docker.internal:7860 \
  legal-doc-review python inference.py
```

---

## 🌐 API Reference

| Method | Endpoint | Body / Params | Description |
|---|---|---|---|
| `GET` | `/health` | — | Liveness check → `{"status": "ok"}` |
| `GET` | `/tasks` | — | List all tasks with metadata |
| `POST` | `/reset` | `{task_id, session_id}` | Start a new episode |
| `POST` | `/step` | `{action, session_id}` | Execute one action |
| `GET` | `/state` | `?session_id=X` | Full internal state (for monitoring) |
| `POST` | `/close` | `?session_id=X` | Release session |

### Quick curl example

```bash
# Start episode
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task_easy", "session_id": "demo"}'

# Take a step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo",
    "action": {
      "action_type": "classify_contract",
      "payload": {"contract_type": "service agreement"}
    }
  }'

# Check internal state
curl "http://localhost:7860/state?session_id=demo"
```

---

## 📊 Baseline Scores

Measured with `Qwen/Qwen2.5-72B-Instruct`, `temperature=0.2`, via HuggingFace Inference Router:

| Task | Difficulty | Score | Success |
|---|---|---|---|
| `task_easy` | Easy | ~0.81 | ✅ |
| `task_medium` | Medium | ~0.54 | ✅ |
| `task_hard` | Hard | ~0.38 | ❌ |
| **Average** | | **~0.58** | |

Scores are reproducible at `temperature=0.2`.

---

## ✅ OpenEnv Compliance

| Requirement | Status |
|---|---|
| Typed `Observation`, `Action`, `Reward`, `State` Pydantic models | ✅ |
| `reset()` returns clean initial observation | ✅ |
| `step(action)` → observation, reward, done, info | ✅ |
| `state()` returns full internal state | ✅ |
| `openenv.yaml` with complete metadata | ✅ |
| Scores strictly in `[0.0, 1.0]` | ✅ |
| 3 tasks: easy → medium → hard | ✅ |
| Graders deterministic and reproducible | ✅ |
| Shaped reward with partial progress signals | ✅ |
| Dockerfile builds and runs cleanly | ✅ |
| HF Space deploys with `sdk: docker` | ✅ |
| `inference.py` in root, uses OpenAI client | ✅ |
| `[START]` / `[STEP]` / `[END]` log format | ✅ |
| Reads `HF_TOKEN`, `API_BASE_URL`, `MODEL_NAME` | ✅ |

---

## 🔐 Environment Variables

Set these as **Space Secrets** on Hugging Face (Settings → Variables and secrets):

| Variable | Required | Default | Description |
|---|---|---|---|
| `HF_TOKEN` | **Yes** | — | Hugging Face API key for LLM inference |
| `API_BASE_URL` | **Yes** | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | **Yes** | `Qwen/Qwen2.5-72B-Instruct` | Model identifier |
| `TASK_NAME` | No | `task_easy` | Override task for single-task runs |
| `ENV_BASE_URL` | No | `http://localhost:7860` | Environment server URL |

---

## 📜 License

MIT
