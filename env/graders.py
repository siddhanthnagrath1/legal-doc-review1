"""
Deterministic graders for all three legal review tasks.
Each grader returns a float in [0.0, 1.0] plus a breakdown dict.

Scoring philosophy:
  - Exact / near-exact matches score full points.
  - Partial / fuzzy matches score partial points.
  - Each sub-dimension is weighted and summed.
  - The overall score is clamped to [0, 1].
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _token_overlap(a: str, b: str) -> float:
    """Jaccard token overlap between two strings."""
    ta = set(_normalize(a).split())
    tb = set(_normalize(b).split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _best_match(candidate: str, options: List[str]) -> float:
    """Return the highest token overlap between candidate and any option."""
    if not options:
        return 0.0
    return max(_token_overlap(candidate, o) for o in options)


def _score_parties(predicted: List[Dict], ground_truth: List[Dict]) -> Tuple[float, str]:
    """
    Score party extraction.
    Full points require correct name AND correct role for each party.
    """
    if not predicted:
        return 0.0, "No parties extracted"

    gt_names = [_normalize(p["name"]) for p in ground_truth]
    gt_roles = [_normalize(p["role"]) for p in ground_truth]

    name_scores, role_scores = [], []
    for pred in predicted:
        pred_name = _normalize(pred.get("name", ""))
        pred_role = _normalize(pred.get("role", ""))
        best_name = max(_token_overlap(pred_name, g) for g in gt_names)
        best_role = max(_token_overlap(pred_role, g) for g in gt_roles)
        name_scores.append(best_name)
        role_scores.append(best_role)

    # Recall: how many GT parties were found?
    recall_count = sum(
        1 for gt_name in gt_names
        if any(_token_overlap(gt_name, _normalize(p.get("name", ""))) > 0.5 for p in predicted)
    )
    recall = recall_count / len(ground_truth) if ground_truth else 1.0

    avg_name = sum(name_scores) / len(name_scores) if name_scores else 0.0
    avg_role = sum(role_scores) / len(role_scores) if role_scores else 0.0
    score = 0.4 * avg_name + 0.3 * avg_role + 0.3 * recall
    return round(score, 4), f"name={avg_name:.2f} role={avg_role:.2f} recall={recall:.2f}"


def _score_dates(predicted: List[Dict], ground_truth: List[Dict]) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No dates extracted"

    gt_dates = [(p["label"].lower(), p["date_str"].lower()) for p in ground_truth]
    matched = 0
    for pred in predicted:
        plabel = _normalize(pred.get("label", ""))
        pdate  = _normalize(pred.get("date_str", ""))
        for glabel, gdate in gt_dates:
            label_ok = _token_overlap(plabel, glabel) > 0.4
            date_ok  = _token_overlap(pdate, gdate)   > 0.4
            if label_ok and date_ok:
                matched += 1
                break

    recall = matched / len(gt_dates) if gt_dates else 1.0
    return round(recall, 4), f"matched={matched}/{len(gt_dates)}"


def _score_contract_type(predicted: str, ground_truth: Dict) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No contract type provided"
    pred_norm = _normalize(predicted)
    exact = _normalize(ground_truth["contract_type"])
    aliases = [_normalize(a) for a in ground_truth.get("contract_type_aliases", [])]
    targets = [exact] + aliases
    score = _best_match(pred_norm, targets)
    # Threshold: > 0.3 overlap → credit
    final = 1.0 if score > 0.3 else round(score * 2, 4)
    return final, f"overlap={score:.2f}"


def _score_obligations(
    predicted: List[Dict], ground_truth: List[Dict]
) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No obligations extracted"

    gt_texts = [_normalize(o["obligation"]) for o in ground_truth]
    gt_parties = [_normalize(o["party"]) for o in ground_truth]

    matched = 0
    for pred in predicted:
        p_obl = _normalize(pred.get("obligation", ""))
        p_party = _normalize(pred.get("party", ""))
        # Find best GT match by obligation text
        best_idx, best_score = -1, 0.0
        for i, gt_t in enumerate(gt_texts):
            s = _token_overlap(p_obl, gt_t)
            if s > best_score:
                best_score, best_idx = s, i
        if best_score > 0.25:
            party_score = _token_overlap(p_party, gt_parties[best_idx])
            # Combined: obligation found + party correctly attributed
            if party_score > 0.3:
                matched += 1
            else:
                matched += 0.5  # obligation found but party wrong

    recall = matched / len(ground_truth) if ground_truth else 1.0
    precision = matched / len(predicted) if predicted else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(f1, 4), f"precision={precision:.2f} recall={recall:.2f}"


def _score_risk_clauses(
    predicted: List[Dict], ground_truth: List[Dict]
) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No risk clauses flagged"

    gt_titles = [_normalize(r["title"]) for r in ground_truth]
    gt_severities = [r["severity"].lower() for r in ground_truth]

    found, severity_correct = 0, 0
    for pred in predicted:
        p_title = _normalize(pred.get("title", ""))
        p_reason = _normalize(pred.get("reason", ""))
        p_severity = pred.get("severity", "").lower()

        # Match against GT by title OR reason
        for i, gt_t in enumerate(gt_titles):
            title_sim = _token_overlap(p_title, gt_t)
            reason_sim = _token_overlap(p_reason, _normalize(ground_truth[i]["reason"]))
            if title_sim > 0.3 or reason_sim > 0.25:
                found += 1
                if p_severity == gt_severities[i]:
                    severity_correct += 1
                break

    recall = found / len(ground_truth) if ground_truth else 1.0
    sev_acc = severity_correct / found if found > 0 else 0.0
    score = 0.7 * recall + 0.3 * sev_acc
    return round(score, 4), f"recall={recall:.2f} severity_acc={sev_acc:.2f}"


def _score_missing_clauses(
    predicted: List[str], ground_truth: List[str]
) -> Tuple[float, str]:
    if not predicted:
        return 0.0, "No missing clauses identified"

    gt_norms = [_normalize(g) for g in ground_truth]
    matched = sum(
        1 for pred in predicted
        if _best_match(_normalize(pred), gt_norms) > 0.3
    )
    recall = matched / len(ground_truth) if ground_truth else 1.0
    return round(recall, 4), f"matched={matched}/{len(ground_truth)}"


def _score_summary(summary: str, contract_text: str) -> Tuple[float, str]:
    """
    Heuristic summary scoring:
    - Length check (not too short, not excessively long)
    - Key financial figures present (for hard task)
    - Coherence proxy: unique word ratio
    """
    if not summary or len(summary) < 50:
        return 0.0, "Summary too short"

    words = summary.lower().split()
    unique_ratio = len(set(words)) / len(words) if words else 0
    length_score = min(len(summary) / 500, 1.0)  # reward up to ~500 chars

    # Check for key numbers appearing in the hard contract
    key_figures = ["47,500,000", "47500000", "12,500,000", "earnout",
                   "escrow", "indemnif", "non-compete", "closing"]
    figure_hits = sum(1 for f in key_figures if f in summary.lower())
    figure_score = min(figure_hits / 4, 1.0)

    score = 0.3 * length_score + 0.3 * unique_ratio + 0.4 * figure_score
    return round(score, 4), f"length_score={length_score:.2f} figure_hits={figure_hits}"


# ---------------------------------------------------------------------------
# Per-task graders
# ---------------------------------------------------------------------------

def grade_easy(agent_extractions: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, Dict]:
    """
    Easy task grader: classify + parties + dates.
    Weights: type=0.30, parties=0.40, dates=0.30
    """
    scores: Dict[str, Any] = {}

    # Contract type
    predicted_type = agent_extractions.get("contract_type", "")
    type_score, type_info = _score_contract_type(predicted_type, ground_truth)
    scores["contract_type"] = {"score": type_score, "info": type_info}

    # Parties
    predicted_parties = agent_extractions.get("parties", [])
    party_score, party_info = _score_parties(predicted_parties, ground_truth["parties"])
    scores["parties"] = {"score": party_score, "info": party_info}

    # Dates
    predicted_dates = agent_extractions.get("dates", [])
    date_score, date_info = _score_dates(predicted_dates, ground_truth["key_dates"])
    scores["dates"] = {"score": date_score, "info": date_info}

    total = 0.30 * type_score + 0.40 * party_score + 0.30 * date_score
    return round(min(max(total, 0.0), 1.0), 4), scores


def grade_medium(agent_extractions: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[float, Dict]:
    """
    Medium task grader: type + parties + obligations + risks + missing.
    Weights: type=0.10, parties=0.15, obligations=0.30, risks=0.30, missing=0.15
    """
    scores: Dict[str, Any] = {}

    type_score, type_info = _score_contract_type(
        agent_extractions.get("contract_type", ""), ground_truth)
    scores["contract_type"] = {"score": type_score, "info": type_info}

    party_score, party_info = _score_parties(
        agent_extractions.get("parties", []), ground_truth["parties"])
    scores["parties"] = {"score": party_score, "info": party_info}

    obl_score, obl_info = _score_obligations(
        agent_extractions.get("obligations", []), ground_truth["obligations"])
    scores["obligations"] = {"score": obl_score, "info": obl_info}

    risk_score, risk_info = _score_risk_clauses(
        agent_extractions.get("risk_clauses", []), ground_truth["risk_clauses"])
    scores["risk_clauses"] = {"score": risk_score, "info": risk_info}

    miss_score, miss_info = _score_missing_clauses(
        agent_extractions.get("missing", []), ground_truth["missing_clauses"])
    scores["missing_clauses"] = {"score": miss_score, "info": miss_info}

    total = (0.10 * type_score + 0.15 * party_score +
             0.30 * obl_score + 0.30 * risk_score + 0.15 * miss_score)
    return round(min(max(total, 0.0), 1.0), 4), scores


def grade_hard(
    agent_extractions: Dict[str, Any],
    ground_truth: Dict[str, Any],
    contract_text: str = ""
) -> Tuple[float, Dict]:
    """
    Hard task grader: full M&A analysis.
    Weights: type=0.05, parties=0.10, obligations=0.20,
             dates=0.15, risks=0.25, missing=0.10, summary=0.15
    """
    scores: Dict[str, Any] = {}

    type_score, type_info = _score_contract_type(
        agent_extractions.get("contract_type", ""), ground_truth)
    scores["contract_type"] = {"score": type_score, "info": type_info}

    party_score, party_info = _score_parties(
        agent_extractions.get("parties", []), ground_truth["parties"])
    scores["parties"] = {"score": party_score, "info": party_info}

    obl_score, obl_info = _score_obligations(
        agent_extractions.get("obligations", []), ground_truth["obligations"])
    scores["obligations"] = {"score": obl_score, "info": obl_info}

    date_score, date_info = _score_dates(
        agent_extractions.get("dates", []), ground_truth["key_dates"])
    scores["dates"] = {"score": date_score, "info": date_info}

    risk_score, risk_info = _score_risk_clauses(
        agent_extractions.get("risk_clauses", []), ground_truth["risk_clauses"])
    scores["risk_clauses"] = {"score": risk_score, "info": risk_info}

    miss_score, miss_info = _score_missing_clauses(
        agent_extractions.get("missing", []), ground_truth["missing_clauses"])
    scores["missing_clauses"] = {"score": miss_score, "info": miss_info}

    summ_score, summ_info = _score_summary(
        agent_extractions.get("summary", ""), contract_text)
    scores["summary"] = {"score": summ_score, "info": summ_info}

    total = (0.05 * type_score + 0.10 * party_score +
             0.20 * obl_score + 0.15 * date_score +
             0.25 * risk_score + 0.10 * miss_score +
             0.15 * summ_score)
    return round(min(max(total, 0.0), 1.0), 4), scores


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

GRADERS = {
    "task_easy":   lambda extr, gt, text="": grade_easy(extr, gt),
    "task_medium": lambda extr, gt, text="": grade_medium(extr, gt),
    "task_hard":   grade_hard,
}
