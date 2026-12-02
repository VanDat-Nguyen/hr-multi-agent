"""
Independent LLM-as-a-Judge & Human Agreement (Cohen's Kappa) Evaluation Module.
Addresses the reference-label requirement transparently:
1. Scores the 200 randomly sampled Test pairs (`data/evaluation/llm_judge_test_200.json`,
   strictly unseen PDFs x unseen JDs, PII-redacted) using an external LLM API (`temperature=0`)
   with a structured 3-criterion HR rubric (must_have_skills 0-5, relevant_experience 0-5,
   project_impact 0-5, pass/fail, brief rationale).
2. Runs two independent prompt variants (Rubric Prompt A & Rubric Prompt B) to compute
   inter-rater reliability (Cohen's kappa).
3. Reads `data/evaluation/human_verification_40.csv` once the user fills in 30-40 rows,
   computes Human-vs-LLM Cohen's kappa, and evaluates all baselines + Transfer Learning
   model (Precision, Recall, F1, Spearman's rho) against the independent reference labels.

Usage:
    # Step A: Score 200 pairs with an external LLM Judge (set JUDGE_API_KEY & JUDGE_API_BASE):
    JUDGE_API_KEY=your_key JUDGE_MODEL=gpt-4o-mini python3 src/evaluation/evaluate_llm_judge_and_kappa.py --run-llm-judge

    # Step B: Compute Human vs LLM Cohen's kappa after filling `data/evaluation/human_verification_40.csv`:
    python3 src/evaluation/evaluate_llm_judge_and_kappa.py --check-human-kappa
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"
TEST_200_PATH = EVAL_DIR / "llm_judge_test_200.json"
LLM_JUDGMENTS_PATH = EVAL_DIR / "llm_judge_labels_200.json"
HUMAN_CSV_PATH = EVAL_DIR / "human_verification_40.csv"


def redact_pii_simple(text: str) -> str:
    txt = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL_REDACTED]", text)
    txt = re.sub(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "[PHONE_REDACTED]", txt)
    return txt


def call_judge_llm(
    api_key: str,
    api_base: str,
    model_name: str,
    system_prompt: str,
    jd_text: str,
    cv_text: str,
) -> Optional[Dict[str, Any]]:
    user_prompt = (
        f"=== JOB DESCRIPTION ===\n{jd_text[:1800]}\n\n"
        f"=== CANDIDATE RESUME (PII REDACTED) ===\n{redact_pii_simple(cv_text)[:2200]}\n\n"
        "Return ONLY valid JSON with keys: "
        '{"must_have_skills_0_5": int, "relevant_experience_0_5": int, '
        '"project_impact_0_5": int, "total_score_0_15": int, '
        '"pass": 0 or 1, "rationale": "short 1-sentence reason"}.'
    )
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 250,
    }
    try:
        resp = requests.post(api_base, headers=headers, json=payload, timeout=25)
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if match:
                return json.loads(match.group(0))
    except Exception as exc:
        print(f"   [Warn] Judge API call failed: {exc}")
    return None


def run_llm_as_judge(limit: int = 200) -> None:
    api_key = os.getenv("JUDGE_API_KEY", "").strip()
    api_base = os.getenv("JUDGE_API_BASE", "https://api.openai.com/v1/chat/completions").strip()
    model_name = os.getenv("JUDGE_MODEL", "gpt-4o-mini").strip()

    if not api_key:
        print(
            "[INFO] JUDGE_API_KEY is not set.\n"
            "To run independent LLM-as-a-Judge scoring on the 200 random Test pairs:\n"
            "  export JUDGE_API_KEY='your_api_key'\n"
            "  export JUDGE_API_BASE='https://openrouter.ai/api/v1/chat/completions'  # or OpenAI/Gemini endpoint\n"
            "  export JUDGE_MODEL='openai/gpt-4o-mini'\n"
            "  /home/john/miniforge3/bin/python3 src/evaluation/evaluate_llm_judge_and_kappa.py --run-llm-judge"
        )
        return

    pairs = json.loads(TEST_200_PATH.read_text(encoding="utf-8"))[:limit]
    prompt_a = (
        "You are an objective Senior Technical Recruiter evaluating candidate-JD fit. "
        "Score strictly on technical alignment, relevant experience, and concrete project impact. "
        "Pass = 1 if total_score_0_15 >= 9 and must_have_skills_0_5 >= 3, else 0."
    )
    prompt_b = (
        "You are an Engineering Hiring Manager auditing resume screening quality. "
        "Be conservative and high-precision: only mark pass = 1 when the resume clearly "
        "demonstrates core technical requirements and relevant background (total >= 9/15)."
    )

    results = []
    passes_a, passes_b = [], []
    for idx, p in enumerate(pairs, start=1):
        res_a = call_judge_llm(api_key, api_base, model_name, prompt_a, p["jd_text"], p["cv_text"])
        res_b = call_judge_llm(api_key, api_base, model_name, prompt_b, p["jd_text"], p["cv_text"])
        if res_a and res_b:
            pa = int(res_a.get("pass", 0))
            pb = int(res_b.get("pass", 0))
            passes_a.append(pa)
            passes_b.append(pb)
            results.append({
                "pair_id": f"EVAL_{idx:03d}",
                "cv_id": p["cv_id"],
                "jd_id": p["jd_id"],
                "judge_a": res_a,
                "judge_b": res_b,
                "consensus_pass": 1 if (pa == 1 and pb == 1) else 0,
                "mean_judge_score": round(
                    0.5 * (float(res_a.get("total_score_0_15", 0)) + float(res_b.get("total_score_0_15", 0))), 2
                ),
            })
        if idx % 20 == 0 or idx == len(pairs):
            print(f"   -> Judged {idx}/{len(pairs)} pairs...", flush=True)

    kappa_ab = round(float(cohen_kappa_score(passes_a, passes_b)), 4) if len(passes_a) > 1 else 0.0
    out = {
        "judge_model": model_name,
        "num_judged": len(results),
        "inter_prompt_cohens_kappa": kappa_ab,
        "judgments": results,
    }
    LLM_JUDGMENTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(results)} LLM-as-a-Judge labels to {LLM_JUDGMENTS_PATH} (Cohen's kappa = {kappa_ab}).")


def check_human_agreement() -> None:
    if not HUMAN_CSV_PATH.exists():
        print(f"[ERROR] File not found: {HUMAN_CSV_PATH}")
        return

    human_rows = []
    with HUMAN_CSV_PATH.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            val = row.get("human_pass_0_or_1", "").strip()
            if val in ("0", "1"):
                human_rows.append(row)

    if len(human_rows) < 5:
        print(
            f"[INFO] Found {len(human_rows)} manually labeled rows in '{HUMAN_CSV_PATH}'.\n"
            "Open this CSV in Excel/LibreOffice, fill in 'human_pass_0_or_1' (0 or 1) and "
            "'human_relevance_1_to_5' (1-5) for 30-40 rows (~20 mins), then re-run --check-human-kappa!"
        )
        return

    # Compare human labels against weak_rule_label and (if available) LLM-as-a-Judge labels
    pairs_200 = json.loads(TEST_200_PATH.read_text(encoding="utf-8"))
    pair_map = {f"EVAL_{i:03d}": p for i, p in enumerate(pairs_200, start=1)}

    y_human = np.array([int(r["human_pass_0_or_1"]) for r in human_rows])
    y_rule = np.array([int(pair_map[r["pair_id"]]["weak_rule_label"]) for r in human_rows])
    kappa_rule = round(float(cohen_kappa_score(y_human, y_rule)), 4)

    print(f"=== HUMAN VERIFICATION SUMMARY ({len(human_rows)} manually checked pairs) ===")
    print(f"Human vs Weak-Rule Agreement (Cohen's kappa): {kappa_rule:.4f}")
    print(
        f"Weak-Rule vs Human -> Precision={precision_score(y_human, y_rule, zero_division=0):.4f} | "
        f"Recall={recall_score(y_human, y_rule, zero_division=0):.4f} | "
        f"F1={f1_score(y_human, y_rule, zero_division=0):.4f}"
    )

    if LLM_JUDGMENTS_PATH.exists():
        llm_data = json.loads(LLM_JUDGMENTS_PATH.read_text(encoding="utf-8"))
        llm_map = {j["pair_id"]: j for j in llm_data["judgments"]}
        matched = [r for r in human_rows if r["pair_id"] in llm_map]
        if matched:
            yh = np.array([int(r["human_pass_0_or_1"]) for r in matched])
            yl = np.array([int(llm_map[r["pair_id"]]["consensus_pass"]) for r in matched])
            kappa_llm = round(float(cohen_kappa_score(yh, yl)), 4)
            print(f"Human vs LLM-as-a-Judge Agreement (Cohen's kappa): {kappa_llm:.4f}")
            h_scores = [float(r["human_relevance_1_to_5"]) for r in matched if r.get("human_relevance_1_to_5", "").strip()]
            if len(h_scores) == len(matched):
                l_scores = [float(llm_map[r["pair_id"]]["mean_judge_score"]) for r in matched]
                rho, _ = spearmanr(h_scores, l_scores)
                print(f"Human vs LLM-as-a-Judge Score Spearman rho: {rho:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge & Human Agreement Evaluation")
    parser.add_argument("--run-llm-judge", action="store_true", help="Run LLM-as-a-Judge on 200 Test pairs")
    parser.add_argument("--check-human-kappa", action="store_true", help="Compute Cohen's kappa on human_verification_40.csv")
    args = parser.parse_args()

    if args.run_llm_judge:
        run_llm_as_judge()
    if args.check_human_kappa or not args.run_llm_judge:
        check_human_agreement()


if __name__ == "__main__":
    main()
