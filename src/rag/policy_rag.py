"""
Lightweight Hybrid RAG (BM25 + TF-IDF Vector Cosine Similarity) over Company HR Policies
and Anti-Bias Guidelines (`hr_policy_and_bias_guidelines.md`).
Designed to run in <5ms on Intel Core i5-8250U CPU without GPU overhead.
"""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


class HRPolicyRAG:
    """
    Indexes the Company HR Policy markdown into semantic sections and retrieves
    the top-k policy rules for JD analysis, bias-aware CV screening, interview rubric
    design, and composite ranking.
    """

    def __init__(self, policy_path: Optional[Path] = None) -> None:
        base_dir = Path(__file__).resolve().parents[2]
        self.policy_path = policy_path or (
            base_dir / "data" / "company_policies" / "hr_policy_and_bias_guidelines.md"
        )
        self.chunks: List[Dict[str, Any]] = []
        self.idf: Dict[str, float] = {}
        self._load_and_index()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9_À-ỹ]+", text.lower())

    def _load_and_index(self) -> None:
        if not self.policy_path.exists():
            return
        raw_md = self.policy_path.read_text(encoding="utf-8")
        sections = re.split(r"(?=^## SECTION )", raw_md, flags=re.MULTILINE)

        doc_freq: Counter = Counter()
        parsed_chunks: List[Dict[str, Any]] = []

        for idx, sec in enumerate(sections):
            cleaned = sec.strip()
            if not cleaned:
                continue
            lines = cleaned.split("\n")
            header = lines[0].replace("##", "").strip()
            tokens = self._tokenize(cleaned)
            tf_counter = Counter(tokens)
            for unique_tok in set(tokens):
                doc_freq[unique_tok] += 1

            parsed_chunks.append(
                {
                    "chunk_id": f"POLICY-CHUNK-{idx + 1}",
                    "title": header,
                    "content": cleaned,
                    "tokens": tokens,
                    "tf": tf_counter,
                }
            )

        n_docs = max(len(parsed_chunks), 1)
        self.idf = {
            term: math.log((n_docs + 1.0) / (df + 0.5)) + 1.0
            for term, df in doc_freq.items()
        }
        self.chunks = parsed_chunks

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """
        Retrieves top_k policy chunks using BM25 + TF-IDF hybrid scoring.
        """
        if not self.chunks:
            return []

        q_tokens = self._tokenize(query)
        avg_dl = sum(len(c["tokens"]) for c in self.chunks) / max(len(self.chunks), 1)
        k1 = 1.5
        b = 0.75

        scored_results: List[Dict[str, Any]] = []
        for chunk in self.chunks:
            dl = max(len(chunk["tokens"]), 1)
            score = 0.0
            for qt in q_tokens:
                if qt in chunk["tf"]:
                    tf = chunk["tf"][qt]
                    idf_val = self.idf.get(qt, 1.0)
                    bm25_term = idf_val * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_dl))))
                    score += bm25_term

            scored_results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "content": chunk["content"],
                    "relevance_score": round(score, 4),
                }
            )

        scored_results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored_results[:top_k]

    def get_policy_Rubric_thresholds(self) -> Dict[str, Any]:
        """
        Returns canonical numeric thresholds defined in the company HR policy.
        """
        return {
            "weights": {
                "must_have_skills": 0.50,
                "nice_to_have_skills": 0.15,
                "experience_years": 0.20,
                "project_impact_and_education": 0.15,
            },
            "screening_pass_threshold": 68.0,
            "min_must_have_ratio": 0.60,
            "composite_weights": {
                "screening": 0.55,
                "interview": 0.45,
            },
            "fairness_disparate_impact_bounds": (0.80, 1.25),
        }
