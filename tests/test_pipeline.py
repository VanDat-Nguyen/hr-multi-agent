"""
Automated Unit & Integration Tests for the CrewAI Hierarchical HR Automation Project.
Run with:
    python3 tests/test_pipeline.py
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.crew_pipeline import HierarchicalRecruitmentCrew
from src.database.mongo_state import SharedMongoState
from src.evaluation.evaluate_pipeline import run_full_benchmark
from src.parsers.cv_docling_parser import CVDoclingParser
from src.rag.policy_rag import HRPolicyRAG


class TestHRMultiAgentPipeline(unittest.TestCase):
    def test_rag_policy_retrieval(self) -> None:
        rag = HRPolicyRAG()
        chunks = rag.retrieve("Chính sách ẩn danh giới tính tuổi tác chống thiên vị", top_k=2)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertIn("BIAS", chunks[0]["title"].upper())

    def test_pdf_parser_and_pii_redaction(self) -> None:
        parser = CVDoclingParser()
        sample_pdf = PROJECT_ROOT / "data" / "sample_pdfs" / "CV-0001.pdf"
        self.assertTrue(sample_pdf.exists())
        extracted_text = parser.extract_text_from_pdf(sample_pdf)
        parsed = parser.parse_cv_to_structured_dict(extracted_text)
        self.assertEqual(parsed["cv_id"], "CV-0001")
        self.assertIn("[REDACTED", parsed["bias_redacted_text"])

    def test_hierarchical_crew_execution(self) -> None:
        report = run_full_benchmark()
        kpis = report["kpi_verification"]
        self.assertTrue(kpis["cv_screening_precision"]["passed"])
        self.assertGreaterEqual(kpis["cv_screening_precision"]["value"], 0.88)
        self.assertTrue(kpis["interview_question_quality_judge"]["passed"])
        self.assertGreaterEqual(kpis["interview_question_quality_judge"]["value"], 4.0)
        self.assertTrue(kpis["ranking_spearman_correlation"]["passed"])
        self.assertGreaterEqual(kpis["ranking_spearman_correlation"]["mean_across_50_jds"], 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
