"""
Docling-Compatible CV PDF Parser & Bias-Aware PII Redactor.
- Uses `docling.document_converter.DocumentConverter` when installed (e.g. on Colab GPU).
- Automatically falls back to lightweight `pypdf` + Structured Markdown/JSON Parser on
  Intel Core i5-8250U / 8GB RAM laptops.
- Performs mandatory PII & Demographic Redaction (removing Name, Gender, Age) before
  CV_Screener agents evaluate the candidate.
"""

import io
import re
from pathlib import Path
from typing import Any, Dict, List, Union

try:
    from docling.document_converter import DocumentConverter  # type: ignore
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


class CVDoclingParser:
    """
    Parses PDF or raw text CVs into structured JSON fields and creates a bias-redacted
    markdown representation for the CV_Screener agents.
    """

    def __init__(self) -> None:
        self.engine_name = (
            "Docling DocumentConverter (IBM Docling)"
            if DOCLING_AVAILABLE
            else "Docling-Structured Adapter (pypdf + Layout Regex Engine)"
        )
        self._docling_converter = DocumentConverter() if DOCLING_AVAILABLE else None

    def extract_text_from_pdf(self, pdf_source: Union[str, Path, bytes]) -> str:
        if DOCLING_AVAILABLE and self._docling_converter is not None and not isinstance(pdf_source, bytes):
            try:
                conv_res = self._docling_converter.convert(str(pdf_source))
                return conv_res.document.export_to_markdown()
            except Exception:
                pass

        if PYPDF_AVAILABLE:
            try:
                if isinstance(pdf_source, bytes):
                    reader = PdfReader(io.BytesIO(pdf_source))
                else:
                    reader = PdfReader(str(pdf_source))
                pages_text = [page.extract_text() or "" for page in reader.pages]
                return "\n".join(pages_text).strip()
            except Exception as exc:
                return f"PDF parse fallback error: {exc}"

        if isinstance(pdf_source, (str, Path)) and Path(pdf_source).exists():
            return Path(pdf_source).read_text(encoding="utf-8", errors="ignore")
        return ""

    @staticmethod
    def redact_demographic_pii(raw_text: str) -> str:
        """
        Strips Full Name, Gender, and Age from the resume text to enforce
        Company HR Policy Section 3 (Bias-Aware & Fairness Policy).
        """
        redacted = re.sub(
            r"Full Name:\s*[^|\n]+\|\s*Gender:\s*[^|\n]+\|\s*Age:\s*\d+",
            "Full Name: [REDACTED_BY_BIAS_FILTER] | Gender: [REDACTED] | Age: [REDACTED]",
            raw_text,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(r"\b(Gender|Sex)\s*:\s*(Male|Female|Nam|Nữ)\b", "Gender: [REDACTED]", redacted, flags=re.I)
        redacted = re.sub(r"\bAge\s*:\s*\d+\b", "Age: [REDACTED]", redacted, flags=re.I)
        return redacted

    def parse_cv_to_structured_dict(self, raw_text: str, fallback_id: str = "CV-UPLOAD") -> Dict[str, Any]:
        """
        Extracts structured candidate attributes from raw text or PDF markdown output.
        """
        cv_id_match = re.search(r"CANDIDATE RESUME:\s*(CV-\d+|\S+)", raw_text)
        cv_id = cv_id_match.group(1).strip() if cv_id_match else fallback_id

        name_match = re.search(r"Full Name:\s*([^|\n]+)", raw_text)
        full_name = name_match.group(1).strip() if name_match else "Candidate " + cv_id

        gender_match = re.search(r"Gender:\s*(Male|Female|Other)", raw_text, flags=re.I)
        gender = gender_match.group(1).capitalize() if gender_match else "Unknown"

        age_match = re.search(r"Age:\s*(\d+)", raw_text)
        age = int(age_match.group(1)) if age_match else 28
        age_group = "35_and_above" if age >= 35 else "under_35"

        domain_match = re.search(r"Primary Domain:\s*([^\n]+)", raw_text)
        primary_domain = domain_match.group(1).strip() if domain_match else "Software Engineering"

        exp_match = re.search(r"Years of Experience:\s*(\d+)", raw_text)
        experience_years = int(exp_match.group(1)) if exp_match else 2

        edu_match = re.search(r"Education:\s*([^\n]+)", raw_text)
        education = edu_match.group(1).strip() if edu_match else "B.Sc. in Computer Science"

        gpa_match = re.search(r"GPA:\s*([0-9.]+)", raw_text)
        gpa = float(gpa_match.group(1)) if gpa_match else 3.2

        skills_match = re.search(r"Technical Skills:\s*([^\n]+)", raw_text)
        if skills_match:
            skills: List[str] = [s.strip() for s in skills_match.group(1).split(",") if s.strip()]
        else:
            skills = []

        impact_match = re.search(r"Key Projects & Impact\s*\((\w+)\s*Impact\):\s*([^\n]+)", raw_text)
        if impact_match:
            project_impact_tier = impact_match.group(1).strip()
            project_summary = impact_match.group(2).strip()
        else:
            project_impact_tier = "Medium"
            project_summary = "Developed and maintained software engineering components."

        depth_match = re.search(r"System Design Depth:\s*(\w+)", raw_text)
        system_design_depth = depth_match.group(1).strip() if depth_match else "Moderate"

        redacted_text = self.redact_demographic_pii(raw_text)

        return {
            "cv_id": cv_id,
            "full_name": full_name,
            "gender": gender,
            "age": age,
            "age_group": age_group,
            "primary_domain": primary_domain,
            "experience_years": experience_years,
            "education": education,
            "gpa": gpa,
            "skills": skills,
            "project_impact_tier": project_impact_tier,
            "project_summary": project_summary,
            "communication_clarity": 0.80,
            "system_design_depth": system_design_depth,
            "raw_text": raw_text,
            "bias_redacted_text": redacted_text,
            "parser_engine": self.engine_name,
        }
