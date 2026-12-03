"""
Docling-Compatible Multi-Format CV/JD Parser & Bias-Aware PII Redactor.
- Multi-tier PDF extraction: Docling -> PyMuPDF (fitz) -> pdfplumber -> pypdf (layout + standard) -> optional pytesseract OCR.
- Multi-format support: `.pdf`, `.docx` (`python-docx` with stdlib `zipfile` + `xml.etree.ElementTree` fallback), and `.txt`.
- Handles multi-column CVs (TopCV/Canva), Vietnamese diacritics, and emits `parse_diagnostics` (`OK` / `LOW_TEXT` / `SCANNED_OR_EMPTY`).
- Performs configurable PII & Demographic Redaction (`Email`, `SĐT`, `Giới tính`, `Tuổi`, `Tên riêng`) with exact redaction counts.
"""

import io
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

try:
    from docling.document_converter import DocumentConverter  # type: ignore
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False

try:
    import fitz  # type: ignore  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import pdfplumber  # type: ignore
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import docx  # type: ignore  # python-docx
    PYTHON_DOCX_AVAILABLE = True
except ImportError:
    PYTHON_DOCX_AVAILABLE = False

try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False


DEFAULT_PII_FIELDS = ["Email", "SĐT", "Giới tính", "Tuổi", "Tên riêng"]

_DATA_AI_KEYWORDS = [
    "machine learning", "deep learning", "pytorch", "tensorflow", "nlp", "llm", "rag",
    "langchain", "data scientist", "data engineer", "data analyst", "computer vision",
    "ai engineer", "mlops", "pandas", "numpy", "spark", "hadoop", "power bi", "tableau",
    "scikit-learn", "xgboost", "transformers", "hugging face", "khoa học dữ liệu", "trí tuệ nhân tạo",
]

_SOFTWARE_IT_KEYWORDS = [
    "software engineer", "developer", "lập trình viên", "backend", "frontend", "front end",
    "back end", "fullstack", "full-stack", "devops", "sre", "qa engineer", "tester",
    "mobile app", "flutter", "android", "ios", "web developer", "python", "java",
    "javascript", "typescript", "react", "angular", "vue", "node.js", "fastapi",
    "django", "flask", "spring boot", "docker", "kubernetes", "aws", "azure", "gcp",
    "postgresql", "mysql", "mongodb", "redis", "graphql", "rest api", "microservices",
    "git", "ci/cd", "linux", "c++", "c#", "golang", "php", "html5", "css", "wordpress",
    "công nghệ thông tin", "kỹ thuật phần mềm", "hệ thống thông tin",
]


def _normalize_pdf_bytes(raw_bytes: bytes) -> bytes:
    """Strips leading whitespace/BOM before `%PDF` header (common in TopCV exports)."""
    idx = raw_bytes.find(b"%PDF")
    if 0 < idx <= 1024:
        return raw_bytes[idx:]
    return raw_bytes


def _clean_extracted_text(text: str) -> str:
    """Normalizes Unicode NFC, strips icon Private Use Area glyphs, and cleans whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    # Remove FontAwesome / TopCV Private Use Area icons (U+E000..U+F8FF) and zero-width chars
    cleaned = re.sub(r"[\ue000-\uf8ff\u200b-\u200f\ufeff]", " ", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _reconstruct_layout_page(page_text: str) -> str:
    """
    Cleans pypdf layout-mode output and de-interleaves 2-column resumes (e.g. TopCV/Canva)
    when a consistent wide horizontal gap separates a left sidebar from a right main column.
    """
    if not page_text:
        return ""
    raw_lines = [
        unicodedata.normalize("NFC", re.sub(r"[\ue000-\uf8ff\u200b-\u200f\ufeff]", " ", ln)).rstrip()
        for ln in page_text.replace("\r\n", "\n").splitlines()
    ]
    non_empty = [ln for ln in raw_lines if ln.strip()]
    if not non_empty:
        return ""

    # Check if many lines have a wide internal whitespace gap (>= 6 spaces) suggesting 2 columns
    split_candidates: List[int] = []
    for ln in non_empty:
        # Find gap between left non-space text and right non-space text
        m = re.search(r"(\S)([ ]{6,})(\S)", ln)
        if m:
            gap_mid = m.start(2) + (len(m.group(2)) // 2)
            if 18 <= gap_mid <= 75:
                split_candidates.append(gap_mid)

    if len(split_candidates) >= max(5, int(len(non_empty) * 0.22)):
        # Median split column boundary
        split_candidates.sort()
        split_col = split_candidates[len(split_candidates) // 2]
        left_lines: List[str] = []
        right_lines: List[str] = []
        for ln in raw_lines:
            if not ln.strip():
                continue
            if len(ln) <= split_col:
                seg = re.sub(r"[ \t]{2,}", " ", ln.strip())
                if seg:
                    left_lines.append(seg)
            else:
                # Find nearest whitespace around split_col so we never cut a word in half
                cut = split_col
                if cut < len(ln) and ln[cut] != " ":
                    left_space = ln.rfind("  ", max(0, split_col - 14), min(len(ln), split_col + 14))
                    if left_space != -1:
                        cut = left_space
                    else:
                        sp = ln.rfind(" ", max(0, split_col - 10), min(len(ln), split_col + 10))
                        if sp != -1:
                            cut = sp
                l_part = re.sub(r"[ \t]{2,}", " ", ln[:cut].strip())
                r_part = re.sub(r"[ \t]{2,}", " ", ln[cut:].strip())
                if l_part:
                    left_lines.append(l_part)
                if r_part:
                    right_lines.append(r_part)
        combined = "\n".join(left_lines) + ("\n\n" + "\n".join(right_lines) if right_lines else "")
        return _clean_extracted_text(combined)

    return _clean_extracted_text("\n".join(raw_lines))


def _text_quality_score(text: str) -> float:
    """
    Scores extracted text cleanliness so broken glyph-spaced Vietnamese output
    (e.g. 'Đ ạ t Nguy ễ n V ă n') loses to clean layout extraction ('Đạt Nguyễn Văn').
    """
    if not text:
        return -1.0
    stripped = text.strip()
    n_chars = len(stripped)
    if n_chars == 0:
        return -1.0
    # Count sequences of 3+ single-character space-separated tokens (broken Vietnamese glyphs)
    broken_runs = len(re.findall(r"(?:^|\s)[A-Za-zÀ-ỹ](?:\s[A-Za-zÀ-ỹ]){2,}(?=\s|$)", stripped))
    words = [w for w in re.split(r"\s+", stripped) if w]
    single_char_ratio = sum(1 for w in words if len(w) == 1) / max(len(words), 1)
    # Prefer longer, clean text with low single-char fragmentation
    return float(n_chars) * (1.0 - min(0.75, single_char_ratio * 1.4)) - broken_runs * 35.0


def build_parse_diagnostics(text: str, backend_used: str = "unknown", file_ext: str = "") -> Dict[str, Any]:
    char_count = len((text or "").strip())
    if char_count < 30:
        status = "SCANNED_OR_EMPTY"
        warning = (
            "File trích xuất được dưới 30 ký tự (nghi PDF dạng ảnh/scan hoặc rỗng). "
            "Hãy dán/bổ sung văn bản thủ công trước khi chấm để AI đánh giá chính xác."
        )
    elif char_count < 120:
        status = "LOW_TEXT"
        warning = (
            f"File chỉ trích xuất được {char_count} ký tự (ít chữ, nghi bố cục ảnh/Canva). "
            "Nên kiểm tra lại nội dung hoặc bổ sung text thủ công."
        )
    else:
        status = "OK"
        warning = ""
    return {
        "char_count": char_count,
        "parse_status": status,
        "backend_used": backend_used,
        "file_ext": file_ext,
        "warning": warning,
    }


def detect_primary_domain(text: str, extracted_skills: Optional[List[str]] = None) -> str:
    """Detects candidate or JD domain dynamically: `Data / AI`, `Software / IT`, or `Non-IT / Khác`."""
    tl = (text or "").lower()
    skill_set = {s.lower() for s in (extracted_skills or [])}

    data_hits = sum(
        1
        for kw in _DATA_AI_KEYWORDS
        if re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", tl)
    )
    it_hits = sum(
        1
        for kw in _SOFTWARE_IT_KEYWORDS
        if re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", tl)
    ) + len(skill_set)

    if data_hits >= 2 and data_hits >= max(2, it_hits // 2):
        return "Data / AI"
    if it_hits >= 2 or data_hits >= 1:
        return "Software / IT"
    return "Non-IT / Khác"


class CVDoclingParser:
    """
    Parses PDF / DOCX / TXT CVs & JDs into structured fields with diagnostics,
    and creates a configurable bias-redacted text representation for CV_Screener agents.
    """

    def __init__(self) -> None:
        backends = []
        if DOCLING_AVAILABLE:
            backends.append("Docling")
        if PYMUPDF_AVAILABLE:
            backends.append("PyMuPDF")
        if PDFPLUMBER_AVAILABLE:
            backends.append("pdfplumber")
        if PYPDF_AVAILABLE:
            backends.append("pypdf-layout")
        if PYTHON_DOCX_AVAILABLE:
            backends.append("python-docx")
        else:
            backends.append("docx-xml")
        if PYTESSERACT_AVAILABLE:
            backends.append("pytesseract")
        self.engine_name = (
            "Docling DocumentConverter (IBM Docling)"
            if DOCLING_AVAILABLE
            else f"Multi-Tier Parser ({' + '.join(backends)})"
        )
        self._docling_converter = DocumentConverter() if DOCLING_AVAILABLE else None

    def _try_ocr_pdf(self, pdf_bytes: bytes) -> str:
        """Optional OCR fallback if pytesseract + PyMuPDF are installed on host."""
        if not PYTESSERACT_AVAILABLE:
            return ""
        try:
            if PYMUPDF_AVAILABLE:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                ocr_pages: List[str] = []
                for page in doc[:5]:
                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    try:
                        txt = pytesseract.image_to_string(img, lang="vie+eng")
                    except Exception:
                        txt = pytesseract.image_to_string(img)
                    if txt:
                        ocr_pages.append(txt)
                doc.close()
                return _clean_extracted_text("\n".join(ocr_pages))
        except Exception:
            return ""
        return ""

    def extract_text_from_pdf_with_diagnostics(
        self, pdf_source: Union[str, Path, bytes]
    ) -> Tuple[str, Dict[str, Any]]:
        """Multi-tier PDF extraction returning `(clean_text, parse_diagnostics)`."""
        raw_bytes: Optional[bytes] = None
        if isinstance(pdf_source, bytes):
            raw_bytes = _normalize_pdf_bytes(pdf_source)
        elif isinstance(pdf_source, (str, Path)) and Path(pdf_source).exists():
            raw_bytes = _normalize_pdf_bytes(Path(pdf_source).read_bytes())

        candidates: List[Tuple[str, str]] = []

        # Tier 1: Docling (when installed & file path provided)
        if DOCLING_AVAILABLE and self._docling_converter is not None and not isinstance(pdf_source, bytes):
            try:
                conv_res = self._docling_converter.convert(str(pdf_source))
                doc_txt = _clean_extracted_text(conv_res.document.export_to_markdown())
                if doc_txt:
                    candidates.append(("docling", doc_txt))
            except Exception:
                pass

        # Tier 2: PyMuPDF (fitz) — clean reading order for multi-column PDFs & Vietnamese
        if PYMUPDF_AVAILABLE and raw_bytes:
            try:
                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                pages = []
                for page in doc:
                    pages.append(page.get_text("text", sort=True) or "")
                doc.close()
                fitz_txt = _clean_extracted_text("\n".join(pages))
                if fitz_txt:
                    candidates.append(("pymupdf", fitz_txt))
            except Exception:
                pass

        # Tier 3: pdfplumber — layout-aware table/column extraction
        if PDFPLUMBER_AVAILABLE and raw_bytes:
            try:
                with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                    pages = [page.extract_text(layout=False) or "" for page in pdf.pages]
                plumb_txt = _clean_extracted_text("\n".join(pages))
                if plumb_txt:
                    candidates.append(("pdfplumber", plumb_txt))
            except Exception:
                pass

        # Tier 4: pypdf (try both layout-reconstructed and standard, pick higher quality)
        if PYPDF_AVAILABLE and raw_bytes:
            try:
                reader = PdfReader(io.BytesIO(raw_bytes))
                std_pages = [page.extract_text() or "" for page in reader.pages]
                std_txt = _clean_extracted_text("\n".join(std_pages))
                if std_txt:
                    candidates.append(("pypdf (standard)", std_txt))
                try:
                    lay_pages = [
                        _reconstruct_layout_page(page.extract_text(extraction_mode="layout") or "")
                        for page in reader.pages
                    ]
                    lay_txt = _clean_extracted_text("\n\n".join(p for p in lay_pages if p))
                    if lay_txt:
                        candidates.append(("pypdf (layout)", lay_txt))
                except Exception:
                    pass
            except Exception:
                pass

        best_backend = "none"
        best_text = ""
        if candidates:
            best_backend, best_text = max(candidates, key=lambda item: _text_quality_score(item[1]))

        # Tier 5: Optional pytesseract OCR fallback when scanned/empty (< 30 chars)
        if len(best_text.strip()) < 30 and raw_bytes:
            ocr_txt = self._try_ocr_pdf(raw_bytes)
            if len(ocr_txt.strip()) > len(best_text.strip()):
                best_backend = "pytesseract-ocr"
                best_text = ocr_txt

        # Last-resort plain read for non-PDF text masquerading as path
        if not best_text and isinstance(pdf_source, (str, Path)) and Path(pdf_source).exists() and not raw_bytes:
            best_text = _clean_extracted_text(Path(pdf_source).read_text(encoding="utf-8", errors="ignore"))
            best_backend = "plain-text"

        diag = build_parse_diagnostics(best_text, backend_used=best_backend, file_ext=".pdf")
        return best_text, diag

    def extract_text_from_pdf(self, pdf_source: Union[str, Path, bytes]) -> str:
        text, _ = self.extract_text_from_pdf_with_diagnostics(pdf_source)
        return text

    def extract_text_from_docx_with_diagnostics(
        self, docx_source: Union[str, Path, bytes]
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Extracts clean text from `.docx` files.
        Prefers `python-docx` when installed; otherwise falls back cleanly to stdlib
        `zipfile` + `xml.etree.ElementTree` reading `word/document.xml` (paragraphs + tables).
        """
        raw_bytes: Optional[bytes] = None
        if isinstance(docx_source, bytes):
            raw_bytes = docx_source
        elif isinstance(docx_source, (str, Path)) and Path(docx_source).exists():
            raw_bytes = Path(docx_source).read_bytes()

        if not raw_bytes:
            return "", build_parse_diagnostics("", backend_used="docx-empty", file_ext=".docx")

        # Tier 1: python-docx if installed
        if PYTHON_DOCX_AVAILABLE:
            try:
                doc = docx.Document(io.BytesIO(raw_bytes))
                parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
                for table in doc.tables:
                    for row in table.rows:
                        row_cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                        if row_cells:
                            parts.append(" | ".join(row_cells))
                txt = _clean_extracted_text("\n".join(parts))
                return txt, build_parse_diagnostics(txt, backend_used="python-docx", file_ext=".docx")
            except Exception:
                pass

        # Tier 2: Pure stdlib zipfile + xml.etree.ElementTree fallback
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_parts: List[str] = []
                # Include main document plus any headers/footers if present
                target_names = [
                    n
                    for n in zf.namelist()
                    if n == "word/document.xml"
                    or (n.startswith("word/header") and n.endswith(".xml"))
                    or (n.startswith("word/footer") and n.endswith(".xml"))
                ]
                # Ensure document.xml is processed first
                target_names.sort(key=lambda x: (0 if x == "word/document.xml" else 1, x))
                for xml_name in target_names:
                    try:
                        root = ET.fromstring(zf.read(xml_name))
                        for p_elem in root.iter():
                            if p_elem.tag.endswith("}p"):
                                runs = [
                                    t.text
                                    for t in p_elem.iter()
                                    if t.tag.endswith("}t") and t.text
                                ]
                                line = "".join(runs).strip()
                                if line:
                                    xml_parts.append(line)
                    except Exception:
                        continue
            txt = _clean_extracted_text("\n".join(xml_parts))
            return txt, build_parse_diagnostics(txt, backend_used="docx-xml (stdlib)", file_ext=".docx")
        except Exception as exc:
            err_diag = build_parse_diagnostics("", backend_used=f"docx-error: {exc}", file_ext=".docx")
            return "", err_diag

    def extract_text_from_docx(self, docx_source: Union[str, Path, bytes]) -> str:
        text, _ = self.extract_text_from_docx_with_diagnostics(docx_source)
        return text

    def extract_text_from_file(
        self, file_name: str, file_source: Union[str, Path, bytes]
    ) -> Tuple[str, Dict[str, Any]]:
        """Unified dispatcher for `.pdf`, `.docx`, and `.txt` returning `(text, parse_diagnostics)`."""
        ext = Path(file_name).suffix.lower()
        if ext == ".pdf":
            return self.extract_text_from_pdf_with_diagnostics(file_source)
        if ext == ".docx":
            return self.extract_text_from_docx_with_diagnostics(file_source)

        # Plain text fallback (.txt or other utf-8 text)
        if isinstance(file_source, bytes):
            raw = file_source.decode("utf-8", errors="ignore")
        elif isinstance(file_source, (str, Path)) and Path(file_source).exists():
            raw = Path(file_source).read_text(encoding="utf-8", errors="ignore")
        else:
            raw = str(file_source or "")
        cleaned = _clean_extracted_text(raw)
        return cleaned, build_parse_diagnostics(cleaned, backend_used="text-utf8", file_ext=ext or ".txt")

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
        redacted = re.sub(
            r"\b(Gender|Sex|Giới\s*tính)\s*[:\-]\s*(Male|Female|Other|Nam|Nữ)\b",
            "Gender: [REDACTED]",
            redacted,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(
            r"(?m)^\s*(Nam|Nữ|Male|Female)\s*$",
            "[GENDER_REDACTED]",
            redacted,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(
            r"\b(Age|Tuổi)\s*[:\-]\s*\d{1,2}\b",
            "Age: [REDACTED]",
            redacted,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(
            r"\b(?:DOB|Date of Birth|Ngày\s*sinh|Sinh\s*ngày)\s*[:\-]?\s*\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
            "DOB: [AGE_REDACTED]",
            redacted,
            flags=re.IGNORECASE,
        )
        redacted = re.sub(
            r"(?m)^\s*\d{1,2}/\d{1,2}/(?:19|20)\d{2}\s*$",
            "[AGE_REDACTED]",
            redacted,
        )
        return redacted

    @classmethod
    def redact_pii_with_stats(
        cls,
        raw_text: str,
        enabled: bool = True,
        redact_fields: Optional[List[str]] = None,
        candidate_name_hint: Optional[str] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Configurable PII redactor supporting selective redaction of:
        `Email`, `SĐT`, `Giới tính`, `Tuổi`, `Tên riêng`.
        Returns `(redacted_text, counts_dict)`.
        """
        counts: Dict[str, int] = {
            "Email": 0,
            "SĐT": 0,
            "Giới tính": 0,
            "Tuổi": 0,
            "Tên riêng": 0,
            "total": 0,
        }
        if not enabled or not raw_text:
            return raw_text or "", counts

        fields = set(redact_fields if redact_fields is not None else DEFAULT_PII_FIELDS)
        redacted = raw_text

        # Combined synthetic header: Full Name: ... | Gender: ... | Age: ...
        header_pat = re.compile(
            r"(Full Name:\s*)([^|\n]+)(\|\s*Gender:\s*)([^|\n]+)(\|\s*Age:\s*)(\d+)",
            flags=re.IGNORECASE,
        )

        def _replace_header(m: re.Match) -> str:
            p1, name_v, p2, gen_v, p3, age_v = m.groups()
            if "Tên riêng" in fields:
                name_v = "[REDACTED_BY_BIAS_FILTER] "
                counts["Tên riêng"] += 1
            if "Giới tính" in fields:
                gen_v = "[REDACTED] "
                counts["Giới tính"] += 1
            if "Tuổi" in fields:
                age_v = "[REDACTED]"
                counts["Tuổi"] += 1
            return f"{p1}{name_v}{p2}{gen_v}{p3}{age_v}"

        redacted = header_pat.sub(_replace_header, redacted)

        if "Email" in fields:
            redacted, n = re.subn(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL_REDACTED]", redacted)
            counts["Email"] += n

        if "SĐT" in fields:
            redacted, n = re.subn(
                r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}(?!\d)",
                lambda m: "[PHONE_REDACTED]" if sum(ch.isdigit() for ch in m.group(0)) >= 8 and not re.fullmatch(r"(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}", m.group(0).strip()) else m.group(0),
                redacted,
            )
            # Count actual replacements made
            counts["SĐT"] += redacted.count("[PHONE_REDACTED]")

        if "Giới tính" in fields:
            redacted, n1 = re.subn(
                r"\b(Gender|Sex|Giới\s*tính)\s*[:\-]\s*(Male|Female|Other|Nam|Nữ)\b",
                "Gender: [REDACTED]",
                redacted,
                flags=re.IGNORECASE,
            )
            redacted, n2 = re.subn(
                r"(?m)^\s*(Nam|Nữ|Male|Female)\s*$",
                "[GENDER_REDACTED]",
                redacted,
                flags=re.IGNORECASE,
            )
            counts["Giới tính"] += n1 + n2

        if "Tuổi" in fields:
            redacted, n1 = re.subn(
                r"\b(Age|Tuổi)\s*[:\-]\s*\d{1,2}\b",
                "Age: [REDACTED]",
                redacted,
                flags=re.IGNORECASE,
            )
            redacted, n2 = re.subn(
                r"\b(?:DOB|Date of Birth|Ngày\s*sinh|Sinh\s*ngày)\s*[:\-]?\s*\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
                "DOB: [AGE_REDACTED]",
                redacted,
                flags=re.IGNORECASE,
            )
            redacted, n3 = re.subn(
                r"(?m)^\s*\d{1,2}/\d{1,2}/(?:19|20)\d{2}\s*$",
                "[AGE_REDACTED]",
                redacted,
            )
            counts["Tuổi"] += n1 + n2 + n3

        if "Tên riêng" in fields:
            redacted, n1 = re.subn(
                r"(?im)^(Full\s*Name|Họ\s*và\s*tên|Họ\s*tên)\s*[:\-]\s*(?!\[(?:REDACTED|NAME_REDACTED))[^\n|]+",
                r"\1: [NAME_REDACTED]",
                redacted,
            )
            counts["Tên riêng"] += n1
            if candidate_name_hint:
                clean_hint = re.sub(r"[-_]+", " ", candidate_name_hint).strip()
                clean_hint = re.sub(r"(?i)\btopcv(\.vn)?\b.*$", "", clean_hint).strip()
                clean_hint = re.sub(r"\d{4,}.*$", "", clean_hint).strip()
                if len(clean_hint) >= 5 and len(clean_hint.split()) >= 2:
                    # Exact match first
                    redacted, n2 = re.subn(
                        re.escape(clean_hint),
                        "[NAME_REDACTED]",
                        redacted,
                        flags=re.IGNORECASE,
                    )
                    counts["Tên riêng"] += n2
                    # Accent-insensitive line match (e.g. "Dat Nguyen Van" -> "Đạt Nguyễn Văn")
                    def _fold(s: str) -> str:
                        s_norm = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
                        return "".join(ch for ch in s_norm if unicodedata.category(ch) != "Mn").lower().strip()

                    hint_fold = _fold(clean_hint)
                    if hint_fold and n2 == 0:
                        out_lines = []
                        for ln in redacted.splitlines():
                            if _fold(ln) == hint_fold:
                                out_lines.append("[NAME_REDACTED]")
                                counts["Tên riêng"] += 1
                            else:
                                out_lines.append(ln)
                        redacted = "\n".join(out_lines)

        counts["total"] = sum(v for k, v in counts.items() if k != "total")
        return redacted, counts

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

        skills_match = re.search(r"Technical Skills:\s*([^\n]+)", raw_text)
        if skills_match:
            skills: List[str] = [s.strip() for s in skills_match.group(1).split(",") if s.strip()]
        else:
            skills = []

        domain_match = re.search(r"Primary Domain:\s*([^\n]+)", raw_text)
        primary_domain = (
            domain_match.group(1).strip()
            if domain_match
            else detect_primary_domain(raw_text, skills)
        )

        exp_match = re.search(r"Years of Experience:\s*(\d+)", raw_text)
        experience_years = int(exp_match.group(1)) if exp_match else 2

        edu_match = re.search(r"Education:\s*([^\n]+)", raw_text)
        education = edu_match.group(1).strip() if edu_match else "Not specified"

        gpa_match = re.search(r"GPA:\s*([0-9.]+)", raw_text)
        gpa = float(gpa_match.group(1)) if gpa_match else 0.0

        impact_match = re.search(r"Key Projects & Impact\s*\((\w+)\s*Impact\):\s*([^\n]+)", raw_text)
        if impact_match:
            project_impact_tier = impact_match.group(1).strip()
            project_summary = impact_match.group(2).strip()
        else:
            project_impact_tier = "Medium"
            project_summary = ""

        depth_match = re.search(r"System Design Depth:\s*(\w+)", raw_text)
        system_design_depth = depth_match.group(1).strip() if depth_match else "Moderate"

        redacted_text, pii_stats = self.redact_pii_with_stats(raw_text, enabled=True)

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
            "pii_redaction_stats": pii_stats,
            "parse_diagnostics": build_parse_diagnostics(raw_text, backend_used=self.engine_name),
            "parser_engine": self.engine_name,
        }
