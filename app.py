"""
TalentFlow AI — Hierarchical Multi-Agent HR Automation Platform.
Streamlined enterprise Streamlit UI powered by Qwen2.5-72B + Local CPU Transfer Learning MiniLM:
- Non-blocking Background Execution + Live Mission Control (@st.fragment) with live per-candidate inspection & Stop confirmation
- Single-Shot Unified Auto-Interview (1 LLM call per candidate) + Parallel Workers (1..10) + Cached JD Analysis
- Persistent Default JD & CV Folders (`data/ui_preferences.json`), Multi-format parsing (.pdf/.docx/.txt/.zip)
- Clean 3-Page Enterprise Navigation & Fast Interactive AI Interview Room (Page 2)

Run:
    streamlit run app.py
"""

import base64
from datetime import datetime, timezone
import hashlib
import html as html_lib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.crew_pipeline import BackgroundPipelineJob, HierarchicalRecruitmentCrew
from src.config import get_settings, normalize_chat_completions_url, test_llm_connection
from src.database.mongo_state import SharedMongoState
from src.evaluation.evaluate_pipeline import load_verified_reports
from src.logger import get_logger, read_recent_logs
from src.models.transfer_matcher_inference import MiniLMTransferMatcher
from src.parsers.cv_docling_parser import (
    CVDoclingParser,
    DEFAULT_PII_FIELDS,
    build_parse_diagnostics,
    detect_primary_domain,
)
from src.rag.policy_rag import HRPolicyRAG

logger = get_logger("App")

UI_PREFS_PATH = PROJECT_ROOT / "data" / "ui_preferences.json"
SUPPORTED_DOC_EXTS = {".pdf", ".docx", ".txt"}

st.set_page_config(
    page_title="TalentFlow AI — Tuyển dụng Đa tác tử",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container { padding-top: 1.15rem; padding-bottom: 2rem; max-width: 1250px; }
        .hero-box {
            background: linear-gradient(135deg, #1e293b 0%, #312e81 60%, #4338ca 100%);
            color: #fff; padding: 1.15rem 1.55rem; border-radius: 12px; margin-bottom: 1rem;
        }
        .hero-box h2 { margin: 0; color: #fff; font-size: 1.48rem; }
        .hero-box p { margin: 0.35rem 0 0 0; color: #e0e7ff; font-size: 0.91rem; }
        .pill-ok {
            display: inline-block; background: #eef2ff; color: #3730a3;
            font-size: 0.78rem; padding: 0.16rem 0.5rem; border-radius: 6px; margin: 0.12rem 0.2rem 0.12rem 0;
        }
        .pill-gap {
            display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
            font-size: 0.78rem; padding: 0.16rem 0.5rem; border-radius: 6px; margin: 0.12rem 0.2rem 0.12rem 0;
        }
        .live-banner {
            background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px;
            padding: 0.85rem 1.1rem; margin-bottom: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

SKILL_BANK = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "PHP", "Ruby", "Swift", "Kotlin", "Dart",
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Oracle", "Redis", "NoSQL", "SQL Server",
    "React", "React Native", "Angular", "Vue", "Next.js", "Node.js", "Flutter", "HTML", "HTML5", "CSS", "TailwindCSS", "WordPress",
    "Django", "Flask", "FastAPI", "Spring Boot", "REST API", "GraphQL", "Microservices",
    "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Terraform", "CI/CD", "Jenkins", "Git", "Linux",
    "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "NLP", "LLM", "RAG", "LangChain",
    "Pandas", "NumPy", "Spark", "Hadoop", "Kafka", "Tableau", "Power BI",
    "Networking", "Security", "Agile", "Scrum", "Testing", "Selenium", "Pytest", "JIRA",
]


def load_ui_prefs() -> Dict[str, Any]:
    defaults = {
        "default_jd_folder": "data/jds",
        "default_cv_folder": "data/sample_pdfs",
    }
    if UI_PREFS_PATH.exists():
        try:
            loaded = json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                defaults.update(loaded)
        except Exception:
            pass
    # Auto-fallback if a saved path belongs to another OS (e.g., Linux path opened on Windows)
    if not resolve_local_dir(defaults.get("default_jd_folder", "")).exists():
        defaults["default_jd_folder"] = "data/jds"
    if not resolve_local_dir(defaults.get("default_cv_folder", "")).exists():
        defaults["default_cv_folder"] = "data/sample_pdfs"
    return defaults


def save_ui_prefs(prefs: Dict[str, Any]) -> None:
    try:
        UI_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_PREFS_PATH.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed saving UI preferences: %s", exc)


def resolve_local_dir(folder_str: str) -> Path:
    p = Path((folder_str or "").strip())
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _format_picked_dir(raw_path: str) -> str:
    """Shortens paths inside PROJECT_ROOT to clean cross-platform relative paths."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return ""
    try:
        p = Path(cleaned).resolve()
        rel = p.relative_to(PROJECT_ROOT.resolve())
        return rel.as_posix()
    except Exception:
        return cleaned


def open_folder_picker_dialog(title: str = "Chọn thư mục", initial_dir: Optional[Path] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Opens a native OS folder picker popup (Windows 11 Explorer / macOS / Linux)
    in an isolated subprocess so Tkinter always runs on its own main thread
    without conflicting with Streamlit's worker threads.
    Returns (selected_folder_str_or_None, error_message_or_None).
    """
    start_dir = str(initial_dir) if (initial_dir and initial_dir.exists() and initial_dir.is_dir()) else str(PROJECT_ROOT)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    # 1) Primary: Native Tkinter Folder Dialog (built into Python on Windows/macOS/Linux)
    tk_script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); "
        "r.attributes('-topmost', True); "
        "r.update_idletasks(); "
        "p = filedialog.askdirectory(title=sys.argv[1], initialdir=sys.argv[2], parent=r); "
        "r.destroy(); "
        "print(p or '', end='')"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", tk_script, title, start_dir],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        if res.returncode == 0:
            picked = (res.stdout or "").strip()
            return (_format_picked_dir(picked) if picked else None), None
    except subprocess.TimeoutExpired:
        return None, "Hộp thoại chọn thư mục đã hết thời gian chờ."
    except Exception as exc:
        logger.warning("Tkinter folder picker failed, trying OS fallback: %s", exc)

    # 2) Windows Fallback: PowerShell WinForms FolderBrowserDialog
    if sys.platform.startswith("win"):
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$f.Description = '{title.replace(chr(39), '')}'; "
            f"$f.SelectedPath = '{start_dir.replace(chr(39), '')}'; "
            "$f.ShowNewFolderButton = $false; "
            "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($f.SelectedPath) }"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            if res.returncode == 0:
                picked = (res.stdout or "").strip()
                return (_format_picked_dir(picked) if picked else None), None
        except Exception as exc:
            logger.warning("PowerShell folder picker failed: %s", exc)

    # 3) Linux Fallback: zenity
    elif sys.platform.startswith("linux"):
        try:
            res = subprocess.run(
                ["zenity", "--file-selection", "--directory", f"--title={title}", f"--filename={start_dir}/"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            if res.returncode == 0:
                picked = (res.stdout or "").strip()
                return (_format_picked_dir(picked) if picked else None), None
            if res.returncode == 1:
                return None, None
        except Exception as exc:
            logger.warning("Zenity folder picker failed: %s", exc)

    return None, "Không mở được hộp thoại chọn thư mục trên môi trường hiện tại (bạn vẫn có thể dán đường dẫn trực tiếp)."


def scan_doc_files_in_dir(folder_str: str) -> Tuple[Path, List[Path]]:
    target = resolve_local_dir(folder_str)
    if not target.exists() or not target.is_dir():
        return target, []
    files = sorted(
        [p for p in target.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_EXTS]
    )
    return target, files


def extract_skills(text: str) -> List[str]:
    tl = (text or "").lower()
    return [
        sk
        for sk in SKILL_BANK
        if re.search(r"(?<![a-z0-9])" + re.escape(sk.lower()) + r"(?![a-z0-9])", tl)
    ]


def extract_years(text: str) -> int:
    m = re.findall(r"\b([1-9]|1[0-5])\+?\s*(?:years?|yrs?|năm)\b", (text or "").lower())
    return min(15, max(int(x) for x in m)) if m else 0


def clean_display_name(file_name: str) -> str:
    stem = Path(file_name).stem
    stem = re.sub(r"(?i)[-_\s]*topcv(\.vn)?.*$", "", stem)
    stem = re.sub(r"[-_]+", " ", stem).strip()
    return stem.title() if stem else Path(file_name).stem


def get_interview_status_info(iv_doc: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    """Returns `(source_tag, short_table_label, badge_label)` safely for old and new runs."""
    if not iv_doc:
        return "unanswered", "Chưa PV", "⏳ Chưa PV"
    if iv_doc.get("interactive_completed"):
        return "live_human", "PV thật", "✅ Đã PV trực tiếp"
    if iv_doc.get("auto_interview_completed") or iv_doc.get("interview_mode_label") == "Tự động AI (Auto-Simulated)":
        return "auto_ai", "Tự động AI", "🤖 Đã PV tự động"
    return "unanswered", "Chưa PV", "⏳ Chưa PV"


def parse_cv_file(
    file_name: str,
    raw_bytes: bytes,
    parser: CVDoclingParser,
    idx: int,
    enable_pii: bool = True,
    pii_fields: Optional[List[str]] = None,
    source_path: Optional[str] = None,
    manual_override_text: Optional[str] = None,
) -> Dict[str, Any]:
    raw_txt, diag = parser.extract_text_from_file(file_name, raw_bytes)
    if manual_override_text and manual_override_text.strip():
        raw_txt = (raw_txt + "\n\n" + manual_override_text.strip()).strip() if raw_txt else manual_override_text.strip()
        diag = build_parse_diagnostics(
            raw_txt,
            backend_used=f"{diag.get('backend_used', '')} + manual",
            file_ext=Path(file_name).suffix.lower(),
        )

    skills = extract_skills(raw_txt)
    exp_years = extract_years(raw_txt)
    primary_domain = detect_primary_domain(raw_txt, skills)
    display_name = clean_display_name(file_name)
    redacted, pii_stats = parser.redact_pii_with_stats(
        raw_txt,
        enabled=enable_pii,
        redact_fields=pii_fields,
        candidate_name_hint=display_name,
    )
    logger.info(
        "[Parser] Parsed `%s` -> %d chars (%s), domain=%s, %d skills, ~%d yrs exp",
        file_name,
        len(raw_txt),
        diag.get("parse_status"),
        primary_domain,
        len(skills),
        exp_years,
    )

    return {
        "cv_id": f"CV-{idx:03d}",
        "full_name": display_name,
        "pdf_filename": file_name,
        "source_path": source_path or "",
        "gender": "Redacted",
        "age": 0,
        "age_group": "unknown",
        "primary_domain": primary_domain,
        "experience_years": exp_years,
        "skills": skills,
        "project_impact_tier": "High" if len(raw_txt) > 2200 else ("Medium" if len(raw_txt) > 900 else "Basic"),
        "communication_clarity": 0.80,
        "system_design_depth": "Strong" if exp_years >= 4 else "Moderate",
        "raw_text": raw_txt[:18000],
        "bias_redacted_text": redacted[:18000],
        "pii_redaction_stats": pii_stats,
        "parse_diagnostics": diag,
    }


def build_jd_from_text(title: str, raw_text: str, jd_id: Optional[str] = None) -> Dict[str, Any]:
    skills = extract_skills(f"{title}\n{raw_text}")
    domain = detect_primary_domain(f"{title}\n{raw_text}", skills)
    extracted_yrs = extract_years(raw_text)
    min_exp = min(10, max(0, extracted_yrs)) if extracted_yrs > 0 else 2
    focus_primary = ", ".join(skills[:2]) if skills else (title.strip() or "nghiệp vụ chuyên môn")
    stable_id = jd_id or f"JD-{hashlib.md5((title + raw_text[:200]).encode('utf-8')).hexdigest()[:6].upper()}"
    return {
        "jd_id": stable_id,
        "title": title.strip() or "Job Position",
        "domain": domain,
        "level": "Senior" if min_exp >= 5 else ("Mid-Level" if min_exp >= 3 else "Junior"),
        "min_experience_years": min_exp,
        "must_have_skills": skills[:6],
        "nice_to_have_skills": skills[6:10] if len(skills) > 6 else [],
        "interview_focus_topics": [
            f"Kinh nghiệm thực chiến với {focus_primary}",
            "Quy trình xử lý vấn đề, tối ưu hiệu năng và chất lượng công việc",
            "Phân tích đánh đổi giải pháp và phối hợp đội nhóm",
        ],
        "raw_text": raw_text,
    }


def extract_files_from_zip(zip_bytes: bytes) -> List[Tuple[str, bytes]]:
    extracted: List[Tuple[str, bytes]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name
                if not fname or fname.startswith(".") or "__MACOSX" in info.filename:
                    continue
                if Path(fname).suffix.lower() in SUPPORTED_DOC_EXTS:
                    extracted.append((fname, zf.read(info.filename)))
    except Exception as exc:
        logger.warning("ZIP extraction error: %s", exc)
    return extracted


def cache_pdf_bytes(file_name: str, raw_bytes: bytes) -> None:
    if not file_name.lower().endswith(".pdf") or not raw_bytes:
        return
    cache: Dict[str, bytes] = st.session_state.setdefault("pdf_bytes_cache", {})
    if len(cache) >= 60 and file_name not in cache:
        first_key = next(iter(cache))
        cache.pop(first_key, None)
    cache[file_name] = raw_bytes


def get_pdf_bytes_for_cv(cv_dict: Dict[str, Any]) -> Optional[bytes]:
    fname = cv_dict.get("pdf_filename", "")
    cache: Dict[str, bytes] = st.session_state.get("pdf_bytes_cache", {})
    if fname and fname in cache:
        return cache[fname]
    src_path = cv_dict.get("source_path")
    if src_path:
        p = Path(src_path)
        if p.exists() and p.suffix.lower() == ".pdf":
            return p.read_bytes()
    if fname and fname.lower().endswith(".pdf"):
        for candidate_dir in [
            PROJECT_ROOT / "data" / "sample_pdfs",
            PROJECT_ROOT / "data" / "cvs_500",
        ]:
            p = candidate_dir / fname
            if p.exists():
                return p.read_bytes()
    return None


def export_markdown_report(jd: Dict[str, Any], rank_out: Dict[str, Any], hr_overrides: Optional[Dict[str, Any]] = None) -> str:
    cv_pct = int(round(float(rank_out.get("cv_weight", 0.55)) * 100))
    iv_pct = int(round(float(rank_out.get("interview_weight", 0.45)) * 100))
    hr_map = hr_overrides or {}
    lines = [
        f"# BÁO CÁO TUYỂN DỤNG TỰ ĐỘNG — {jd.get('title', 'Job Position')}",
        f"- **Tổng CV:** {rank_out.get('total_candidates', 0)} | **Đạt vòng CV:** {rank_out.get('shortlisted_count', 0)} | **Trọng số Tổng:** CV `{cv_pct}%` / PV `{iv_pct}%`",
        f"- **Tổng hợp Ranker:** {rank_out.get('executive_summary_vi', '')}",
        "",
        "| Hạng | Ứng viên | Transfer ML | Qwen LLM | Điểm CV | Điểm PV (Nguồn) | Điểm Tổng | Kết quả AI | Quyết định HR | Ghi chú HR |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rank_out.get("ranked_candidates", []):
        tm = f"{r['transfer_ml_score']}" if r.get("transfer_ml_score") is not None else "—"
        llm = f"{r['llm_score']}" if r.get("llm_score") is not None else "—"
        st_vn = "ĐẠT" if r.get("passed_screening") else "TRƯỢT"
        if r.get("is_domain_mismatch"):
            st_vn += " (Lệch ngành)"
        iv_tag = r.get("interview_source_tag")
        if iv_tag == "live_human" or r.get("interactive_interview_done"):
            iv_src = "PV thật"
        elif iv_tag == "auto_ai" or r.get("auto_interview_done"):
            iv_src = "Tự động AI"
        else:
            iv_src = "Chưa PV"
        hr_ov = hr_map.get(r["cv_id"], {})
        hr_dec = hr_ov.get("decision", r.get("hr_decision", "Theo AI"))
        hr_note = str(hr_ov.get("note", r.get("hr_note", ""))).replace("\n", " ")
        lines.append(
            f"| #{r['ai_rank']} | {r['full_name']} ({r['cv_id']}) | {tm} | {llm} | "
            f"{r['screening_score']} | {r['interview_score']} ({iv_src}) | **{r['final_composite_score']}** | "
            f"{st_vn} | {hr_dec} | {hr_note} |"
        )
    return "\n".join(lines)


def export_research_and_db_files(
    verified_reports: Dict[str, Any],
    mongo_state: SharedMongoState,
) -> Tuple[Path, Path]:
    """Exports standalone `docs/Bao_Cao_Thuc_Nghiem_Va_DB.html` & `.md` for offline defense review."""
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    html_path = docs_dir / "Bao_Cao_Thuc_Nghiem_Va_DB.html"
    md_path = docs_dir / "Bao_Cao_Thuc_Nghiem_Va_DB.md"

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ce = verified_reports.get("colab_cross_encoder") or {}
    qj = verified_reports.get("qwen_crewai_vs_gemini_judge") or {}
    db_stats = mongo_state.get_summary_stats()
    col_counts = db_stats.get("collection_counts", {})
    recent_runs = mongo_state.list_pipeline_runs(limit=25)

    chart_path = PROJECT_ROOT / "data" / "results" / "colab_cross_encoder_benchmark.png"
    chart_b64 = ""
    if chart_path.exists():
        try:
            chart_b64 = base64.b64encode(chart_path.read_bytes()).decode("utf-8")
        except Exception:
            chart_b64 = ""

    md_lines: List[str] = [
        "# BÁO CÁO THỰC NGHIỆM KHOA HỌC & CƠ SỞ DỮ LIỆU — TALENTFLOW AI",
        f"- **Cập nhật lúc:** `{now_str}`",
        f"- **Chế độ lưu trữ:** `{db_stats.get('backend_mode', 'JSON Local Store')}`",
        f"- **Thống kê Collection:** `{json.dumps(col_counts, ensure_ascii=False)}`",
        "",
    ]
    if ce:
        b1 = ce["baselines"]["tfidf_cosine"]
        b2 = ce["baselines"]["tfidf_logreg"]
        m = ce["cross_encoder_finetuned"]["test_metrics"]
        ba = ce["counterfactual_bias_audit_2x2"]
        md_lines.extend(
            [
                "## 1. Transfer Learning Cross-Encoder (500 PDFs × 50 JDs, Colab T4)",
                "| Mô hình | Accuracy | F1 | AUC | Spearman ρ |",
                "| :--- | :---: | :---: | :---: | :---: |",
                f"| TF-IDF Cosine | {b1['acc']:.4f} | {b1['f1']:.4f} | {b1['auc']:.4f} | {b1['spearman']:.4f} |",
                f"| TF-IDF + LogReg | {b2['acc']:.4f} | {b2['f1']:.4f} | {b2['auc']:.4f} | {b2['spearman']:.4f} |",
                f"| **Fine-Tuned Cross-Encoder (MiniLM)** | **{m['acc']:.4f}** | **{m['f1']:.4f}** | **{m['auc']:.4f}** | **{m['spearman']:.4f}** |",
                "",
                "### Kiểm định 2×2 Counterfactual Bias Audit (Trước & Sau Ẩn danh PII)",
                f"- Trước ẩn danh — Lệch Giới tính: `{ba['with_demographics_gender_max_abs_diff']:.4f}` (p=`{ba['with_demographics_gender_ttest_pvalue']:.4f}`)",
                f"- Trước ẩn danh — Lệch Tuổi tác: `{ba['with_demographics_age_max_abs_diff']:.4f}` (p=`{ba['with_demographics_age_ttest_pvalue']:.4f}`)",
                f"- **Sau ẩn danh PII:** `{ba['after_pii_redaction_gender_max_abs_diff']:.6f}` (**Exact Parity**)",
                "",
            ]
        )
    if qj:
        par = qj["parallel_execution_benchmark"]
        scr = qj["cv_screening_vs_gemini_judge_60_pairs"]
        rk = qj["ranking_correlation_6_jds_x_8_cvs"]
        iv = qj["interview_question_quality_15_candidates"]
        md_lines.extend(
            [
                "## 2. Official CrewAI vs Independent Gemma2-9B Judge",
                f"- Tăng tốc song song (3 Workers vs 1): **{par['measured_speedup_factor']}×** (`{par['sequential_1_worker_seconds']}s → {par['parallel_3_workers_seconds']}s`)",
                f"- CV Screening vs Judge (60 cặp): **{scr['accuracy']*100:.2f}% Acc**, Global Spearman `{scr['global_spearman_rho']}`",
                f"- Tương quan Xếp hạng (6 JD × 8 CV): **{rk['mean_per_jd_spearman_rho']:.4f}** (Max `{max(rk['per_jd_spearman_rhos']):.4f}`)",
                f"- Chất lượng câu hỏi PV: **{iv['mean_overall_score_5']}/5.0** (Fairness `{iv['dimension_averages']['fairness_bias_free']}/5.0`)",
                "",
            ]
        )
    md_lines.extend(
        [
            "## 3. Lịch sử Phiên Tuyển dụng (`pipeline_runs`)",
            "| Mã phiên | Vị trí (JD) | Tổng CV | Đạt CV | Mô hình LLM | Cập nhật |",
            "| :--- | :--- | :---: | :---: | :--- | :--- |",
        ]
    )
    for r in recent_runs:
        n_c = r.get("ranking_output", {}).get("total_candidates", len(r.get("candidate_pool", [])))
        n_p = r.get("ranking_output", {}).get("shortlisted_count", 0)
        ts = str(r.get("updated_at") or r.get("created_at") or "")[:19].replace("T", " ")
        md_lines.append(f"| `{r.get('run_id', '')}` | {r.get('jd_title', 'JD')} | {n_c} | {n_p} | {r.get('llm_model', '')} | {ts} |")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    def _esc(val: Any) -> str:
        return html_lib.escape(str(val if val is not None else ""))

    ce_html = ""
    if ce:
        b1, b2, m = ce["baselines"]["tfidf_cosine"], ce["baselines"]["tfidf_logreg"], ce["cross_encoder_finetuned"]["test_metrics"]
        ba = ce["counterfactual_bias_audit_2x2"]
        chart_img = f'<div class="chart-wrap"><img src="data:image/png;base64,{chart_b64}" alt="Benchmark Chart"/></div>' if chart_b64 else ""
        ce_html = f"""
        <section class="card">
          <h2>1. Transfer Learning Cross-Encoder &amp; 2×2 Counterfactual Bias Audit</h2>
          <table>
            <thead><tr><th>Mô hình</th><th>Accuracy</th><th>F1</th><th>AUC</th><th>Spearman ρ</th></tr></thead>
            <tbody>
              <tr><td>TF-IDF Cosine</td><td>{b1['acc']:.4f}</td><td>{b1['f1']:.4f}</td><td>{b1['auc']:.4f}</td><td>{b1['spearman']:.4f}</td></tr>
              <tr><td>TF-IDF + Logistic Regression</td><td>{b2['acc']:.4f}</td><td>{b2['f1']:.4f}</td><td>{b2['auc']:.4f}</td><td>{b2['spearman']:.4f}</td></tr>
              <tr class="hi"><td>Fine-Tuned Cross-Encoder (MiniLM)</td><td>{m['acc']:.4f}</td><td>{m['f1']:.4f}</td><td>{m['auc']:.4f}</td><td>{m['spearman']:.4f}</td></tr>
            </tbody>
          </table>
          {chart_img}
          <h3>Kiểm định 2×2 Bias Audit (Trước &amp; Sau Ẩn danh PII)</h3>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-lbl">Trước ẩn danh — Giới tính</div><div class="kpi-val">{ba['with_demographics_gender_max_abs_diff']:.4f}</div><div class="kpi-sub">p={ba['with_demographics_gender_ttest_pvalue']:.4f}</div></div>
            <div class="kpi"><div class="kpi-lbl">Trước ẩn danh — Tuổi tác</div><div class="kpi-val">{ba['with_demographics_age_max_abs_diff']:.4f}</div><div class="kpi-sub">p={ba['with_demographics_age_ttest_pvalue']:.4f}</div></div>
            <div class="kpi ok"><div class="kpi-lbl">Sau ẩn danh PII</div><div class="kpi-val">{ba['after_pii_redaction_gender_max_abs_diff']:.6f}</div><div class="kpi-sub">Exact Parity</div></div>
          </div>
        </section>
        """
    qj_html = ""
    if qj:
        par, scr, rk, iv = qj["parallel_execution_benchmark"], qj["cv_screening_vs_gemini_judge_60_pairs"], qj["ranking_correlation_6_jds_x_8_cvs"], qj["interview_question_quality_15_candidates"]
        qj_html = f"""
        <section class="card">
          <h2>2. Official CrewAI vs Independent Gemma2-9B Judge</h2>
          <div class="kpi-grid four">
            <div class="kpi"><div class="kpi-lbl">Tăng tốc 3 Workers</div><div class="kpi-val">{par['measured_speedup_factor']}×</div><div class="kpi-sub">{par['sequential_1_worker_seconds']}s → {par['parallel_3_workers_seconds']}s</div></div>
            <div class="kpi"><div class="kpi-lbl">Screening Acc (60 cặp)</div><div class="kpi-val">{scr['accuracy']*100:.2f}%</div><div class="kpi-sub">Global Spearman: {scr['global_spearman_rho']}</div></div>
            <div class="kpi"><div class="kpi-lbl">Per-JD Spearman (6 JD)</div><div class="kpi-val">{rk['mean_per_jd_spearman_rho']:.4f}</div><div class="kpi-sub">Max: {max(rk['per_jd_spearman_rhos']):.4f}</div></div>
            <div class="kpi ok"><div class="kpi-lbl">Fairness Câu hỏi PV</div><div class="kpi-val">{iv['dimension_averages']['fairness_bias_free']}/5.0</div><div class="kpi-sub">Overall: {iv['mean_overall_score_5']}/5.0</div></div>
          </div>
        </section>
        """
    col_badges = "".join(f'<span class="badge">{_esc(k)}: <b>{_esc(v)}</b></span>' for k, v in col_counts.items())
    run_rows_html = "".join(
        f"<tr><td><code>{_esc(r.get('run_id'))}</code></td><td>{_esc(r.get('jd_title', 'JD'))}</td>"
        f"<td>{r.get('ranking_output', {}).get('total_candidates', len(r.get('candidate_pool', [])))}</td>"
        f"<td>{r.get('ranking_output', {}).get('shortlisted_count', 0)}</td>"
        f"<td>{_esc(r.get('llm_model', ''))}</td>"
        f"<td>{_esc(str(r.get('updated_at') or r.get('created_at') or '')[:19].replace('T', ' '))}</td></tr>"
        for r in recent_runs
    ) or '<tr><td colspan="6" style="text-align:center;color:#64748b;">Chưa có phiên nào.</td></tr>'

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo cáo Thực nghiệm &amp; Cơ sở Dữ liệu — TalentFlow AI</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.55; }}
    .container {{ max-width: 1120px; margin: 24px auto; padding: 0 20px 48px; }}
    .hero {{ background: linear-gradient(135deg, #1e293b 0%, #312e81 60%, #4338ca 100%); color: #fff; padding: 26px 30px; border-radius: 14px; margin-bottom: 22px; }}
    .hero h1 {{ margin: 0 0 6px 0; font-size: 1.65rem; }}
    .hero p {{ margin: 0; color: #e0e7ff; font-size: 0.95rem; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 22px 24px; margin-bottom: 20px; }}
    h2 {{ margin: 0 0 12px 0; font-size: 1.25rem; color: #1e293b; }}
    h3 {{ margin: 18px 0 10px 0; font-size: 1.02rem; color: #334155; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 0.92rem; }}
    th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
    tr.hi td {{ background: #eef2ff; font-weight: 600; color: #312e81; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 10px; }}
    .kpi-grid.four {{ grid-template-columns: repeat(4, 1fr); }}
    .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
    .kpi.ok {{ background: #ecfdf5; border-color: #a7f3d0; }}
    .kpi-lbl {{ font-size: 0.82rem; color: #475569; }}
    .kpi-val {{ font-size: 1.45rem; font-weight: 700; color: #0f172a; margin: 4px 0; }}
    .kpi.ok .kpi-val {{ color: #065f46; }}
    .kpi-sub {{ font-size: 0.8rem; color: #64748b; }}
    .chart-wrap {{ text-align: center; margin: 14px 0; }}
    .chart-wrap img {{ max-width: 100%; border-radius: 10px; border: 1px solid #e2e8f0; }}
    .badge {{ display: inline-block; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 999px; padding: 4px 11px; margin: 4px 6px 4px 0; font-size: 0.84rem; }}
    code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.86rem; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="hero">
      <h1>📊 Báo cáo Thực nghiệm Khoa học &amp; Cơ sở Dữ liệu — TalentFlow AI</h1>
      <p>Hệ thống Tự động hóa Tuyển dụng Đa tác tử (Qwen2.5-72B + Transfer Learning MiniLM CPU) • Xuất lúc {_esc(now_str)}</p>
    </div>
    {ce_html}
    {qj_html}
    <section class="card">
      <h2>3. Cơ sở Dữ liệu Shared State &amp; Lịch sử Phiên Tuyển dụng</h2>
      <p>Chế độ lưu trữ: <b>{_esc(db_stats.get('backend_mode', 'JSON Local Store'))}</b></p>
      <div style="margin-bottom: 12px;">{col_badges}</div>
      <table>
        <thead><tr><th>Mã phiên</th><th>Vị trí (JD)</th><th>Tổng CV</th><th>Đạt CV</th><th>Mô hình LLM</th><th>Cập nhật</th></tr></thead>
        <tbody>{run_rows_html}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, md_path


@st.cache_data
def load_verified_bundle():
    return load_verified_reports()


@st.cache_resource(show_spinner="Đang nạp Transfer Learning MiniLM-L6-v2 lên CPU...")
def load_transfer_matcher() -> MiniLMTransferMatcher:
    return MiniLMTransferMatcher()


@st.cache_resource
def load_mongo_state(mongo_uri: str) -> SharedMongoState:
    return SharedMongoState(mongo_uri=mongo_uri)


def _fmt(val: Optional[float]) -> str:
    return f"{val:.1f}" if val is not None else "—"


def render_offline_warning(use_live_llm: bool, api_key: str, last_err: Optional[str] = None) -> None:
    if not use_live_llm or not api_key.strip():
        st.warning(
            "⚠️ **Đang chạy chế độ OFFLINE / FALLBACK** (chưa bật hoặc thiếu `QWEN_API_KEY`). "
            "Mở **⚙️ Cài đặt & Quản trị** ở thanh bên trái để cấu hình API.",
            icon="⚠️",
        )
    elif last_err:
        st.warning(
            f"⚠️ **Lời gọi API gần nhất gặp lỗi và đã chuyển sang Fallback:** `{last_err}`.",
            icon="⚠️",
        )


def _sync_num_q_from_sidebar() -> None:
    st.session_state["cfg_num_questions"] = st.session_state["sb_num_questions"]
    st.session_state["p1_num_questions"] = st.session_state["sb_num_questions"]


def _sync_num_q_from_page1() -> None:
    st.session_state["cfg_num_questions"] = st.session_state["p1_num_questions"]
    st.session_state["sb_num_questions"] = st.session_state["p1_num_questions"]


def build_chat_messages_from_iv_doc(
    cand_name: str,
    analyzed_jd: Dict[str, Any],
    scr_res: Dict[str, Any],
    iv_doc: Dict[str, Any],
    cv_w: float,
    iv_w: float,
) -> Tuple[List[Dict[str, str]], List[str], List[Dict[str, Any]], int]:
    qs = iv_doc.get("qa_transcript", [])
    total_q = len(qs)
    iv_tag, _, iv_badge = get_interview_status_info(iv_doc)

    if iv_tag in ("live_human", "auto_ai") and total_q > 0:
        msgs: List[Dict[str, str]] = [
            {
                "role": "assistant",
                "content": (
                    f"Xin chào **{cand_name}**! Đây là lịch sử buổi phỏng vấn cho vị trí **{analyzed_jd.get('title', '')}** "
                    f"(gồm **{total_q} câu hỏi kỹ thuật** • Trạng thái: `{iv_badge}`)."
                ),
            }
        ]
        answers: List[str] = []
        evals: List[Dict[str, Any]] = []
        for idx, q in enumerate(qs):
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"**Câu {idx + 1}/{total_q} ({q.get('category', '')} — `{q.get('target_competency', '')}`):**\n{q.get('question', '')}",
                }
            )
            ans = q.get("candidate_answer", "")
            answers.append(ans)
            msgs.append({"role": "user", "content": ans})

            rb = q.get("answer_rubric") or {}
            rb_line = (
                f"- Chính xác `{rb.get('technical_accuracy_40', '-')}/40` • "
                f"Chiều sâu `{rb.get('depth_and_metrics_30', '-')}/30` • "
                f"Kiến trúc `{rb.get('architecture_clarity_30', '-')}/30`\n"
                if rb
                else ""
            )
            evals.append(
                {
                    "score_0_100": q.get("answer_score_100", 0),
                    "rubric": rb,
                    "strengths_vi": q.get("strengths_vi", ""),
                    "improvements_vi": q.get("improvements_vi", ""),
                    "feedback_vi": q.get("feedback_vi", ""),
                    "evaluation_source": q.get("evaluation_source", ""),
                }
            )
            msgs.append(
                {
                    "role": "assistant",
                    "content": (
                        f"📝 **Chấm câu {idx + 1}/{total_q} (`{q.get('evaluation_source', '')}`):** **{q.get('answer_score_100', 0)}/100**\n"
                        f"{rb_line}"
                        + (f"- **Điểm tốt:** {q.get('strengths_vi', '')}\n" if q.get("strengths_vi") else "")
                        + (f"- **Cần bổ sung:** {q.get('improvements_vi', '')}\n" if q.get("improvements_vi") else "")
                        + f"- **Nhận xét:** {q.get('feedback_vi', '')}"
                    ),
                }
            )
        avg_sc = iv_doc.get("interview_score", 0)
        comp = round(cv_w * scr_res.get("screening_score", 0) + iv_w * avg_sc, 2)
        msgs.append(
            {
                "role": "assistant",
                "content": (
                    f"📊 **TỔNG KẾT PHỎNG VẤN ({iv_badge}):**\n"
                    f"- **Điểm CV:** `{scr_res.get('screening_score', 0)}/100` | "
                    f"**Điểm PV ({total_q} câu):** `{avg_sc}/100` | "
                    f"**Điểm Tổng (`{int(round(cv_w*100))}/{int(round(iv_w*100))}`):** **`{comp}/100`**\n"
                    f"- Bấm **🔄 Phỏng vấn lại từ đầu** ở trên để thực hiện lại buổi phỏng vấn mới."
                ),
            }
        )
        return msgs, answers, evals, total_q

    first_q = qs[0] if qs else {"category": "Technical", "target_competency": "Core", "question": "Hãy giới thiệu kinh nghiệm kỹ thuật chính của bạn."}
    init_msgs = [
        {
            "role": "assistant",
            "content": (
                f"Xin chào **{cand_name}**! Tôi là **Technical Interviewer Agent** cho vị trí **{analyzed_jd.get('title', '')}**.\n\n"
                f"Buổi phỏng vấn gồm **{total_q} câu hỏi kỹ thuật** cá nhân hóa theo CV của bạn. Bắt đầu nhé!\n\n"
                f"**Câu 1/{total_q} ({first_q.get('category', '')} — `{first_q.get('target_competency', '')}`):**\n{first_q.get('question', '')}"
            ),
        }
    ]
    return init_msgs, [], [], 0


# =============================================================================
# LIVE NON-BLOCKING MISSION CONTROL FRAGMENT (INSPECT FINISHED CVS + CANCEL)
# =============================================================================
@st.fragment(run_every=1.2)
def render_live_mission_control(
    verified_reports: Dict[str, Any],
    mongo_state: SharedMongoState,
) -> None:
    job: Optional[BackgroundPipelineJob] = st.session_state.get("active_job")
    if job is None:
        return

    snap = job.get_snapshot()
    status = snap["status"]

    # Auto-finalize cleanly when background thread finishes or stops with partial results
    if status in ("completed", "stopped_partial"):
        final_res = snap.get("final_result")
        if final_res:
            st.session_state["wf_out"] = final_res
            st.session_state["wf_jd"] = final_res.get("jd_analysis", {})
            st.session_state["wf_pool"] = final_res.get("candidate_pool", [])
            # Reset chat cache for updated run
            rid = final_res.get("run_id", "")
            for k in [k for k in st.session_state.keys() if k.startswith(f"chat_{rid}_")]:
                st.session_state.pop(k, None)
            try:
                export_research_and_db_files(verified_reports, mongo_state)
            except Exception:
                pass
        st.session_state["last_job_notice"] = (
            f"⏹️ Đã dừng theo yêu cầu & lưu **{len(snap['screenings'])}** ứng viên đã xử lý xong ({snap['elapsed_sec']}s)."
            if status == "stopped_partial"
            else f"✅ Hoàn tất `{snap['title']}` trong **{snap['elapsed_sec']}s**!"
        )
        st.session_state.pop("active_job", None)
        st.session_state.pop("confirm_stop_job", None)
        st.rerun(scope="app")
        return

    if status == "error":
        st.error(f"❌ Lỗi khi chạy tác vụ nền: `{snap.get('error')}`")
        if st.button("Đóng thông báo lỗi", key="dismiss_job_err"):
            st.session_state.pop("active_job", None)
            st.session_state.pop("confirm_stop_job", None)
            st.rerun(scope="app")
        return

    # Live Control Header + Small Stop Button with Confirmation
    with st.container(border=True):
        hc1, hc2 = st.columns([4.4, 1.0])
        hc1.markdown(
            f"### ⚡ Đang xử lý trực tiếp — {snap['title']}\n"
            f"⏱️ **Đã chạy:** `{snap['elapsed_sec']}s` &nbsp;|&nbsp; **{snap['stage_message']}**"
        )
        if status == "running":
            if hc2.button("⏹️ Dừng", key="btn_req_stop_job", use_container_width=True, help="Dừng xử lý và lưu kết quả phần đã xong"):
                st.session_state["confirm_stop_job"] = True
        else:
            hc2.button("⏳ Đang dừng...", disabled=True, use_container_width=True, key="btn_stopping_disabled")

        if st.session_state.get("confirm_stop_job") and status == "running":
            st.warning(
                f"⚠️ **Xác nhận dừng xử lý?** Đã hoàn tất sàng lọc **{len(snap['screenings'])}/{snap['total_cvs']}** CV "
                f"và **{len(snap['interviews'])}** phỏng vấn. Nếu dừng ngay, toàn bộ ứng viên đã xong vẫn sẽ được giữ lại và lưu thành phiên hợp lệ."
            )
            cf1, cf2, _ = st.columns([1.8, 1.2, 2.0])
            if cf1.button("✅ Xác nhận dừng & lưu phần đã xong", type="primary", key="btn_confirm_stop_yes", use_container_width=True):
                job.request_cancel()
                st.session_state["confirm_stop_job"] = False
            if cf2.button("↩️ Tiếp tục chạy", key="btn_confirm_stop_no", use_container_width=True):
                st.session_state["confirm_stop_job"] = False

        st.progress(min(0.99, max(0.02, float(snap["progress"]))))

        scr_map = snap["screenings"]
        iv_map = snap["interviews"]
        pool_map = snap["pool_map"]
        passed_now = sum(1 for r in scr_map.values() if r.get("passed_screening"))

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.metric("Đã chấm CV", f"{len(scr_map)} / {snap['total_cvs']}")
        mk2.metric("Đạt vòng CV", f"{passed_now}")
        mk3.metric("Đã xong PV / Câu hỏi", f"{len(iv_map)}" + (f" / {snap['iv_total']}" if snap["iv_total"] else ""))
        mk4.metric("Thời gian chạy", f"{snap['elapsed_sec']}s")

        # 3 Rich Interactive Live Tabs WHILE LOADING
        lt1, lt2, lt3 = st.tabs(
            [
                "📊 Bảng tiến độ & Xếp hạng tạm",
                f"🔍 Xem chi tiết Ứng viên đã xong ({len(scr_map)} CV • {len(iv_map)} PV)",
                f"🛰️ Chi tiết xử lý từng bước ({len(snap['live_logs'])} sự kiện)",
            ]
        )

        with lt1:
            if scr_map:
                items = sorted(
                    scr_map.values(),
                    key=lambda x: (bool(x.get("passed_screening")), float(x.get("screening_score", 0.0))),
                    reverse=True,
                )
                live_rows = []
                for idx_l, r in enumerate(items, start=1):
                    cid = r["cv_id"]
                    iv_d = iv_map.get(cid)
                    if iv_d:
                        iv_tag, iv_short, _ = get_interview_status_info(iv_d)
                        iv_txt = f"{iv_d['interview_score']} ({iv_short} • {iv_d.get('num_questions', len(iv_d.get('qa_transcript', [])))} câu)"
                    else:
                        iv_txt = "⏳ Đang chờ"
                    nm = f"⚠️ {r['full_name']} [Lệch ngành]" if r.get("is_domain_mismatch") else r["full_name"]
                    live_rows.append(
                        {
                            "Hạng (tạm)": f"#{idx_l}",
                            "Ứng viên": f"{nm} ({cid})",
                            "MiniLM": _fmt(r.get("transfer_ml_score")),
                            "Qwen 72B": _fmt(r.get("llm_score")),
                            "Điểm CV": r["screening_score"],
                            "Trạng thái CV": "✅ ĐẠT" if r["passed_screening"] else "❌ TRƯỢT",
                            "Phỏng vấn (Live)": iv_txt,
                        }
                    )
                st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
            else:
                st.info("⏳ Đang phân tích JD và chấm những hồ sơ CV đầu tiên...")

        with lt2:
            if scr_map:
                done_ids = sorted(
                    scr_map.keys(),
                    key=lambda cid: (cid in iv_map, scr_map[cid].get("screening_score", 0)),
                    reverse=True,
                )
                live_pick_map = {}
                for cid in done_ids:
                    r = scr_map[cid]
                    iv_d = iv_map.get(cid)
                    iv_badge = f" • 💬 Xong PV ({iv_d['interview_score']}đ)" if iv_d else " • ⏳ Đang chờ PV"
                    live_pick_map[f"{cid} — {r['full_name']} | CV: {r['screening_score']}/100 ({'ĐẠT' if r['passed_screening'] else 'TRƯỢT'}){iv_badge}"] = cid

                sel_live_cid = live_pick_map[
                    st.selectbox(
                        "Chọn ứng viên đã xử lý xong để xem ngay (không cần đợi cả đợt chạy xong):",
                        list(live_pick_map.keys()),
                        key=f"live_insp_{snap['job_id']}",
                    )
                ]
                r_sel = scr_map[sel_live_cid]
                iv_sel = iv_map.get(sel_live_cid)
                rb = r_sel.get("rubric_breakdown", {})

                lc1, lc2, lc3, lc4 = st.columns(4)
                lc1.metric("Điểm CV", f"{r_sel['screening_score']}/100", "✅ ĐẠT" if r_sel["passed_screening"] else "❌ TRƯỢT")
                lc2.metric("Qwen2.5-72B", f"{_fmt(r_sel.get('llm_score'))}/100")
                lc3.metric("MiniLM CPU", f"{_fmt(r_sel.get('transfer_ml_score'))}/100")
                lc4.metric("Điểm PV", f"{iv_sel['interview_score']}/100" if iv_sel else "Đang tạo...", f"{len(iv_sel.get('qa_transcript', []))} câu" if iv_sel else "")

                st.markdown(
                    f"**Rubric 100đ:** Hard Skills `{rb.get('hard_skills_40', 0)}/40` • "
                    f"Experience `{rb.get('experience_30', 0)}/30` • "
                    f"Projects `{rb.get('projects_20', 0)}/20` • Policy `{rb.get('policy_culture_fit_10', 0)}/10`"
                )
                st.info(f"**Nhận xét AI:** {r_sel.get('rationale', '')}")
                st.caption(
                    f"**Khớp:** {', '.join(r_sel.get('matched_must_have', [])) or '—'} &nbsp;|&nbsp; "
                    f"**Thiếu:** {', '.join(r_sel.get('missing_must_have', [])) or 'Đầy đủ'}"
                )

                if iv_sel:
                    iv_tag, iv_short, iv_badge_s = get_interview_status_info(iv_sel)
                    qs_live = iv_sel.get("qa_transcript", [])
                    st.markdown(f"#### 💬 Kết quả Phỏng vấn đã tạo xong ({len(qs_live)} câu • `{iv_badge_s}`)")
                    for q in qs_live:
                        with st.container(border=True):
                            st.markdown(f"**{q['q_id']} — {q.get('category', '')}** (`{q.get('target_competency', '')}`)")
                            st.write(q.get("question", ""))
                            if iv_tag in ("live_human", "auto_ai"):
                                st.markdown(f"> **Trả lời:** {q.get('candidate_answer', '')}")
                                rb_q = q.get("answer_rubric") or {}
                                st.success(
                                    f"**Điểm: {q.get('answer_score_100', 0)}/100** "
                                    f"(Chính xác `{rb_q.get('technical_accuracy_40', '-')}/40` • "
                                    f"Chiều sâu `{rb_q.get('depth_and_metrics_30', '-')}/30` • "
                                    f"Kiến trúc `{rb_q.get('architecture_clarity_30', '-')}/30`) — {q.get('feedback_vi', '')}"
                                )
                            else:
                                st.caption(f"🎯 Tín hiệu kỳ vọng: {q.get('expected_good_signals', '')}")
                else:
                    st.info("⏳ Bộ câu hỏi & phỏng vấn cho ứng viên này đang trong hàng đợi xử lý...")
            else:
                st.info("⏳ Chưa có ứng viên nào hoàn tất sàng lọc — kết quả đầu tiên sẽ xuất hiện sau vài giây.")

        with lt3:
            jd_a = snap.get("jd_analysis")
            if jd_a:
                st.success(
                    f"✅ **JD_Analyzer hoàn tất ({jd_a.get('elapsed_sec', 0)}s):** `{jd_a.get('title', '')}` "
                    f"(`{jd_a.get('level', '')}` • Kỹ năng cốt lõi: {', '.join(jd_a.get('must_have_skills', [])) or '—'}) — "
                    f"{jd_a.get('llm_analysis_note', '')}"
                )
            logs = snap.get("live_logs", [])
            if logs:
                st.markdown("**Hoạt động chi tiết mới nhất của các Agent (mới nhất ở trên):**")
                log_lines = [
                    f"- `{l['time']}` **[{l['stage']} | {l['agent']}]** {l['message']}"
                    for l in reversed(logs[-30:])
                ]
                st.markdown("\n".join(log_lines))
            if snap.get("trace_steps"):
                st.markdown("**Các chặng đã hoàn tất:**")
                st.dataframe(pd.DataFrame(snap["trace_steps"]), use_container_width=True, hide_index=True)


def main() -> None:
    settings = get_settings()
    verified_reports = load_verified_bundle()
    transfer_matcher = load_transfer_matcher()
    policy_rag = HRPolicyRAG()
    pdf_parser = CVDoclingParser()
    ui_prefs = load_ui_prefs()

    st.session_state.setdefault("cfg_num_questions", 4)
    st.session_state.setdefault("sb_num_questions", st.session_state["cfg_num_questions"])
    st.session_state.setdefault("p1_num_questions", st.session_state["cfg_num_questions"])
    st.session_state.setdefault("active_jd_folder", ui_prefs.get("default_jd_folder", "data/jds"))
    st.session_state.setdefault("active_cv_folder", ui_prefs.get("default_cv_folder", "data/sample_pdfs"))

    # =========================================================================
    # SIDEBAR: ULTRA-CLEAN 3-PAGE ENTERPRISE MENU + HIDDEN ADMIN/LOGS/REPORTS
    # =========================================================================
    with st.sidebar:
        st.markdown("## 💼 TalentFlow AI")
        st.caption("Tuyển dụng Đa tác tử • Qwen2.5-72B + MiniLM")
        page = st.radio(
            "Trang:",
            [
                "🏠 Tuyển dụng Tự động",
                "💬 Phòng Phỏng vấn AI",
                "🛡️ Chính sách HR & Ẩn danh",
            ],
            label_visibility="collapsed",
        )
        st.divider()

        with st.expander("⚙️ Cài đặt & Quản trị", expanded=False):
            st.markdown("**🔌 Kết nối Mô hình & CSDL**")
            use_live_llm = st.toggle("Bật Live LLM API", value=settings.has_live_llm_config)
            api_base = st.text_input("API Base URL:", value=settings.qwen_api_base)
            model_name = st.text_input("Model:", value=settings.qwen_model)
            api_key = st.text_input("API Key:", value=settings.qwen_api_key, type="password")

            sort_labels = {
                "Độ trễ thấp — Latency (Khuyên dùng)": "latency",
                "Thông lượng cao — Throughput": "throughput",
                "Mặc định OpenRouter": "default",
            }
            sort_keys = list(sort_labels.keys())
            def_sort_idx = next(
                (i for i, k in enumerate(sort_keys) if sort_labels[k] == settings.openrouter_provider_sort),
                0,
            )
            provider_sort = sort_labels[st.selectbox("Tối ưu tốc độ OpenRouter:", sort_keys, index=def_sort_idx)]

            mongo_uri = st.text_input("MONGODB_URI (trống = JSON local):", value=settings.mongodb_uri, type="password")
            pass_threshold = st.slider("Ngưỡng điểm Đạt vòng CV:", min_value=50, max_value=80, value=65, step=1)

            st.divider()
            st.markdown("**⚖️ Trọng số Chấm điểm**")
            llm_pct = st.slider("Trọng số LLM sàng lọc CV (%):", min_value=0, max_value=100, value=70, step=5)
            tm_pct = 100 - llm_pct
            st.caption(f"→ Transfer MiniLM CPU: **{tm_pct}%**")

            cv_pct = st.slider("Trọng số Điểm CV trong Điểm Tổng (%):", min_value=20, max_value=80, value=55, step=5)
            iv_pct = 100 - cv_pct
            st.caption(f"→ Điểm Phỏng vấn: **{iv_pct}%**")

            st.divider()
            st.markdown("**⚡ Tốc độ, Số câu hỏi & Phong cách AI**")
            st.slider(
                "Số lượng câu hỏi phỏng vấn:",
                min_value=1,
                max_value=10,
                key="sb_num_questions",
                on_change=_sync_num_q_from_sidebar,
            )
            num_workers = st.slider("Số luồng xử lý song song (Workers):", min_value=1, max_value=10, value=6, step=1)
            use_llm_quality_judge = st.toggle(
                "Dùng LLM kiểm định chất lượng câu hỏi",
                value=False,
                help="Tắt (mặc định) dùng Rule-Based Judge 0.00s để chạy nhanh tối đa.",
            )
            strict_label = st.selectbox(
                "Mức độ khắt khe AI:",
                ["Cân bằng (Mặc định)", "Khắt khe (Senior/Lead)", "Cởi mở (Intern/Fresher)"],
            )
            strictness_mode = {
                "Cân bằng (Mặc định)": "balanced",
                "Khắt khe (Senior/Lead)": "strict",
                "Cởi mở (Intern/Fresher)": "lenient",
            }[strict_label]

            lang_label = st.selectbox(
                "Ngôn ngữ đầu ra của AI:",
                ["Tiếng Việt (Mặc định)", "English", "Song ngữ (Việt - Anh)"],
            )
            output_language = {
                "Tiếng Việt (Mặc định)": "vi",
                "English": "en",
                "Song ngữ (Việt - Anh)": "bilingual",
            }[lang_label]

            st.divider()
            st.markdown("**🛡️ Sàng lọc Ẩn danh PII**")
            enable_pii_redaction = st.toggle("Bật ẩn danh PII trước khi AI chấm", value=True)
            pii_redact_fields = st.multiselect(
                "Các trường cần ẩn:",
                options=DEFAULT_PII_FIELDS,
                default=DEFAULT_PII_FIELDS,
                disabled=not enable_pii_redaction,
            )

            st.divider()
            st.markdown("**🛠️ Công cụ quản trị & Tài liệu kỹ thuật**")
            enable_qa_quick_fill = st.toggle(
                "Bật gợi ý kiểm thử câu trả lời (Trang 2)",
                value=False,
                help="Mặc định tắt để Phòng Phỏng vấn AI gọn gàng như ứng dụng thực tế.",
            )

            mongo_state = load_mongo_state(mongo_uri)
            db_stats = mongo_state.get_summary_stats()
            llm_active = bool(use_live_llm and api_key.strip())

            report_html_path = PROJECT_ROOT / "docs" / "Bao_Cao_Thuc_Nghiem_Va_DB.html"
            if not st.session_state.get("_research_report_exported") or not report_html_path.exists():
                try:
                    export_research_and_db_files(verified_reports, mongo_state)
                    st.session_state["_research_report_exported"] = True
                except Exception as exc:
                    logger.warning("Failed auto-exporting research report: %s", exc)

            if st.button("🔌 Kiểm tra kết nối API & DB", use_container_width=True):
                if llm_active:
                    with st.spinner("Đang ping LLM API..."):
                        ok_l, msg_l = test_llm_connection(api_base, api_key, model_name)
                    (st.success if ok_l else st.error)(f"LLM: {msg_l}")
                else:
                    st.warning("LLM đang ở chế độ Offline.")
                ok_d, msg_d = mongo_state.test_connection()
                (st.success if ok_d else st.warning)(f"DB: {msg_d}")

            if report_html_path.exists():
                st.download_button(
                    "📥 Tải Báo cáo Thực nghiệm & DB (.html)",
                    data=report_html_path.read_bytes(),
                    file_name="Bao_Cao_Thuc_Nghiem_Va_DB.html",
                    mime="text/html",
                    use_container_width=True,
                )
                st.caption("📄 `docs/Bao_Cao_Thuc_Nghiem_Va_DB.html`")

            show_sys_logs = st.checkbox("Xem 50 dòng nhật ký hệ thống", value=False)
            if show_sys_logs:
                if st.button("🔄 Tải lại log", use_container_width=True):
                    st.rerun()
                st.code(read_recent_logs(50), language="log")

        # Clean, minimal status summary on main sidebar
        num_questions = int(st.session_state["cfg_num_questions"])
        llm_weight = round(llm_pct / 100.0, 4)
        transfer_weight = round(tm_pct / 100.0, 4)
        cv_weight = round(cv_pct / 100.0, 4)
        interview_weight = round(iv_pct / 100.0, 4)
        n_saved = db_stats["collection_counts"].get("pipeline_runs", 0)

        st.markdown(f"{'🟢' if llm_active else '🟡'} **AI Engine:** `{model_name if llm_active else 'Offline Fallback'}`")
        st.markdown(f"{'🟢' if db_stats['using_live_mongo'] else '🔵'} **Lưu trữ:** `{db_stats['backend_mode']}` ({n_saved} phiên)")
        st.caption(f"⚡ `{num_workers}` luồng song song • `{num_questions}` câu PV • CV/PV `{cv_pct}/{iv_pct}`")

    hr_custom_criteria_val = st.session_state.get("hr_custom_criteria_input", "")
    crew = HierarchicalRecruitmentCrew(
        mongo_state=mongo_state,
        policy_rag=policy_rag,
        cv_parser=pdf_parser,
        transfer_matcher=transfer_matcher,
        use_live_llm=use_live_llm,
        api_key=api_key,
        api_base=normalize_chat_completions_url(api_base),
        model_name=model_name,
        provider_sort=provider_sort,
        llm_weight=llm_weight,
        transfer_weight=transfer_weight,
        cv_weight=cv_weight,
        interview_weight=interview_weight,
        pass_threshold=float(pass_threshold),
        num_questions=num_questions,
        num_workers=num_workers,
        strictness_mode=strictness_mode,
        output_language=output_language,
        enable_pii_redaction=enable_pii_redaction,
        pii_redact_fields=pii_redact_fields,
        use_llm_quality_judge=use_llm_quality_judge,
        hr_custom_criteria=hr_custom_criteria_val,
    )

    # =========================================================================
    # PAGE 1: AUTOMATED RECRUITMENT PIPELINE
    # =========================================================================
    if page == "🏠 Tuyển dụng Tự động":
        st.markdown(
            f"""
            <div class="hero-box">
                <h2>💼 TalentFlow AI — Tự động hóa Tuyển dụng Đa tác tử</h2>
                <p>Luồng 5 Agent phân cấp tốc độ cao: <b>JD_Analyzer (RAG + Cache)</b> → <b>Parser & Ẩn danh PII</b> → <b>{num_workers}× CV_Screener ({llm_pct}% Qwen2.5-72B + {tm_pct}% MiniLM)</b> → <b>Interviewer 1-Shot ({num_questions} câu)</b> → <b>Ranker ({cv_pct}/{iv_pct}) & EEOC Audit</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("last_job_notice"):
            st.success(st.session_state.pop("last_job_notice"))

        active_out = st.session_state.get("wf_out")
        last_err = active_out.get("execution_metrics", {}).get("last_llm_error") if active_out else None
        render_offline_warning(use_live_llm, api_key, last_err)

        # LIVE MISSION CONTROL PANEL (NON-BLOCKING WHEN BACKGROUND JOB IS ACTIVE)
        if st.session_state.get("active_job") is not None:
            render_live_mission_control(verified_reports, mongo_state)

        # ---------------------------------------------------------------------
        # KHU VỰC 1: CHỌN/TẢI JD & CV THEO THƯ MỤC MẶC ĐỊNH HOẶC TẢI LÊN
        # ---------------------------------------------------------------------
        st.markdown("### 1️⃣ Chọn JD & Hồ sơ CV (Hoặc mở nhanh phiên đã lưu)")

        saved_runs = mongo_state.list_pipeline_runs(limit=50)
        if saved_runs:
            run_map = {}
            for r in saved_runs:
                n_c = r.get("ranking_output", {}).get("total_candidates", len(r.get("candidate_pool", [])))
                n_p = r.get("ranking_output", {}).get("shortlisted_count", 0)
                ts = str(r.get("updated_at") or r.get("created_at") or "")[:16].replace("T", " ")
                st_tag = " [Dừng sớm]" if r.get("run_status") == "stopped_partial" else ""
                run_map[f"📂 {r['run_id']} | {r.get('jd_title', 'JD')} | {n_c} CV ({n_p} Đạt){st_tag} | {ts}"] = r["run_id"]
            c_sel, c_load, c_del = st.columns([3.8, 1.0, 0.7])
            picked_run = c_sel.selectbox("Phiên đã lưu:", list(run_map.keys()), label_visibility="collapsed")
            if c_load.button("📥 Mở phiên", use_container_width=True):
                doc = mongo_state.get_pipeline_run(run_map[picked_run])
                if doc:
                    st.session_state["wf_out"] = doc
                    st.session_state["wf_jd"] = doc.get("jd_analysis", {})
                    st.session_state["wf_pool"] = doc.get("candidate_pool", [])
                    st.rerun()
            if c_del.button("🗑️ Xóa", use_container_width=True):
                rid = run_map[picked_run]
                mongo_state.delete_pipeline_run(rid)
                if st.session_state.get("wf_out", {}).get("run_id") == rid:
                    st.session_state.pop("wf_out", None)
                st.rerun()

        job_running = st.session_state.get("active_job") is not None
        with st.expander(
            "📝 Khởi tạo đợt tuyển dụng mới (Chọn thư mục / tải JD & CV)",
            expanded=(active_out is None and not job_running),
        ):
            col_jd, col_cv = st.columns(2, gap="large")

            # ---------------- LEFT COLUMN: JD SOURCE (DEFAULT FOLDER / UPLOAD / PASTE) ----------------
            with col_jd:
                jd_mode = st.radio(
                    "Nguồn JD:",
                    [
                        "📂 Chọn từ thư mục JD",
                        "📄 Tải file (.pdf/.docx/.txt)",
                        "✍️ Dán nội dung JD",
                    ],
                    horizontal=True,
                )
                active_jd = build_jd_from_text("Software Engineer", "Python, SQL, REST API, Docker, Git.")

                if jd_mode.startswith("📂"):
                    pending_jd = st.session_state.pop("_pending_jd_folder", None)
                    if pending_jd:
                        st.session_state["active_jd_folder"] = pending_jd
                        st.session_state["jd_folder_path_box"] = pending_jd

                    jf1, jf2, jf3 = st.columns([2.35, 1.0, 1.05], vertical_alignment="bottom")
                    jd_folder_in = jf1.text_input(
                        "Thư mục chứa file JD:",
                        value=st.session_state["active_jd_folder"],
                        key="jd_folder_path_box",
                    )
                    st.session_state["active_jd_folder"] = jd_folder_in.strip()
                    if jf2.button("📂 Chọn...", key="btn_browse_jd_dir", use_container_width=True, help="Mở hộp thoại chọn thư mục JD trên máy"):
                        picked_dir, pick_err = open_folder_picker_dialog(
                            title="Chọn thư mục chứa file JD",
                            initial_dir=resolve_local_dir(st.session_state["active_jd_folder"]),
                        )
                        if picked_dir:
                            st.session_state["_pending_jd_folder"] = picked_dir
                            st.rerun()
                        elif pick_err:
                            st.warning(pick_err)
                    if jf3.button("📌 Mặc định", key="btn_save_def_jd_dir", use_container_width=True, help="Lưu thư mục này làm mặc định cho lần mở sau"):
                        ui_prefs["default_jd_folder"] = st.session_state["active_jd_folder"]
                        save_ui_prefs(ui_prefs)
                        st.success("Đã lưu thư mục JD mặc định!")

                    jd_dir_resolved, jd_files = scan_doc_files_in_dir(st.session_state["active_jd_folder"])
                    if jd_files:
                        jd_file_map = {f.name: f for f in jd_files}
                        picked_jd_fn = st.selectbox(
                            f"Chọn file JD trong `{jd_dir_resolved.name}/` ({len(jd_files)} file):",
                            list(jd_file_map.keys()),
                            key="picked_jd_from_dir",
                        )
                        sel_jd_path = jd_file_map[picked_jd_fn]
                        jd_cache: Dict[str, Dict[str, Any]] = st.session_state.setdefault("jd_file_parse_cache", {})
                        j_ckey = f"{sel_jd_path}::{sel_jd_path.stat().st_mtime_ns}"
                        if j_ckey not in jd_cache:
                            j_txt, j_diag = pdf_parser.extract_text_from_file(sel_jd_path.name, sel_jd_path)
                            j_obj = build_jd_from_text(clean_display_name(sel_jd_path.name), j_txt)
                            j_obj["source_filename"] = sel_jd_path.name
                            j_obj["parse_diagnostics"] = j_diag
                            jd_cache[j_ckey] = j_obj
                        active_jd = dict(jd_cache[j_ckey])
                        st.caption(
                            f"KN >= {active_jd.get('min_experience_years', 2)} năm • Lĩnh vực: `{active_jd.get('domain', '')}` • "
                            f"Kỹ năng: {', '.join(active_jd.get('must_have_skills', [])) or '(Đọc trực tiếp từ toàn văn JD)'}"
                        )
                    else:
                        st.warning(f"Không tìm thấy file `.txt`/`.pdf`/`.docx` nào trong `{jd_dir_resolved}`.")

                elif jd_mode.startswith("📄"):
                    up_jd = st.file_uploader("Chọn file JD (.pdf/.docx/.txt):", type=["pdf", "docx", "txt"], key="up_jd")
                    if up_jd:
                        j_bytes = up_jd.getvalue()
                        jtxt, jdiag = pdf_parser.extract_text_from_file(up_jd.name, j_bytes)
                        active_jd = build_jd_from_text(clean_display_name(up_jd.name), jtxt)
                        if jdiag["parse_status"] != "OK":
                            st.warning(f"⚠️ `{up_jd.name}`: {jdiag['warning']}")
                        else:
                            st.success(f"Đã đọc `{up_jd.name}` ({jdiag['char_count']:,} ký tự • `{active_jd['domain']}`).")
                else:
                    j_title = st.text_input("Tên vị trí:", value="Senior Backend Engineer (Python / FastAPI)")
                    j_body = st.text_area(
                        "Mô tả công việc:",
                        value="Seeking a Backend Engineer with 3+ years in Python, FastAPI, PostgreSQL, Docker, AWS, REST APIs. Redis/Kubernetes is a plus.",
                        height=110,
                    )
                    active_jd = build_jd_from_text(j_title, j_body)

                # Optional HR custom screening priority note
                st.text_input(
                    "🎯 Tiêu chí ưu tiên thêm của HR (Tùy chọn):",
                    placeholder="VD: Ưu tiên ứng viên từng làm hệ thống tải cao, Fintech, hoặc giao tiếp tiếng Anh tốt...",
                    key="hr_custom_criteria_input",
                )

                # Quick JD viewer & editor
                jd_edit_key = f"jd_edit_{active_jd.get('jd_id', 'cur')}"
                with st.expander("👁️ Xem & chỉnh sửa nhanh nội dung JD", expanded=False):
                    ed_title = st.text_input("Tiêu đề JD:", value=active_jd.get("title", ""), key=f"{jd_edit_key}_title")
                    ed_exp = st.number_input(
                        "Số năm KN tối thiểu:",
                        min_value=0,
                        max_value=20,
                        value=int(active_jd.get("min_experience_years", 2)),
                        key=f"{jd_edit_key}_exp",
                    )
                    ed_must = st.text_input(
                        "Kỹ năng bắt buộc (cách nhau dấu phẩy):",
                        value=", ".join(active_jd.get("must_have_skills", [])),
                        key=f"{jd_edit_key}_must",
                    )
                    ed_nice = st.text_input(
                        "Kỹ năng ưu tiên (cách nhau dấu phẩy):",
                        value=", ".join(active_jd.get("nice_to_have_skills", [])),
                        key=f"{jd_edit_key}_nice",
                    )
                    ed_raw = st.text_area(
                        "Toàn văn mô tả công việc (raw_text):",
                        value=active_jd.get("raw_text", ""),
                        height=150,
                        key=f"{jd_edit_key}_raw",
                    )
                    active_jd = {
                        **active_jd,
                        "title": ed_title.strip() or active_jd.get("title", ""),
                        "min_experience_years": int(ed_exp),
                        "must_have_skills": [s.strip() for s in ed_must.split(",") if s.strip()],
                        "nice_to_have_skills": [s.strip() for s in ed_nice.split(",") if s.strip()],
                        "raw_text": ed_raw,
                    }

            # ---------------- RIGHT COLUMN: CV SOURCE (DEFAULT FOLDER / UPLOAD+ZIP) ----------------
            with col_cv:
                cv_mode = st.radio(
                    "Nguồn CV:",
                    [
                        "📂 Chọn từ thư mục CV",
                        "📄 Tải file / Thư mục / .ZIP từ máy",
                    ],
                    horizontal=True,
                )

                staged_entries: List[Dict[str, Any]] = []

                if cv_mode.startswith("📂"):
                    pending_cv = st.session_state.pop("_pending_cv_folder", None)
                    if pending_cv:
                        st.session_state["active_cv_folder"] = pending_cv
                        st.session_state["cv_folder_path_box"] = pending_cv

                    cf1, cf2, cf3 = st.columns([2.35, 1.0, 1.05], vertical_alignment="bottom")
                    cv_folder_in = cf1.text_input(
                        "Thư mục chứa hồ sơ CV:",
                        value=st.session_state["active_cv_folder"],
                        key="cv_folder_path_box",
                    )
                    st.session_state["active_cv_folder"] = cv_folder_in.strip()
                    if cf2.button("📂 Chọn...", key="btn_browse_cv_dir", use_container_width=True, help="Mở hộp thoại chọn thư mục CV trên máy"):
                        picked_dir, pick_err = open_folder_picker_dialog(
                            title="Chọn thư mục chứa hồ sơ CV",
                            initial_dir=resolve_local_dir(st.session_state["active_cv_folder"]),
                        )
                        if picked_dir:
                            st.session_state["_pending_cv_folder"] = picked_dir
                            st.rerun()
                        elif pick_err:
                            st.warning(pick_err)
                    if cf3.button("📌 Mặc định", key="btn_save_def_cv_dir", use_container_width=True, help="Lưu thư mục này làm mặc định cho lần mở sau"):
                        ui_prefs["default_cv_folder"] = st.session_state["active_cv_folder"]
                        save_ui_prefs(ui_prefs)
                        st.success("Đã lưu thư mục CV mặc định!")

                    cv_dir_resolved, found_cv_files = scan_doc_files_in_dir(st.session_state["active_cv_folder"])
                    if found_cv_files:
                        max_avail = min(50, len(found_cv_files))
                        default_take = min(12, max_avail)
                        if max_avail > 1:
                            n_take = st.slider(
                                f"Số lượng CV nạp từ `{cv_dir_resolved.name}/` (tìm thấy {len(found_cv_files)} file):",
                                min_value=1,
                                max_value=max_avail,
                                value=default_take,
                                key=f"cv_dir_limit_{cv_dir_resolved.name}_{max_avail}",
                            )
                        else:
                            n_take = 1
                            st.caption(f"Tìm thấy **1** file trong `{cv_dir_resolved.name}/`.")

                        if n_take > 20:
                            st.caption(
                                f"⏱️ Đang chọn **{n_take} CV**: gợi ý dùng chế độ **'Chỉ sinh câu hỏi cho ứng viên ĐẠT CV'** "
                                f"hoặc tăng **Workers lên 8–10** trong Cài đặt để chạy nhanh hơn."
                            )
                        for fp in found_cv_files[:n_take]:
                            b = fp.read_bytes()
                            cache_pdf_bytes(fp.name, b)
                            staged_entries.append({"name": fp.name, "bytes": b, "source_path": str(fp)})
                    else:
                        st.warning(f"Không tìm thấy file `.pdf`/`.docx`/`.txt` nào trong `{cv_dir_resolved}`.")
                else:
                    up_cvs = st.file_uploader(
                        "Chọn nhiều file CV (.pdf, .docx, .txt) hoặc file nén (.zip):",
                        type=["pdf", "docx", "txt", "zip"],
                        accept_multiple_files=True,
                        key="up_cvs_multi",
                    )
                    if up_cvs:
                        for uf in up_cvs:
                            b = uf.getvalue()
                            if uf.name.lower().endswith(".zip"):
                                for zname, zbytes in extract_files_from_zip(b):
                                    cache_pdf_bytes(zname, zbytes)
                                    staged_entries.append({"name": zname, "bytes": zbytes, "source_path": ""})
                            else:
                                cache_pdf_bytes(uf.name, b)
                                staged_entries.append({"name": uf.name, "bytes": b, "source_path": ""})

                    with st.expander("📁 Hoặc chọn nguyên thư mục từ trình duyệt", expanded=False):
                        try:
                            dir_files = st.file_uploader(
                                "Chọn thư mục CV trực tiếp:",
                                type=["pdf", "docx", "txt"],
                                accept_multiple_files="directory",
                                key="up_cv_dir_browser",
                            )
                        except TypeError:
                            dir_files = None
                            st.caption("Trình duyệt/phiên bản hiện tại không hỗ trợ chọn thư mục trực tiếp — dùng mục tải file hoặc .ZIP ở trên.")
                        if dir_files:
                            for uf in dir_files:
                                b = uf.getvalue()
                                cache_pdf_bytes(uf.name, b)
                                staged_entries.append({"name": uf.name, "bytes": b, "source_path": ""})

                # Deduplicate & cap smoothly at 50 CVs
                seen_names = set()
                unique_staged = []
                for e in staged_entries:
                    if e["name"] not in seen_names:
                        seen_names.add(e["name"])
                        unique_staged.append(e)
                if len(unique_staged) > 50:
                    st.warning(f"⚠️ Phát hiện {len(unique_staged)} file — nạp tối đa **50 CV đầu tiên** cho 1 đợt chạy.")
                    unique_staged = unique_staged[:50]
                staged_entries = unique_staged

                # Memoized Pre-flight Parse
                parse_cache: Dict[str, Dict[str, Any]] = st.session_state.setdefault("preflight_parse_cache", {})
                manual_texts: Dict[str, str] = st.session_state.setdefault("manual_cv_texts", {})
                parsed_preview_list: List[Dict[str, Any]] = []

                for i_s, entry in enumerate(staged_entries, start=1):
                    h = hashlib.md5(entry["bytes"]).hexdigest()[:12]
                    ckey = f"{entry['name']}::{h}::{enable_pii_redaction}::{','.join(pii_redact_fields)}"
                    if ckey not in parse_cache:
                        parse_cache[ckey] = parse_cv_file(
                            file_name=entry["name"],
                            raw_bytes=entry["bytes"],
                            parser=pdf_parser,
                            idx=i_s,
                            enable_pii=enable_pii_redaction,
                            pii_fields=pii_redact_fields,
                            source_path=entry["source_path"],
                        )
                    item = dict(parse_cache[ckey])
                    m_txt = manual_texts.get(entry["name"], "").strip()
                    if m_txt:
                        item = parse_cv_file(
                            file_name=entry["name"],
                            raw_bytes=entry["bytes"],
                            parser=pdf_parser,
                            idx=i_s,
                            enable_pii=enable_pii_redaction,
                            pii_fields=pii_redact_fields,
                            source_path=entry["source_path"],
                            manual_override_text=m_txt,
                        )
                    item["_entry_key"] = entry["name"]
                    parsed_preview_list.append(item)

                selected_cv_names: List[str] = [p["_entry_key"] for p in parsed_preview_list]
                if parsed_preview_list:
                    pf_rows = []
                    low_text_files = []
                    for p_cv in parsed_preview_list:
                        diag = p_cv.get("parse_diagnostics", {})
                        pstat = diag.get("parse_status", "OK")
                        if pstat == "SCANNED_OR_EMPTY":
                            st_badge = "🚫 Scan/Rỗng (<30 kt)"
                            low_text_files.append(p_cv)
                        elif pstat == "LOW_TEXT":
                            st_badge = "⚠️ Ít chữ (<120 kt)"
                            low_text_files.append(p_cv)
                        else:
                            st_badge = "✅ OK"
                        pf_rows.append(
                            {
                                "Chọn": True,
                                "Tên file": p_cv["pdf_filename"],
                                "Định dạng": Path(p_cv["pdf_filename"]).suffix.upper() or ".TXT",
                                "Số ký tự": diag.get("char_count", len(p_cv.get("raw_text", ""))),
                                "Lĩnh vực": p_cv.get("primary_domain", ""),
                                "Trạng thái": st_badge,
                            }
                        )
                    st.markdown(f"**📋 Kiểm tra nhanh trước khi chạy ({len(parsed_preview_list)} file):**")
                    edited_pf = st.data_editor(
                        pd.DataFrame(pf_rows),
                        use_container_width=True,
                        hide_index=True,
                        disabled=["Tên file", "Định dạng", "Số ký tự", "Lĩnh vực", "Trạng thái"],
                        column_config={"Chọn": st.column_config.CheckboxColumn("Chọn", default=True)},
                        key=f"pf_editor_{cv_mode}_{len(pf_rows)}",
                    )
                    selected_cv_names = edited_pf.loc[edited_pf["Chọn"] == True, "Tên file"].tolist()  # noqa: E712

                    if low_text_files:
                        st.warning(
                            f"⚠️ Phát hiện **{len(low_text_files)} file ít chữ / dạng ảnh scan**: "
                            + ", ".join(f"`{x['pdf_filename']}`" for x in low_text_files)
                            + ". Bạn có thể dán bổ sung văn bản thủ công bên dưới.",
                            icon="⚠️",
                        )
                        for lf in low_text_files:
                            fn_l = lf["pdf_filename"]
                            manual_texts[fn_l] = st.text_area(
                                f"✍️ Dán/bổ sung text cho `{fn_l}`:",
                                value=manual_texts.get(fn_l, ""),
                                height=90,
                                key=f"manual_sup_{fn_l}",
                            )

                    with st.expander("👁️ Xem trước nội dung CV đã trích xuất", expanded=False):
                        prev_map = {p["pdf_filename"]: p for p in parsed_preview_list}
                        pick_prev = st.selectbox("Chọn file CV:", list(prev_map.keys()), key="pre_cv_prev")
                        p_sel = prev_map[pick_prev]
                        p_diag = p_sel.get("parse_diagnostics", {})
                        st.caption(
                            f"Backend: `{p_diag.get('backend_used', '')}` • Độ dài: `{p_diag.get('char_count', 0):,} ký tự` • "
                            f"Lĩnh vực: `{p_sel.get('primary_domain', '')}` • "
                            f"Kỹ năng IT: `{', '.join(p_sel.get('skills', [])) or '(Không có)'}`"
                        )
                        st.text_area("pre_cv_txt", value=p_sel.get("raw_text", ""), height=200, label_visibility="collapsed")

            # ---------------- INTERVIEW OPTIONS & LAUNCH BUTTON ----------------
            st.divider()
            opt_c1, opt_c2 = st.columns([1.0, 2.4])
            opt_c1.number_input(
                "Số câu hỏi phỏng vấn (1–10):",
                min_value=1,
                max_value=10,
                step=1,
                key="p1_num_questions",
                on_change=_sync_num_q_from_page1,
            )
            iv_run_choice = opt_c2.selectbox(
                "Phạm vi & chế độ phỏng vấn khi chạy pipeline:",
                [
                    "Chỉ sinh bộ câu hỏi cho ứng viên ĐẠT CV (Khuyên dùng — Nhanh nhất)",
                    "Chỉ sinh bộ câu hỏi cho TẤT CẢ ứng viên",
                    "Tự động PV & chấm điểm cho ứng viên ĐẠT CV (1-lượt siêu tốc)",
                    "Tự động PV & chấm điểm cho TẤT CẢ ứng viên (1-lượt siêu tốc)",
                ],
                index=0,
            )
            mode_cfg = {
                "Chỉ sinh bộ câu hỏi cho ứng viên ĐẠT CV (Khuyên dùng — Nhanh nhất)": ("passed_only", "questions_only"),
                "Chỉ sinh bộ câu hỏi cho TẤT CẢ ứng viên": ("all", "questions_only"),
                "Tự động PV & chấm điểm cho ứng viên ĐẠT CV (1-lượt siêu tốc)": ("passed_only", "auto_passed"),
                "Tự động PV & chấm điểm cho TẤT CẢ ứng viên (1-lượt siêu tốc)": ("all", "auto_all"),
            }[iv_run_choice]

            if st.button(
                "🚀 Bắt đầu Tuyển dụng Tự động",
                type="primary",
                use_container_width=True,
                disabled=job_running,
            ):
                sel_set = set(selected_cv_names)
                pool: List[Dict[str, Any]] = []
                idx_c = 1
                for p_cv in parsed_preview_list:
                    if p_cv["pdf_filename"] in sel_set:
                        c_copy = dict(p_cv)
                        c_copy.pop("_entry_key", None)
                        c_copy["cv_id"] = f"CV-{idx_c:03d}"
                        pool.append(c_copy)
                        idx_c += 1

                if not pool:
                    st.error("Chưa có file CV nào được chọn. Vui lòng chọn thư mục hoặc tải lên ít nhất 1 hồ sơ CV.")
                else:
                    iv_scope, auto_iv_m = mode_cfg
                    job = BackgroundPipelineJob(
                        job_type="full_pipeline",
                        title=f"{active_jd.get('title', 'Tuyển dụng')} ({len(pool)} CV)",
                        total_cvs=len(pool),
                        candidate_pool=pool,
                    )
                    job.start(
                        crew.run_hierarchical_pipeline,
                        jd=active_jd,
                        cvs=pool,
                        interview_mode=iv_scope,
                        auto_interview_mode=auto_iv_m,
                        num_questions=int(st.session_state["cfg_num_questions"]),
                    )
                    st.session_state["active_job"] = job
                    st.session_state.pop("confirm_stop_job", None)
                    st.rerun()

        # Incremental Run (add 1-2 new CVs without re-scoring existing CVs)
        if active_out and not job_running:
            with st.expander("➕ Thêm 1–2 CV mới chạy bổ sung (Không chấm lại CV cũ)", expanded=False):
                ic1, ic2 = st.columns(2)
                inc_up = ic1.file_uploader(
                    "Tải thêm CV mới (.pdf/.docx/.txt):",
                    type=["pdf", "docx", "txt"],
                    accept_multiple_files=True,
                    key="inc_up",
                )
                cv_dir_inc, dir_pdfs_inc = scan_doc_files_in_dir(st.session_state["active_cv_folder"])
                used_fnames = {c.get("pdf_filename") for c in active_out.get("candidate_pool", [])}
                extra_files = [p.name for p in dir_pdfs_inc if p.name not in used_fnames][:30]
                inc_pick = ic2.multiselect(
                    f"Hoặc chọn nhanh file chưa chạy trong `{cv_dir_inc.name}/`:",
                    extra_files,
                    max_selections=2,
                )

                if st.button("⚡ Chạy bổ sung CHỈ cho CV mới", type="primary", use_container_width=True):
                    if not inc_up and not inc_pick:
                        st.warning("Vui lòng chọn ít nhất 1 file CV mới.")
                    else:
                        new_cvs: List[Dict[str, Any]] = []
                        idx_start = len(active_out.get("candidate_pool", [])) + 1
                        for uf in (inc_up or []):
                            b = uf.getvalue()
                            cache_pdf_bytes(uf.name, b)
                            new_cvs.append(
                                parse_cv_file(
                                    uf.name,
                                    b,
                                    pdf_parser,
                                    idx_start,
                                    enable_pii=enable_pii_redaction,
                                    pii_fields=pii_redact_fields,
                                )
                            )
                            idx_start += 1
                        for pname in inc_pick:
                            pf = cv_dir_inc / pname
                            if pf.exists():
                                b = pf.read_bytes()
                                cache_pdf_bytes(pf.name, b)
                                new_cvs.append(
                                    parse_cv_file(
                                        pf.name,
                                        b,
                                        pdf_parser,
                                        idx_start,
                                        enable_pii=enable_pii_redaction,
                                        pii_fields=pii_redact_fields,
                                        source_path=str(pf),
                                    )
                                )
                                idx_start += 1

                        job = BackgroundPipelineJob(
                            job_type="incremental",
                            title=f"Chạy bổ sung +{len(new_cvs)} CV mới",
                            total_cvs=len(new_cvs),
                            candidate_pool=new_cvs,
                            initial_jd_analysis=active_out.get("jd_analysis"),
                        )
                        job.start(
                            crew.add_candidates_incremental,
                            existing_run=active_out,
                            new_cvs=new_cvs,
                            interview_new_candidates=True,
                            num_questions=int(active_out.get("num_questions", num_questions)),
                        )
                        st.session_state["active_job"] = job
                        st.rerun()

        # ---------------------------------------------------------------------
        # KHU VỰC 2: BẢNG XẾP HẠNG, LỌC, SO SÁNH & TỰ ĐỘNG CHẤM PV
        # ---------------------------------------------------------------------
        if active_out:
            out = st.session_state["wf_out"]
            cur_jd = out.get("jd_analysis", {})
            rank_out = out.get("ranking_output", {})
            scr_list = out.get("parallel_screening", {}).get("results", [])
            scr_map = {r["cv_id"]: r for r in scr_list}
            iv_map = out.get("interviews", {})
            pool_map = {c["cv_id"]: c for c in out.get("candidate_pool", [])}
            ranked_cands = rank_out.get("ranked_candidates", [])
            exec_m = out.get("execution_metrics", {})
            hr_overrides = out.get("hr_overrides", {})
            run_cv_pct = int(round(float(rank_out.get("cv_weight", cv_weight)) * 100))
            run_iv_pct = int(round(float(rank_out.get("interview_weight", interview_weight)) * 100))
            run_num_q = int(out.get("num_questions", 4))

            st.divider()
            st.markdown(f"### 2️⃣ Bảng Xếp hạng Ứng viên — `{cur_jd.get('title', '')}`")
            st.caption(
                f"Phiên: `{out['run_id']}` • Chế độ: `{out.get('llm_mode', '')}` • "
                f"Ngưỡng Đạt CV: `{cur_jd.get('pass_threshold', 65)}/100` • "
                f"Điểm Tổng: `{run_cv_pct}% CV + {run_iv_pct}% PV` • Số câu PV: `{run_num_q}`"
            )

            with st.expander("📄 Xem JD gốc & Rubric chuẩn hóa của phiên này (`JD_Analyzer`)", expanded=False):
                jd_c1, jd_c2 = st.columns([1.3, 1.0])
                with jd_c1:
                    st.markdown(f"**Vị trí:** {cur_jd.get('title', '')} (`{cur_jd.get('level', '')}` • `>= {cur_jd.get('min_experience_years', 0)} năm KN` • Lĩnh vực: `{cur_jd.get('domain', '')}`)")
                    st.markdown("**Kỹ năng bắt buộc:** " + (", ".join(f"`{s}`" for s in cur_jd.get("must_have_skills", [])) or "_Không giới hạn_"))
                    st.markdown("**Kỹ năng ưu tiên:** " + (", ".join(f"`{s}`" for s in cur_jd.get("nice_to_have_skills", [])) or "_Không có_"))
                    if cur_jd.get("hr_custom_criteria"):
                        st.markdown(f"**🎯 Tiêu chí ưu tiên HR:** {cur_jd['hr_custom_criteria']}")
                    st.info(f"**Tóm tắt `JD_Analyzer` ({cur_jd.get('analysis_source', '')}):** {cur_jd.get('llm_analysis_note', '')}")
                with jd_c2:
                    rb_spec = cur_jd.get("rubric_spec") or {"hard_skills": 40, "experience": 30, "projects": 20, "policy_culture_fit": 10}
                    st.markdown(
                        f"**Rubric 100đ:** Hard Skills `{rb_spec.get('hard_skills', 40)}` • "
                        f"Experience `{rb_spec.get('experience', 30)}` • "
                        f"Projects `{rb_spec.get('projects', 20)}` • Policy `{rb_spec.get('policy_culture_fit', 10)}`"
                    )
                    st.caption("Trích dẫn HR Policy RAG: " + (", ".join(cur_jd.get("rag_policy_citations", [])) or "Mặc định"))
                st.text_area("run_jd_raw_view", value=cur_jd.get("raw_text", ""), height=170, label_visibility="collapsed")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tổng CV", f"{rank_out.get('total_candidates', len(ranked_cands))} hồ sơ")
            k2.metric("Đạt vòng CV", f"{rank_out.get('shortlisted_count', 0)} ứng viên")
            k3.metric("Thời gian chạy", f"{exec_m.get('total_pipeline_sec', 0)} giây")
            k4.metric("Song song", f"{out.get('parallel_screening', {}).get('parallel_workers', num_workers)} luồng")

            # Auto-interview button (launches non-blocking 1-Shot Parallel Background Job!)
            ab1, ab2 = st.columns([2.3, 1.5])
            overwrite_p1 = ab2.checkbox("Chấm lại cả ứng viên đã có điểm PV", value=False, key="p1_overwrite_iv")
            if ab1.button(
                "🤖 Tự động tạo câu trả lời & chấm PV cho tất cả ứng viên (1-lượt siêu tốc)",
                type="secondary",
                use_container_width=True,
                key="p1_btn_auto_iv",
                disabled=job_running,
            ):
                job = BackgroundPipelineJob(
                    job_type="auto_interview",
                    title=f"Tự động PV 1-Shot ({len(out.get('candidate_pool', []))} ứng viên)",
                    total_cvs=len(out.get("candidate_pool", [])),
                    candidate_pool=out.get("candidate_pool", []),
                    initial_screenings=scr_map,
                    initial_interviews=iv_map,
                    initial_jd_analysis=cur_jd,
                )
                job.start(
                    crew.auto_interview_all_candidates,
                    existing_run=out,
                    overwrite_existing=overwrite_p1,
                )
                st.session_state["active_job"] = job
                st.rerun()

            # Filters & Search
            flt1, flt2 = st.columns([1.3, 2.2])
            status_filter = flt1.radio(
                "Lọc kết quả:",
                ["Tất cả", "ĐẠT", "TRƯỢT"],
                horizontal=True,
                key="rank_status_filter",
            )
            search_kw = flt2.text_input(
                "🔍 Tìm theo tên, mã CV hoặc kỹ năng:",
                placeholder="VD: Python, CV-001, Dat...",
                key="rank_search_kw",
            ).strip().lower()

            filtered_cands = []
            for r in ranked_cands:
                if status_filter == "ĐẠT" and not r.get("passed_screening"):
                    continue
                if status_filter == "TRƯỢT" and r.get("passed_screening"):
                    continue
                if search_kw:
                    scr_i = scr_map.get(r["cv_id"], {})
                    cv_i = pool_map.get(r["cv_id"], {})
                    haystack = " ".join(
                        [
                            r.get("cv_id", ""),
                            r.get("full_name", ""),
                            " ".join(scr_i.get("matched_must_have", [])),
                            " ".join(cv_i.get("skills", [])),
                            r.get("pass_fail_reason_vi", ""),
                        ]
                    ).lower()
                    if search_kw not in haystack:
                        continue
                filtered_cands.append(r)

            main_rows = []
            for r in filtered_cands:
                nm = f"🆕 {r['full_name']}" if r.get("is_incremental_addition") else r["full_name"]
                if r.get("is_domain_mismatch") or (scr_map.get(r["cv_id"], {}).get("is_domain_mismatch")):
                    nm = f"⚠️ {nm} [Lệch ngành]"
                _, iv_short, _ = get_interview_status_info(iv_map.get(r["cv_id"]))
                iv_label = f"{r['interview_score']} ({iv_short})"
                hr_ov = hr_overrides.get(r["cv_id"], {})
                hr_dec = hr_ov.get("decision", r.get("hr_decision", "Theo AI"))
                res_label = "✅ ĐẠT" if r["passed_screening"] else "❌ TRƯỢT"
                if hr_dec == "Duyệt ĐẠT thủ công":
                    res_label += " • 🧑‍💼 HR Duyệt"
                elif hr_dec == "Loại thủ công":
                    res_label += " • 🧑‍💼 HR Loại"

                main_rows.append(
                    {
                        "Hạng": f"#{r['ai_rank']}",
                        "Ứng viên": f"{nm} ({r['cv_id']})",
                        "Điểm CV": r["screening_score"],
                        "Điểm Phỏng vấn": iv_label,
                        f"Điểm Tổng ({run_cv_pct}/{run_iv_pct})": r["final_composite_score"],
                        "Kết quả": res_label,
                        "Lý do Đạt / Trượt": r.get("pass_fail_reason_vi", ""),
                    }
                )
            st.dataframe(pd.DataFrame(main_rows), use_container_width=True, hide_index=True)

            # Direct 2-3 Candidate Comparison
            with st.expander("⚖️ So sánh trực tiếp 2–3 ứng viên", expanded=False):
                cmp_opts = {f"#{r['ai_rank']} {r['full_name']} ({r['cv_id']}) — {r['final_composite_score']}đ": r["cv_id"] for r in ranked_cands}
                default_cmp = list(cmp_opts.keys())[: min(2, len(cmp_opts))]
                picked_cmp = st.multiselect(
                    "Chọn 2 đến 3 ứng viên để đối chiếu song song:",
                    options=list(cmp_opts.keys()),
                    default=default_cmp,
                    max_selections=3,
                    key="cmp_candidates_ms",
                )
                if len(picked_cmp) >= 2:
                    cmp_ids = [cmp_opts[k] for k in picked_cmp]
                    metrics_rows = [
                        ("Hạng AI", [f"#{next(r for r in ranked_cands if r['cv_id'] == cid)['ai_rank']}" for cid in cmp_ids]),
                        ("Điểm Tổng", [f"{next(r for r in ranked_cands if r['cv_id'] == cid)['final_composite_score']}/100" for cid in cmp_ids]),
                        ("Điểm CV (Qwen / MiniLM)", [f"{scr_map.get(cid, {}).get('screening_score', 0)} (LLM: {_fmt(scr_map.get(cid, {}).get('llm_score'))} | ML: {_fmt(scr_map.get(cid, {}).get('transfer_ml_score'))})" for cid in cmp_ids]),
                        ("Điểm Phỏng vấn", [f"{next(r for r in ranked_cands if r['cv_id'] == cid)['interview_score']} ({get_interview_status_info(iv_map.get(cid))[1]})" for cid in cmp_ids]),
                        ("Rubric: Hard Skills (/40)", [f"{scr_map.get(cid, {}).get('rubric_breakdown', {}).get('hard_skills_40', 0)}/40" for cid in cmp_ids]),
                        ("Rubric: Experience (/30)", [f"{scr_map.get(cid, {}).get('rubric_breakdown', {}).get('experience_30', 0)}/30" for cid in cmp_ids]),
                        ("Rubric: Projects (/20)", [f"{scr_map.get(cid, {}).get('rubric_breakdown', {}).get('projects_20', 0)}/20" for cid in cmp_ids]),
                        ("Rubric: Policy Fit (/10)", [f"{scr_map.get(cid, {}).get('rubric_breakdown', {}).get('policy_culture_fit_10', 0)}/10" for cid in cmp_ids]),
                        ("Lĩnh vực / Lệch ngành", [f"{scr_map.get(cid, {}).get('primary_domain', '—')}" + (" ⚠️ Lệch ngành" if scr_map.get(cid, {}).get("is_domain_mismatch") else "") for cid in cmp_ids]),
                        ("Kỹ năng khớp", [", ".join(scr_map.get(cid, {}).get("matched_must_have", [])) or "Không có" for cid in cmp_ids]),
                        ("Kỹ năng thiếu", [", ".join(scr_map.get(cid, {}).get("missing_must_have", [])) or "Đầy đủ" for cid in cmp_ids]),
                        ("Quyết định HR", [hr_overrides.get(cid, {}).get("decision", "Theo AI") for cid in cmp_ids]),
                    ]
                    cmp_dict: Dict[str, List[Any]] = {"Tiêu chí đối chiếu": [m[0] for m in metrics_rows]}
                    for idx_c, cid in enumerate(cmp_ids):
                        col_name = f"{pool_map.get(cid, {}).get('full_name', cid)} ({cid})"
                        cmp_dict[col_name] = [m[1][idx_c] for m in metrics_rows]
                    st.dataframe(pd.DataFrame(cmp_dict), use_container_width=True, hide_index=True)
                else:
                    st.info("Hãy chọn ít nhất 2 ứng viên để so sánh song song.")

            with st.expander("📊 Xem chi tiết điểm thành phần (Transfer ML vs Qwen), Tổng hợp Ranker & EEOC Audit", expanded=False):
                det_rows = [
                    {
                        "Hạng": r["ai_rank"],
                        "Mã CV": r["cv_id"],
                        "Hồ sơ": r["full_name"],
                        "Khuyến nghị": r.get("ranker_tier", "-"),
                        "MiniLM CPU": r.get("transfer_ml_score"),
                        "Qwen 72B": r.get("llm_score"),
                        "Điểm CV": r["screening_score"],
                        "Điểm PV": r["interview_score"],
                        "Nguồn PV": get_interview_status_info(iv_map.get(r["cv_id"]))[1],
                        "Điểm Tổng": r["final_composite_score"],
                        "Quyết định HR": hr_overrides.get(r["cv_id"], {}).get("decision", r.get("hr_decision", "Theo AI")),
                        "Ghi chú HR": hr_overrides.get(r["cv_id"], {}).get("note", r.get("hr_note", "")),
                        "Tác tử": r.get("screener_agent", ""),
                        "Nguồn chấm CV": r.get("scoring_source", ""),
                    }
                    for r in ranked_cands
                ]
                df_det = pd.DataFrame(det_rows)
                st.dataframe(df_det, use_container_width=True, hide_index=True)

                ba = rank_out.get("bias_audit", {})
                rc1, rc2 = st.columns([1.5, 1.0])
                rc1.info(
                    f"**🏆 Tổng hợp `Ranker_Agent`:** {rank_out.get('executive_summary_vi', '')}\n\n"
                    f"**Khuyến nghị:** {rank_out.get('hiring_decision_notes_vi', '')}"
                )
                rc2.success(
                    f"**⚖️ EEOC Bias Audit:** Ẩn danh PII `{ba.get('pii_redaction_enforced_pct', 100)}%` • "
                    f"Gender DI `{ba.get('gender_disparate_impact_ratio', 1.0)}` • "
                    f"Age DI `{ba.get('age_disparate_impact_ratio', 1.0)}`"
                )

                d1, d2 = st.columns(2)
                d1.download_button(
                    "⬇️ Tải CSV (Excel)",
                    data=df_det.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"shortlist_{cur_jd.get('jd_id', 'run')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                d2.download_button(
                    "⬇️ Tải Báo cáo Markdown",
                    data=export_markdown_report(cur_jd, rank_out, hr_overrides).encode("utf-8"),
                    file_name=f"report_{cur_jd.get('jd_id', 'run')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            trace_rows = out.get("pipeline_trace", [])
            with st.expander(f"📋 Xem nhật ký tiến trình Pipeline ({len(trace_rows)} bước)", expanded=False):
                st.caption(f"JD_Analyzer ({cur_jd.get('analysis_source', '')}): {cur_jd.get('llm_analysis_note', '')}")
                if trace_rows:
                    st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

            # -----------------------------------------------------------------
            # KHU VỰC 3: HỒ SƠ CHI TIẾT 1 ỨNG VIÊN
            # -----------------------------------------------------------------
            if ranked_cands:
                st.divider()
                st.markdown("### 3️⃣ Hồ sơ Chi tiết 1 Ứng viên")
                cand_opts = {
                    f"#{r['ai_rank']} | {r['full_name']} ({r['cv_id']}) — Tổng: {r['final_composite_score']}/100 ({'✅ ĐẠT' if r['passed_screening'] else '❌ TRƯỢT'})"
                    + (" ⚠️ Lệch ngành" if r.get("is_domain_mismatch") else ""): r["cv_id"]
                    for r in ranked_cands
                }
                sel_c1, sel_c2 = st.columns([3.2, 1.1])
                insp_id = cand_opts[sel_c1.selectbox("Chọn ứng viên để xem chi tiết:", list(cand_opts.keys()))]
                if sel_c2.button("🔄 Chấm lại CV ứng viên này", use_container_width=True, key=f"rescreen_{insp_id}"):
                    with st.spinner(f"Đang chấm lại CV `{insp_id}` bằng cấu hình hiện tại..."):
                        st.session_state["wf_out"] = crew.rescreen_single_candidate(out, insp_id)
                    st.rerun()

                insp_rank = next(r for r in ranked_cands if r["cv_id"] == insp_id)
                insp_scr = scr_map.get(insp_id, {})
                insp_cv = pool_map.get(insp_id, {})
                insp_iv = iv_map.get(insp_id)

                if insp_scr.get("is_domain_mismatch") or insp_rank.get("is_domain_mismatch"):
                    st.warning(
                        "⚠️ **Nghi lệch ngành so với JD:** Hồ sơ ứng viên có kỹ năng cốt lõi rất thấp hoặc khác lĩnh vực chuyên môn với JD hiện tại.",
                        icon="⚠️",
                    )

                t_cv, t_score, t_iv = st.tabs(
                    [
                        "📄 1. Nội dung CV đầy đủ",
                        "📊 2. Chi tiết điểm & Lý do AI chấm",
                        "💬 3. Câu hỏi & Câu trả lời Phỏng vấn",
                    ]
                )

                with t_cv:
                    view_mode = st.radio(
                        "Chế độ xem hồ sơ:",
                        [
                            "🛡️ Đã ẩn danh PII (Văn bản AI đọc)",
                            "📄 Bản gốc trích xuất",
                            "🖼️ Xem file PDF gốc trực tiếp",
                        ],
                        horizontal=True,
                        key=f"cv_view_mode_{insp_id}",
                    )
                    pii_stats = insp_scr.get("pii_redaction_stats") or insp_cv.get("pii_redaction_stats")
                    if not pii_stats and insp_cv.get("raw_text"):
                        _, pii_stats = pdf_parser.redact_pii_with_stats(
                            insp_cv.get("raw_text", ""),
                            enabled=True,
                            candidate_name_hint=insp_cv.get("full_name"),
                        )
                    if pii_stats:
                        st.caption(
                            f"🛡️ **Thống kê mục PII đã che ({pii_stats.get('total', 0)} mục):** "
                            f"Email: `{pii_stats.get('Email', 0)}` • SĐT: `{pii_stats.get('SĐT', 0)}` • "
                            f"Giới tính: `{pii_stats.get('Giới tính', 0)}` • Tuổi: `{pii_stats.get('Tuổi', 0)}` • "
                            f"Tên riêng: `{pii_stats.get('Tên riêng', 0)}`"
                        )

                    if view_mode.startswith("🖼️"):
                        pdf_bytes = get_pdf_bytes_for_cv(insp_cv)
                        if pdf_bytes:
                            b64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")
                            st.markdown(
                                f'<iframe src="data:application/pdf;base64,{b64_pdf}" width="100%" height="620" '
                                f'style="border: 1px solid #cbd5e1; border-radius: 8px;"></iframe>',
                                unsafe_allow_html=True,
                            )
                            st.download_button(
                                "⬇️ Tải xuống file PDF gốc",
                                data=pdf_bytes,
                                file_name=insp_cv.get("pdf_filename") or f"{insp_id}.pdf",
                                mime="application/pdf",
                            )
                        else:
                            st.info("Không tìm thấy file PDF nhị phân gốc — chuyển sang chế độ **Bản gốc trích xuất** để đọc toàn văn.")
                    else:
                        is_red = view_mode.startswith("🛡️")
                        full_text = (
                            insp_scr.get("bias_redacted_text") or insp_cv.get("bias_redacted_text", "")
                            if is_red
                            else insp_cv.get("raw_text", "(Không có văn bản gốc)")
                        )
                        st.caption(
                            f"File: `{insp_cv.get('pdf_filename', insp_id)}` • Độ dài: `{len(full_text):,} ký tự` • "
                            f"Lĩnh vực: `{insp_cv.get('primary_domain', insp_scr.get('primary_domain', '—'))}`"
                        )
                        st.text_area("full_cv_viewer", value=full_text, height=400, label_visibility="collapsed")

                with t_score:
                    tm_det = insp_scr.get("transfer_ml_details", {})
                    rb = insp_scr.get("rubric_breakdown", {})
                    s_llm_pct = int(round(float(insp_scr.get("llm_weight", llm_weight)) * 100))
                    s_tm_pct = int(round(float(insp_scr.get("transfer_weight", transfer_weight)) * 100))

                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric(
                        f"Transfer ML MiniLM ({s_tm_pct}%)",
                        f"{_fmt(insp_scr.get('transfer_ml_score'))}/100",
                        f"prob={tm_det.get('transfer_prob', '—')} | cos={tm_det.get('cosine_similarity', '—')}",
                    )
                    s2.metric(
                        f"Qwen2.5-72B LLM ({s_llm_pct}%)",
                        f"{_fmt(insp_scr.get('llm_score'))}/100",
                        "Live LLM" if insp_scr.get("used_live_llm") else "Fallback",
                    )
                    s3.metric(
                        "Điểm CV Kết hợp",
                        f"{insp_scr.get('screening_score', 0)}/100",
                        "✅ ĐẠT" if insp_scr.get("passed_screening") else "❌ TRƯỢT",
                    )
                    s4.metric(
                        "Khuyến nghị Ranker",
                        insp_rank.get("ranker_tier", "-"),
                        f"Tổng: {insp_rank['final_composite_score']}/100",
                    )

                    if insp_scr.get("passed_screening"):
                        st.success(f"**Kết luận vòng CV:** {insp_scr.get('pass_fail_reason_vi', '')}")
                    else:
                        st.error(f"**Kết luận vòng CV:** {insp_scr.get('pass_fail_reason_vi', '')}")
                    st.caption(f"Công thức ghép: `{insp_scr.get('fusion_formula', '')}`")

                    df_rb = pd.DataFrame(
                        [
                            {"Tiêu chí Rubric": "Hard Skills (Kỹ năng kỹ thuật)", "Điểm": rb.get("hard_skills_40", 0), "Tối đa": 40},
                            {"Tiêu chí Rubric": "Experience (Kinh nghiệm thực tế)", "Điểm": rb.get("experience_30", 0), "Tối đa": 30},
                            {"Tiêu chí Rubric": "Projects (Dự án & Tác động)", "Điểm": rb.get("projects_20", 0), "Tối đa": 20},
                            {"Tiêu chí Rubric": "Policy & Culture Fit (Quy chuẩn)", "Điểm": rb.get("policy_culture_fit_10", 0), "Tối đa": 10},
                        ]
                    )
                    st.dataframe(df_rb, use_container_width=True, hide_index=True)

                    st.markdown("**💬 Nhận xét của AI:**")
                    st.info(insp_scr.get("rationale", ""))
                    st.markdown(f"**🏆 Đề xuất của `Ranker_Agent`:** {insp_rank.get('ranker_justification_vi', '')}")

                    c_ok, c_gap = st.columns(2)
                    with c_ok:
                        st.markdown("**✅ Điểm mạnh & Kỹ năng khớp:**")
                        for x in insp_scr.get("strengths_vi", []):
                            st.markdown(f"- {x}")
                        st.markdown(
                            "".join(f'<span class="pill-ok">{s}</span>' for s in insp_scr.get("matched_must_have", [])) or "<i>Không có</i>",
                            unsafe_allow_html=True,
                        )
                    with c_gap:
                        st.markdown("**⚠️ Khoảng trống kỹ năng (Gap):**")
                        for x in insp_scr.get("risks_or_gaps_vi", []):
                            st.markdown(f"- {x}")
                        st.markdown(
                            "".join(f'<span class="pill-gap">{s}</span>' for s in insp_scr.get("missing_must_have", [])) or "<i>Đầy đủ</i>",
                            unsafe_allow_html=True,
                        )

                    st.divider()
                    with st.container(border=True):
                        st.markdown("#### 🧑‍💼 Phê duyệt & Ghi chú của HR (Human-in-the-Loop)")
                        cur_hr = hr_overrides.get(insp_id, {})
                        hr_choices = ["Theo AI", "Duyệt ĐẠT thủ công", "Loại thủ công"]
                        cur_dec = cur_hr.get("decision", "Theo AI")
                        dec_idx = hr_choices.index(cur_dec) if cur_dec in hr_choices else 0
                        hc1, hc2 = st.columns([1.2, 2.0])
                        new_hr_dec = hc1.selectbox("Quyết định của HR:", hr_choices, index=dec_idx, key=f"hr_dec_{out['run_id']}_{insp_id}")
                        new_hr_note = hc2.text_area(
                            "Ghi chú đánh giá của HR:",
                            value=cur_hr.get("note", ""),
                            height=75,
                            placeholder="VD: Ứng viên có tư duy tốt, phù hợp văn hóa team...",
                            key=f"hr_note_{out['run_id']}_{insp_id}",
                        )
                        if st.button("💾 Lưu quyết định HR", type="primary", key=f"save_hr_{out['run_id']}_{insp_id}"):
                            ov_map = dict(out.get("hr_overrides", {}))
                            ov_map[insp_id] = {"decision": new_hr_dec, "note": new_hr_note.strip()}
                            out["hr_overrides"] = ov_map
                            for r_item in out.get("ranking_output", {}).get("ranked_candidates", []):
                                if r_item["cv_id"] == insp_id:
                                    r_item["hr_decision"] = new_hr_dec
                                    r_item["hr_note"] = new_hr_note.strip()
                            st.session_state["wf_out"] = mongo_state.save_pipeline_run(out)
                            st.success("Đã lưu quyết định & ghi chú HR!")
                            st.rerun()

                    with st.expander("🧾 Xem JSON Pydantic gốc", expanded=False):
                        st.json({"CVScreeningLLMOutput": insp_scr.get("pydantic_json"), "RankingSynthesis": rank_out.get("pydantic_json")})

                with t_iv:
                    if insp_iv:
                        jg = insp_iv.get("question_quality_judge", {})
                        qs_list = insp_iv.get("qa_transcript", [])
                        n_qs_actual = len(qs_list)
                        iv_tag, iv_short, iv_badge = get_interview_status_info(insp_iv)
                        has_graded_answers = iv_tag in ("live_human", "auto_ai")

                        st.markdown(
                            f"**Trạng thái phỏng vấn:** `{iv_badge}` ({insp_iv.get('interview_mode_label', iv_short)}) &nbsp;|&nbsp; "
                            f"**Số câu hỏi:** `{n_qs_actual}` &nbsp;|&nbsp; "
                            f"**Điểm PV:** `{insp_iv.get('interview_score', 0)}/100` &nbsp;|&nbsp; "
                            f"**Chất lượng câu hỏi (Judge):** `{jg.get('overall_score_5', 0)}/5.0`"
                        )
                        if jg.get("judge_comment_vi"):
                            st.caption(f"Nhận xét Quality Judge: {jg['judge_comment_vi']}")

                        if not has_graded_answers:
                            if st.button(
                                f"🤖 Tự động trả lời & chấm PV ({n_qs_actual} câu — 1 lượt) cho {insp_rank['full_name']}",
                                key=f"btn_auto_one_{insp_id}",
                            ):
                                with st.spinner("Đang tự động trả lời & chấm 1 lượt..."):
                                    st.session_state["wf_out"] = crew.auto_interview_all_candidates(
                                        existing_run=out, target_cv_ids=[insp_id], overwrite_existing=True
                                    )
                                st.rerun()

                        for q in qs_list:
                            with st.container(border=True):
                                st.markdown(f"**{q['q_id']}/{n_qs_actual} — {q.get('category', '')}** (`{q.get('target_competency', '')}`)")
                                st.write(q.get("question", ""))
                                if has_graded_answers:
                                    ans_role_lbl = (
                                        "🧑‍💻 Câu trả lời thực tế của ứng viên:"
                                        if iv_tag == "live_human"
                                        else "🤖 Câu trả lời mô phỏng theo CV (Auto-Simulated):"
                                    )
                                    st.markdown(f"**{ans_role_lbl}**\n> {q.get('candidate_answer', '')}")
                                    rb_q = q.get("answer_rubric") or {}
                                    rb_str = (
                                        f" (Chính xác `{rb_q.get('technical_accuracy_40', '-')}/40` • "
                                        f"Chiều sâu `{rb_q.get('depth_and_metrics_30', '-')}/30` • "
                                        f"Kiến trúc `{rb_q.get('architecture_clarity_30', '-')}/30`)"
                                        if rb_q
                                        else ""
                                    )
                                    st.success(
                                        f"**🤖 AI Chấm điểm (`{q.get('evaluation_source', '')}`): {q.get('answer_score_100', 0)}/100**{rb_str}\n\n"
                                        f"- **Nhận xét:** {q.get('feedback_vi', '')}\n"
                                        + (f"- **Điểm tốt:** {q.get('strengths_vi', '')}\n" if q.get("strengths_vi") else "")
                                        + (f"- **Cần bổ sung:** {q.get('improvements_vi', '')}" if q.get("improvements_vi") else "")
                                    )
                                else:
                                    st.caption(f"🎯 Tín hiệu câu trả lời tốt: {q.get('expected_good_signals', '')}")
                    else:
                        st.info("Ứng viên này chưa được sinh bộ câu hỏi phỏng vấn.")
                        g1, g2 = st.columns(2)
                        if g1.button(f"✨ Sinh {run_num_q} câu hỏi PV cho {insp_rank['full_name']}", key=f"btn_gen_{insp_id}", use_container_width=True):
                            with st.spinner(f"Đang sinh bộ {run_num_q} câu hỏi..."):
                                out["interviews"][insp_id] = crew.conduct_technical_interview(
                                    insp_cv, insp_scr, cur_jd, num_questions=run_num_q
                                )
                                out["ranking_output"] = crew.update_ranking_scores_fast(out)
                                st.session_state["wf_out"] = mongo_state.save_pipeline_run(out)
                            st.rerun()
                        if g2.button(f"🤖 Tự động PV & chấm (1-Shot) cho {insp_rank['full_name']}", key=f"btn_uni_{insp_id}", use_container_width=True):
                            with st.spinner("Đang chạy 1-Shot tự động PV & chấm điểm..."):
                                out["interviews"][insp_id] = crew.conduct_unified_auto_interview(
                                    insp_cv, insp_scr, cur_jd, num_questions=run_num_q
                                )
                                out["ranking_output"] = crew.update_ranking_scores_fast(out)
                                st.session_state["wf_out"] = mongo_state.save_pipeline_run(out)
                            st.rerun()

    # =========================================================================
    # PAGE 2: INTERACTIVE AI TECHNICAL INTERVIEW ROOM (CLEAN ENTERPRISE UX)
    # =========================================================================
    elif page == "💬 Phòng Phỏng vấn AI":
        st.markdown(
            """
            <div class="hero-box">
                <h2>💬 Phòng Phỏng vấn Kỹ thuật Tương tác</h2>
                <p>Ứng viên trả lời trực tiếp từng câu hỏi chuyên môn — <b>Qwen2.5-72B</b> phản biện & chấm rubric 3 tiêu chí tức thì và đồng bộ ngay về Bảng Xếp hạng ở <b>Trang 1</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_offline_warning(use_live_llm, api_key)

        if st.session_state.get("active_job") is not None:
            render_live_mission_control(verified_reports, mongo_state)

        # Session Switcher
        all_runs_p2 = mongo_state.list_pipeline_runs(limit=50)
        active_run = st.session_state.get("wf_out")
        if all_runs_p2:
            p2_run_map: Dict[str, str] = {}
            p2_labels: List[str] = []
            default_p2_idx = 0
            active_rid = active_run.get("run_id") if active_run else None
            for idx_r, r in enumerate(all_runs_p2):
                n_c = r.get("ranking_output", {}).get("total_candidates", len(r.get("candidate_pool", [])))
                ts = str(r.get("updated_at") or r.get("created_at") or "")[:16].replace("T", " ")
                lbl = f"📂 {r['run_id']} | {r.get('jd_title', 'JD')} | {n_c} CV | {ts}"
                p2_run_map[lbl] = r["run_id"]
                p2_labels.append(lbl)
                if active_rid and r["run_id"] == active_rid:
                    default_p2_idx = idx_r

            sw1, sw2 = st.columns([3.8, 1.0])
            picked_p2_run = sw1.selectbox(
                "Chuyển đổi phiên nhanh (Session Switcher):",
                p2_labels,
                index=default_p2_idx,
                key="p2_session_switcher",
            )
            if sw2.button("📥 Chuyển phiên", use_container_width=True, key="p2_btn_switch_run"):
                doc = mongo_state.get_pipeline_run(p2_run_map[picked_p2_run])
                if doc:
                    st.session_state["wf_out"] = doc
                    st.session_state["wf_jd"] = doc.get("jd_analysis", {})
                    st.session_state["wf_pool"] = doc.get("candidate_pool", [])
                    st.rerun()

        active_run = st.session_state.get("wf_out")
        if not active_run:
            st.info("💡 Hãy chọn một phiên đã lưu ở thanh **Chuyển đổi phiên nhanh** phía trên hoặc chạy 1 đợt tuyển dụng mới ở **Trang 1** để bắt đầu phỏng vấn.")
            return

        cur_jd = active_run.get("jd_analysis", {})
        cur_pool = active_run.get("candidate_pool", [])
        scr_lookup = {r["cv_id"]: r for r in active_run.get("parallel_screening", {}).get("results", [])}
        iv_lookup = active_run.get("interviews", {})
        run_num_q = int(active_run.get("num_questions", num_questions))

        st.caption(
            f"Phiên `{active_run['run_id']}` — Vị trí: **{cur_jd.get('title', '')}** • "
            f"Số câu hỏi: `{run_num_q}` • Trọng số Tổng: `{cv_pct}% CV / {iv_pct}% PV`"
        )

        # Auto-interview ALL button inside Page 2 (non-blocking 1-Shot Parallel Job)
        job_running_p2 = st.session_state.get("active_job") is not None
        p2a1, p2a2 = st.columns([2.3, 1.5])
        overwrite_p2 = p2a2.checkbox("Chấm lại cả ứng viên đã có điểm PV", value=False, key="p2_overwrite_iv")
        if p2a1.button(
            "🤖 Tự động tạo câu trả lời & chấm PV cho tất cả ứng viên (1-lượt siêu tốc)",
            use_container_width=True,
            key="p2_btn_auto_iv",
            disabled=job_running_p2,
        ):
            job = BackgroundPipelineJob(
                job_type="auto_interview",
                title=f"Tự động PV 1-Shot ({len(cur_pool)} ứng viên)",
                total_cvs=len(cur_pool),
                candidate_pool=cur_pool,
                initial_screenings=scr_lookup,
                initial_interviews=iv_lookup,
                initial_jd_analysis=cur_jd,
            )
            job.start(
                crew.auto_interview_all_candidates,
                existing_run=active_run,
                overwrite_existing=overwrite_p2,
            )
            st.session_state["active_job"] = job
            st.rerun()

        # Candidate Filter
        cand_filter = st.radio(
            "Lọc ứng viên trong phòng phỏng vấn:",
            ["Tất cả ứng viên", "Chỉ ứng viên ĐẠT CV", "Chỉ ứng viên chưa PV"],
            horizontal=True,
            key="p2_cand_filter",
        )

        filtered_pool: List[Dict[str, Any]] = []
        for c in cur_pool:
            cid = c["cv_id"]
            scr_c = scr_lookup.get(cid, {})
            iv_tag_c, _, _ = get_interview_status_info(iv_lookup.get(cid))
            if cand_filter == "Chỉ ứng viên ĐẠT CV" and not scr_c.get("passed_screening", False):
                continue
            if cand_filter == "Chỉ ứng viên chưa PV" and iv_tag_c != "unanswered":
                continue
            filtered_pool.append(c)

        if not filtered_pool:
            st.warning("Không có ứng viên nào khớp bộ lọc hiện tại. Đổi bộ lọc sang `Tất cả ứng viên`.")
            return

        cand_map: Dict[str, Dict[str, Any]] = {}
        for c in filtered_pool:
            cid = c["cv_id"]
            _, _, iv_badge_c = get_interview_status_info(iv_lookup.get(cid))
            scr_c = scr_lookup.get(cid, {})
            cv_sc_str = f" | CV: {scr_c['screening_score']}đ" if "screening_score" in scr_c else ""
            cand_map[f"{cid} — {c['full_name']} ({c.get('experience_years', 0)} năm KN{cv_sc_str}) [{iv_badge_c}]"] = c

        sc1, sc2 = st.columns([3.2, 1.1])
        chosen_cand = cand_map[sc1.selectbox("Chọn ứng viên vào phòng phỏng vấn:", list(cand_map.keys()))]
        run_tag = active_run["run_id"]
        chat_key = f"chat_{run_tag}_{chosen_cand['cv_id']}"

        if sc2.button("🔄 Phỏng vấn lại từ đầu", use_container_width=True, key=f"reset_{chat_key}"):
            s_res = scr_lookup[chosen_cand["cv_id"]]
            iv_d = iv_lookup.get(chosen_cand["cv_id"]) or crew.conduct_technical_interview(
                chosen_cand, s_res, cur_jd, num_questions=run_num_q
            )
            qs_fresh = iv_d.get("qa_transcript", [])
            n_qf = len(qs_fresh)
            st.session_state[chat_key] = {
                "step": 0,
                "analyzed_jd": cur_jd,
                "scr_res": s_res,
                "iv_doc": iv_d,
                "qs": qs_fresh,
                "answers": [],
                "evals": [],
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            f"Xin chào **{chosen_cand['full_name']}**! Tôi là **Technical Interviewer Agent** cho vị trí **{cur_jd.get('title', '')}**.\n\n"
                            f"Buổi phỏng vấn mới gồm **{n_qf} câu hỏi kỹ thuật** cá nhân hóa theo CV của bạn. Bắt đầu nhé!\n\n"
                            f"**Câu 1/{n_qf} ({qs_fresh[0]['category']} — `{qs_fresh[0]['target_competency']}`):**\n{qs_fresh[0]['question']}"
                        ),
                    }
                ],
            }
            st.rerun()

        if chat_key not in st.session_state:
            with st.spinner(f"🤖 Đang chuẩn bị bộ {run_num_q} câu hỏi cá nhân hóa..."):
                scr_res = scr_lookup.get(chosen_cand["cv_id"]) or crew._screen_single_cv(
                    chosen_cand, cur_jd, crew.cv_screener_agents[0], "SECTION 3"
                )
                iv_doc = iv_lookup.get(chosen_cand["cv_id"]) or crew.conduct_technical_interview(
                    chosen_cand, scr_res, cur_jd, num_questions=run_num_q
                )
                qs = iv_doc.get("qa_transcript", [])

            init_msgs, init_ans, init_evals, init_step = build_chat_messages_from_iv_doc(
                cand_name=chosen_cand["full_name"],
                analyzed_jd=cur_jd,
                scr_res=scr_res,
                iv_doc=iv_doc,
                cv_w=cv_weight,
                iv_w=interview_weight,
            )
            st.session_state[chat_key] = {
                "step": init_step,
                "analyzed_jd": cur_jd,
                "scr_res": scr_res,
                "iv_doc": iv_doc,
                "qs": qs,
                "answers": init_ans,
                "evals": init_evals,
                "messages": init_msgs,
            }

        cs = st.session_state[chat_key]
        qs = cs["qs"]
        total_q = max(1, len(qs))

        for m in cs["messages"]:
            with st.chat_message(m["role"], avatar="🤖" if m["role"] == "assistant" else "🧑‍💻"):
                st.markdown(m["content"])

        if cs["step"] < len(qs):
            quick_ans = None
            # Hidden by default! Only shown inside a subtle popover if user explicitly enables QA mode in Settings
            if enable_qa_quick_fill:
                with st.popover("⋯", help="Công cụ kiểm thử nhanh (QA)"):
                    if st.button("Câu trả lời mẫu tốt", key=f"good_{chat_key}_{cs['step']}", use_container_width=True):
                        quick_ans = qs[cs["step"]].get("candidate_answer", "")
                    if st.button("Mô phỏng theo CV", key=f"sim_{chat_key}_{cs['step']}", use_container_width=True):
                        with st.spinner("Đang tạo câu trả lời sát CV..."):
                            quick_ans = crew.generate_simulated_candidate_answer(
                                chosen_cand, cs["scr_res"], qs[cs["step"]], cs["analyzed_jd"]
                            )
                    if st.button("Câu trả lời yếu / ngắn", key=f"weak_{chat_key}_{cs['step']}", use_container_width=True):
                        quick_ans = "Em chỉ mới nghe tên công nghệ này, chưa từng làm thực tế nên không rõ cách xử lý."

            typed = st.chat_input("Nhập câu trả lời kỹ thuật của ứng viên và nhấn Enter...")
            ans = typed or quick_ans

            if ans:
                idx = cs["step"]
                cs["messages"].append({"role": "user", "content": ans})
                cs["answers"].append(ans)

                # Immediate visual echo before evaluation API call
                with st.chat_message("user", avatar="🧑‍💻"):
                    st.markdown(ans)

                t_grade = time.perf_counter()
                with st.spinner(f"🧠 Đang chấm sâu câu {idx + 1}/{total_q}..."):
                    ev = crew.evaluate_interview_answer(qs[idx], ans, cs["analyzed_jd"], cs["scr_res"])
                grade_sec = round(time.perf_counter() - t_grade, 2)
                cs["evals"].append(ev)
                cs["step"] += 1

                rb = ev["rubric"]
                eval_txt = (
                    f"📝 **Chấm câu {idx + 1}/{total_q} (`{ev['evaluation_source']}` — {grade_sec}s):** **{ev['score_0_100']}/100**\n"
                    f"- Chính xác `{rb['technical_accuracy_40']}/40` • Chiều sâu `{rb['depth_and_metrics_30']}/30` • Kiến trúc `{rb['architecture_clarity_30']}/30`\n"
                    f"- **Điểm tốt:** {ev['strengths_vi']}\n"
                    f"- **Cần bổ sung:** {ev['improvements_vi']}\n"
                    f"- **Nhận xét:** {ev['feedback_vi']}"
                )

                updated_qa = []
                for i, q_orig in enumerate(qs):
                    if i < len(cs["evals"]):
                        e_i = cs["evals"][i]
                        updated_qa.append(
                            {
                                **q_orig,
                                "candidate_answer": cs["answers"][i],
                                "answer_score_100": e_i["score_0_100"],
                                "answer_rubric": e_i["rubric"],
                                "strengths_vi": e_i["strengths_vi"],
                                "improvements_vi": e_i["improvements_vi"],
                                "feedback_vi": e_i["feedback_vi"],
                                "evaluation_source": e_i["evaluation_source"],
                            }
                        )
                    else:
                        updated_qa.append(q_orig)

                avg_now = round(sum(e["score_0_100"] for e in cs["evals"]) / len(cs["evals"]), 2)
                updated_iv = {
                    **cs["iv_doc"],
                    "num_questions": len(updated_qa),
                    "interactive_completed": True,
                    "auto_interview_completed": False,
                    "interview_mode_label": "Phỏng vấn trực tiếp (Trang 2)",
                    "interview_source_tag": "live_human",
                    "interview_score": avg_now,
                    "qa_transcript": updated_qa,
                }
                active_run["interviews"][chosen_cand["cv_id"]] = updated_iv
                if cs["step"] < len(qs):
                    active_run["ranking_output"] = crew.update_ranking_scores_fast(active_run)
                else:
                    active_run["ranking_output"] = crew.rank_and_audit_candidates(
                        cs["analyzed_jd"],
                        active_run["parallel_screening"]["results"],
                        active_run["interviews"],
                        hr_overrides=active_run.get("hr_overrides"),
                        skip_llm_synthesis=True,
                    )
                st.session_state["wf_out"] = mongo_state.save_pipeline_run(active_run)
                if cs["step"] >= len(qs):
                    try:
                        export_research_and_db_files(verified_reports, mongo_state)
                    except Exception:
                        pass

                if cs["step"] < len(qs):
                    nxt = qs[cs["step"]]
                    reply = (
                        f"{eval_txt}\n\n---\n"
                        f"**Câu {cs['step'] + 1}/{total_q} ({nxt['category']} — `{nxt['target_competency']}`):**\n{nxt['question']}"
                    )
                else:
                    comp = round(cv_weight * cs["scr_res"]["screening_score"] + interview_weight * avg_now, 2)
                    reply = (
                        f"{eval_txt}\n\n---\n🎉 **HOÀN TẤT BUỔI PHỎNG VẤN!**\n"
                        f"- **Điểm CV:** `{cs['scr_res']['screening_score']}/100` | "
                        f"**Điểm PV thật ({total_q} câu):** `{avg_now}/100` | "
                        f"**Điểm Tổng (`{cv_pct}/{iv_pct}`):** **`{comp}/100`**\n"
                        f"- ✅ Đã lưu trọn bộ lịch sử hỏi-đáp & điểm vào hồ sơ ứng viên bên **Trang 1**."
                    )

                cs["messages"].append({"role": "assistant", "content": reply})
                st.rerun()
        else:
            avg_iv = round(sum(e["score_0_100"] for e in cs["evals"]) / max(len(cs["evals"]), 1), 2)
            st.success(f"Đã hoàn tất phỏng vấn **{chosen_cand['full_name']}** ({total_q} câu) — Điểm TB: **{avg_iv}/100** (Đã đồng bộ về Trang 1).")

    # =========================================================================
    # PAGE 3: HR POLICY RAG & MULTI-FORMAT PII REDACTION CHECKER
    # =========================================================================
    else:
        st.markdown(
            """
            <div class="hero-box">
                <h2>🛡️ Quy chế Tuyển dụng (HR Policy RAG) & Kiểm thử Ẩn danh PII</h2>
                <p>Chứng minh cơ chế Fairness-by-Design: trích xuất sạch PDF/DOCX/TXT (kể cả CV TopCV nhiều cột) và ẩn danh PII trước khi AI chấm điểm.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sample_dir = PROJECT_ROOT / "data" / "sample_pdfs"
        cvs500_dir = PROJECT_ROOT / "data" / "cvs_500"
        sample_files = (sorted(sample_dir.glob("*.pdf")) if sample_dir.exists() else []) + (
            sorted(cvs500_dir.glob("*.pdf"))[:25] if cvs500_dir.exists() else []
        )
        sample_map = {f"{p.parent.name}/{p.name}": p for p in sample_files}

        p1, p2 = st.columns(2)
        up_p = p1.file_uploader("Tải 1 file CV (.pdf/.docx/.txt) để kiểm tra:", type=["pdf", "docx", "txt"], key="p3_file")
        sel_p = p2.selectbox("Hoặc chọn nhanh từ thư mục CV:", list(sample_map.keys()) if sample_map else ["(Trống)"])

        raw_t = ""
        p_diag: Dict[str, Any] = {}
        name_hint = ""
        if up_p:
            raw_t, p_diag = pdf_parser.extract_text_from_file(up_p.name, up_p.getvalue())
            name_hint = clean_display_name(up_p.name)
        elif sample_map and sel_p in sample_map:
            fp = sample_map[sel_p]
            raw_t, p_diag = pdf_parser.extract_text_from_file(fp.name, fp)
            name_hint = clean_display_name(fp.name)

        if raw_t:
            red_t, stats_p3 = pdf_parser.redact_pii_with_stats(
                raw_t,
                enabled=enable_pii_redaction,
                redact_fields=pii_redact_fields,
                candidate_name_hint=name_hint,
            )
            st.caption(
                f"Backend: `{p_diag.get('backend_used', '')}` • Độ dài: `{p_diag.get('char_count', 0):,} ký tự` (`{p_diag.get('parse_status', '')}`) • "
                f"Đã che **{stats_p3.get('total', 0)}** mục PII "
                f"(Email: `{stats_p3['Email']}`, SĐT: `{stats_p3['SĐT']}`, Giới tính: `{stats_p3['Giới tính']}`, Tuổi: `{stats_p3['Tuổi']}`, Tên: `{stats_p3['Tên riêng']}`)"
            )
            c1, c2 = st.columns(2)
            c1.markdown("**📄 Văn bản gốc:**")
            c1.text_area("p3_raw", value=raw_t, height=340, label_visibility="collapsed")
            c2.markdown("**🛡️ Sau ẩn danh PII:**")
            c2.text_area("p3_red", value=red_t, height=340, label_visibility="collapsed")

        st.divider()
        st.markdown("### Kho Quy chế Tuyển dụng (HR Policy RAG)")
        q_rag = st.text_input("Truy vấn thử RAG:", value="Quy tắc chấm điểm sàng lọc CV và chống thiên vị")
        for ch in policy_rag.retrieve(q_rag, top_k=2):
            with st.expander(f"📌 {ch['title']} (BM25: {ch['relevance_score']})", expanded=True):
                st.markdown(ch["content"])


if __name__ == "__main__":
    main()
