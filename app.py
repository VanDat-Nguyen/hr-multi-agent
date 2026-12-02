"""
TalentFlow AI — Hierarchical Multi-Agent HR Automation Web App.
Clean, streamlined Streamlit UI for live defense demos on low-spec laptops (i5-8250U / 8GB RAM):
- Dual Real-AI Brain: Remote Qwen2.5-7B (70%) + Local CPU Transfer Learning MiniLM (30%)
- Full logging to terminal & `logs/app.log`
- Session Persistence (`pipeline_runs`) + Incremental CV Run + 3-Section Page 1 + Live Chat Interview (Page 2)

Run:
    streamlit run app.py
"""

import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.crew_pipeline import HierarchicalRecruitmentCrew
from src.config import get_settings, normalize_chat_completions_url, test_llm_connection
from src.database.mongo_state import SharedMongoState
from src.evaluation.evaluate_pipeline import load_verified_reports
from src.logger import get_logger, read_recent_logs
from src.models.transfer_matcher_inference import MiniLMTransferMatcher
from src.parsers.cv_docling_parser import CVDoclingParser
from src.rag.policy_rag import HRPolicyRAG

logger = get_logger("App")

st.set_page_config(
    page_title="TalentFlow AI — Tuyển dụng Đa tác tử",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1220px; }
        .hero-box {
            background: linear-gradient(135deg, #1e293b 0%, #312e81 60%, #4338ca 100%);
            color: #fff; padding: 1.2rem 1.6rem; border-radius: 12px; margin-bottom: 1rem;
        }
        .hero-box h2 { margin: 0; color: #fff; font-size: 1.5rem; }
        .hero-box p { margin: 0.35rem 0 0 0; color: #e0e7ff; font-size: 0.92rem; }
        .pill-ok {
            display: inline-block; background: #eef2ff; color: #3730a3;
            font-size: 0.78rem; padding: 0.16rem 0.5rem; border-radius: 6px; margin: 0.12rem 0.2rem 0.12rem 0;
        }
        .pill-gap {
            display: inline-block; background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa;
            font-size: 0.78rem; padding: 0.16rem 0.5rem; border-radius: 6px; margin: 0.12rem 0.2rem 0.12rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

SKILL_BANK = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "PHP", "Ruby", "Swift", "Kotlin",
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Oracle", "Redis", "NoSQL",
    "React", "Angular", "Vue", "Next.js", "Node.js", "HTML", "CSS", "TailwindCSS",
    "Django", "Flask", "FastAPI", "Spring Boot", "REST API", "GraphQL", "Microservices",
    "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Terraform", "CI/CD", "Jenkins", "Git", "Linux",
    "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "NLP", "LLM", "RAG", "LangChain",
    "Pandas", "NumPy", "Spark", "Hadoop", "Kafka", "Tableau", "Power BI",
    "Networking", "Security", "Agile", "Scrum", "Testing", "Selenium", "Pytest", "JIRA",
]


def extract_skills(text: str) -> List[str]:
    tl = (text or "").lower()
    return [
        sk for sk in SKILL_BANK
        if re.search(r"(?<![a-z0-9])" + re.escape(sk.lower()) + r"(?![a-z0-9])", tl)
    ]


def extract_years(text: str) -> int:
    m = re.findall(r"\b([1-9]|1[0-5])\+?\s*(?:years?|yrs?|năm)\b", (text or "").lower())
    return min(15, max(int(x) for x in m)) if m else 3


def redact_all_pii(raw_txt: str, parser: CVDoclingParser) -> str:
    redacted = parser.redact_demographic_pii(raw_txt)
    redacted = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL_REDACTED]", redacted)
    redacted = re.sub(
        r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3}[-.\s]?\d{3,4}\b",
        "[PHONE_REDACTED]",
        redacted,
    )
    return redacted


def parse_cv_file(file_name: str, raw_bytes: bytes, parser: CVDoclingParser, idx: int) -> Dict[str, Any]:
    raw_txt = (
        parser.extract_text_from_pdf(raw_bytes)
        if file_name.lower().endswith(".pdf")
        else raw_bytes.decode("utf-8", errors="ignore")
    )
    skills = extract_skills(raw_txt)
    exp_years = extract_years(raw_txt)
    redacted = redact_all_pii(raw_txt, parser)
    logger.info("[Parser] Parsed `%s` -> %d chars, %d skills, ~%d yrs exp", file_name, len(raw_txt), len(skills), exp_years)

    return {
        "cv_id": f"CV-{idx:03d}",
        "full_name": Path(file_name).stem.replace("_", " ").title(),
        "pdf_filename": file_name,
        "gender": "Redacted",
        "age": 0,
        "age_group": "unknown",
        "primary_domain": "Software Engineering",
        "experience_years": exp_years,
        "skills": skills if skills else ["Git", "SQL", "Python"],
        "project_impact_tier": "High" if len(raw_txt) > 2200 else ("Medium" if len(raw_txt) > 900 else "Basic"),
        "communication_clarity": 0.80,
        "system_design_depth": "Strong" if exp_years >= 4 else "Moderate",
        "raw_text": raw_txt[:15000],
        "bias_redacted_text": redacted[:15000],
    }


def build_jd_from_text(title: str, raw_text: str) -> Dict[str, Any]:
    skills = extract_skills(title + "\n" + raw_text)
    for fb in ["Python", "SQL", "Git", "REST API", "Docker"]:
        if len(skills) < 4 and fb not in skills:
            skills.append(fb)
    min_exp = min(6, max(1, extract_years(raw_text)))
    return {
        "jd_id": f"JD-CUSTOM-{int(time.time()) % 10000}",
        "title": title.strip() or "Software Engineer",
        "domain": "Software Engineering",
        "level": "Senior" if min_exp >= 5 else ("Mid-Level" if min_exp >= 3 else "Junior"),
        "min_experience_years": min_exp,
        "must_have_skills": skills[:6],
        "nice_to_have_skills": skills[6:10] if len(skills) > 6 else skills[-3:],
        "interview_focus_topics": [
            f"Kinh nghiệm thực chiến với {', '.join(skills[:2])}",
            "Thiết kế hệ thống, tối ưu hiệu năng và xử lý sự cố Production",
            "Kiểm thử tự động và đánh đổi kiến trúc",
        ],
        "raw_text": raw_text,
    }


def export_markdown_report(jd: Dict[str, Any], rank_out: Dict[str, Any]) -> str:
    lines = [
        f"# BÁO CÁO TUYỂN DỤNG TỰ ĐỘNG — {jd.get('title', 'Software Engineer')}",
        f"- **Tổng CV:** {rank_out['total_candidates']} | **Đạt vòng CV:** {rank_out['shortlisted_count']}",
        f"- **Tổng hợp Ranker:** {rank_out.get('executive_summary_vi', '')}",
        "",
        "| Hạng | Ứng viên | Transfer ML (30%) | Qwen (70%) | Điểm CV | Điểm PV | Điểm Tổng | Kết quả |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rank_out["ranked_candidates"]:
        tm = f"{r['transfer_ml_score']}" if r.get("transfer_ml_score") is not None else "—"
        llm = f"{r['llm_score']}" if r.get("llm_score") is not None else "—"
        st_vn = "ĐẠT" if r["passed_screening"] else "TRƯỢT"
        lines.append(
            f"| #{r['ai_rank']} | {r['full_name']} ({r['cv_id']}) | {tm} | {llm} | "
            f"{r['screening_score']} | {r['interview_score']} | **{r['final_composite_score']}** | {st_vn} |"
        )
    return "\n".join(lines)


@st.cache_data
def load_preset_data():
    jds_p = PROJECT_ROOT / "data" / "jds" / "software_jds_50.json"
    cvs_p = PROJECT_ROOT / "data" / "cvs" / "technical_cvs_500.json"
    jds = json.loads(jds_p.read_text(encoding="utf-8")) if jds_p.exists() else []
    cvs = json.loads(cvs_p.read_text(encoding="utf-8")) if cvs_p.exists() else []
    return jds, cvs, load_verified_reports()


@st.cache_resource(show_spinner="Đang nạp Transfer Learning MiniLM-L6-v2 lên CPU...")
def load_transfer_matcher() -> MiniLMTransferMatcher:
    return MiniLMTransferMatcher()


@st.cache_resource
def load_mongo_state(mongo_uri: str) -> SharedMongoState:
    # Safe call compatible with empty MONGODB_URI (uses local JSON automatically)
    return SharedMongoState(mongo_uri=mongo_uri)


def _fmt(val: Optional[float]) -> str:
    return f"{val:.1f}" if val is not None else "—"


def render_offline_warning(use_live_llm: bool, api_key: str, last_err: Optional[str] = None) -> None:
    if not use_live_llm or not api_key.strip():
        st.warning(
            "⚠️ **Đang chạy ở chế độ OFFLINE / FALLBACK** (chưa bật hoặc thiếu `QWEN_API_KEY`). "
            "Hệ thống hiện chỉ chấm bằng Transfer MiniLM CPU + luật nội bộ, chưa gọi `Qwen2.5-7B`. "
            "Hãy kiểm tra file `.env` hoặc mở **⚙️ Cài đặt kết nối nâng cao** ở Sidebar.",
            icon="⚠️",
        )
    elif last_err:
        st.warning(
            f"⚠️ **Lời gọi Qwen API gần nhất gặp lỗi và đã rơi về Fallback:** `{last_err}` — "
            "Mở **📄 Xem Log hệ thống (50 dòng mới nhất)** ở Sidebar để xem chi tiết HTTP/traceback.",
            icon="⚠️",
        )


def main() -> None:
    settings = get_settings()
    preset_jds, preset_cvs, verified_reports = load_preset_data()
    transfer_matcher = load_transfer_matcher()
    policy_rag = HRPolicyRAG()
    pdf_parser = CVDoclingParser()

    # =========================================================================
    # SIDEBAR: CLEAN NAVIGATION, 2 STATUS LIGHTS, 1 TEST BUTTON, COLLAPSED SETTINGS & LOGS
    # =========================================================================
    with st.sidebar:
        st.markdown("## 💼 TalentFlow AI")
        st.caption("Tuyển dụng Đa tác tử • Qwen2.5-7B + MiniLM CPU")
        page = st.radio(
            "Trang:",
            [
                "🏠 Tuyển dụng Tự động",
                "💬 Phòng Phỏng vấn AI",
                "🛡️ Chính sách HR & Ẩn danh",
                "📊 Báo cáo Thực nghiệm & DB",
            ],
            label_visibility="collapsed",
        )
        st.divider()

        # Collapsed Advanced Settings (auto-populated from .env)
        with st.expander("⚙️ Cài đặt kết nối nâng cao", expanded=False):
            use_live_llm = st.toggle("Bật Live Qwen2.5-7B API", value=settings.has_live_llm_config)
            api_base = st.text_input("QWEN_API_BASE:", value=settings.qwen_api_base)
            model_name = st.text_input("QWEN_MODEL:", value=settings.qwen_model)
            api_key = st.text_input("QWEN_API_KEY:", value=settings.qwen_api_key, type="password")
            mongo_uri = st.text_input("MONGODB_URI (để trống = JSON local):", value=settings.mongodb_uri, type="password")
            pass_threshold = st.slider("Ngưỡng điểm Đạt vòng CV:", min_value=50, max_value=80, value=65, step=1)

        mongo_state = load_mongo_state(mongo_uri)
        db_stats = mongo_state.get_summary_stats()
        llm_active = bool(use_live_llm and api_key.strip())
        n_saved = db_stats["collection_counts"].get("pipeline_runs", 0)

        # 2 Compact Status Lights
        st.markdown(f"{'🟢' if llm_active else '🟡'} **LLM:** `{model_name if llm_active else 'Offline / Fallback'}`")
        st.markdown(
            f"{'🟢' if db_stats['using_live_mongo'] else '🔵'} **Lưu trữ:** "
            f"`{db_stats['backend_mode']}` ({n_saved} phiên)"
        )
        tm_ok = transfer_matcher.available
        st.caption(f"🧬 Transfer ML (CPU): `{'MiniLM Sẵn sàng' if tm_ok else 'Lỗi nạp'}`")

        # Single Connection Check Button
        if st.button("🔌 Kiểm tra kết nối", use_container_width=True):
            if llm_active:
                with st.spinner("Đang ping Qwen API..."):
                    ok_l, msg_l = test_llm_connection(api_base, api_key, model_name)
                (st.success if ok_l else st.error)(f"LLM: {msg_l}")
            else:
                st.warning("LLM đang ở chế độ Offline (chưa có QWEN_API_KEY).")
            ok_d, msg_d = mongo_state.test_connection()
            (st.success if ok_d else st.warning)(f"DB: {msg_d}")

        st.divider()
        with st.expander("📄 Xem Log hệ thống (50 dòng mới nhất)", expanded=False):
            if st.button("🔄 Tải lại log", use_container_width=True):
                st.rerun()
            st.code(read_recent_logs(50), language="log")

    crew = HierarchicalRecruitmentCrew(
        mongo_state=mongo_state,
        policy_rag=policy_rag,
        cv_parser=pdf_parser,
        transfer_matcher=transfer_matcher,
        use_live_llm=use_live_llm,
        api_key=api_key,
        api_base=normalize_chat_completions_url(api_base),
        model_name=model_name,
        llm_weight=0.70,
        transfer_weight=0.30,
        pass_threshold=float(pass_threshold),
    )

    # =========================================================================
    # PAGE 1: 3 CLEAR SECTIONS TOP-TO-BOTTOM
    # =========================================================================
    if page == "🏠 Tuyển dụng Tự động":
        st.markdown(
            """
            <div class="hero-box">
                <h2>💼 TalentFlow AI — Tự động hóa Tuyển dụng Đa tác tử</h2>
                <p>Luồng 5 Agent phân cấp: <b>JD_Analyzer (RAG)</b> → <b>Parser & Ẩn danh PII</b> → <b>3× CV_Screener (70% Qwen2.5-7B + 30% MiniLM CPU)</b> → <b>Interviewer & Judge</b> → <b>Ranker & EEOC Audit</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_out = st.session_state.get("wf_out")
        last_err = active_out.get("execution_metrics", {}).get("last_llm_error") if active_out else None
        render_offline_warning(use_live_llm, api_key, last_err)

        # ---------------------------------------------------------------------
        # KHU VỰC 1: CHỌN/TẢI JD & CV (+ MỞ PHIÊN ĐÃ LƯU & CHẠY BỔ SUNG)
        # ---------------------------------------------------------------------
        st.markdown("### 1️⃣ Chọn JD & Hồ sơ CV (Hoặc mở nhanh phiên đã lưu)")

        saved_runs = mongo_state.list_pipeline_runs(limit=30)
        if saved_runs:
            run_map = {}
            for r in saved_runs:
                n_c = r.get("ranking_output", {}).get("total_candidates", len(r.get("candidate_pool", [])))
                n_p = r.get("ranking_output", {}).get("shortlisted_count", 0)
                ts = str(r.get("updated_at") or r.get("created_at") or "")[:16].replace("T", " ")
                run_map[f"📂 {r['run_id']} | {r.get('jd_title', 'JD')} | {n_c} CV ({n_p} Đạt) | {r.get('llm_model', '')} | {ts}"] = r["run_id"]
            c_sel, c_load, c_del = st.columns([3.8, 1.0, 0.7])
            picked_run = c_sel.selectbox("Phiên đã lưu:", list(run_map.keys()), label_visibility="collapsed")
            if c_load.button("📥 Mở phiên", use_container_width=True):
                doc = mongo_state.get_pipeline_run(run_map[picked_run])
                if doc:
                    st.session_state["wf_out"] = doc
                    st.session_state["wf_jd"] = doc["jd_analysis"]
                    st.session_state["wf_pool"] = doc["candidate_pool"]
                    st.rerun()
            if c_del.button("🗑️ Xóa", use_container_width=True):
                rid = run_map[picked_run]
                mongo_state.delete_pipeline_run(rid)
                if st.session_state.get("wf_out", {}).get("run_id") == rid:
                    st.session_state.pop("wf_out", None)
                st.rerun()

        with st.expander("📝 Khởi tạo đợt tuyển dụng mới (Chọn JD & Nạp CV)", expanded=(active_out is None)):
            col_jd, col_cv = st.columns(2, gap="large")
            with col_jd:
                jd_mode = st.radio("Nguồn JD:", ["Chọn từ 50 JD thực tế", "Tải file (.pdf/.txt)", "Dán nội dung JD"], horizontal=True)
                active_jd = preset_jds[0] if preset_jds else build_jd_from_text("Software Engineer", "Python SQL Docker")
                if jd_mode == "Chọn từ 50 JD thực tế" and preset_jds:
                    jd_opts = {f"{j['jd_id']} — {j['title']}": j for j in preset_jds}
                    active_jd = jd_opts[st.selectbox("Vị trí tuyển dụng:", list(jd_opts.keys()))]
                    st.caption(f"KN >= {active_jd.get('min_experience_years', 2)} năm • Kỹ năng: {', '.join(active_jd.get('must_have_skills', []))}")
                elif jd_mode == "Tải file (.pdf/.txt)":
                    up_jd = st.file_uploader("Chọn file JD:", type=["pdf", "txt"], key="up_jd")
                    if up_jd:
                        jtxt = pdf_parser.extract_text_from_pdf(up_jd.read()) if up_jd.name.lower().endswith(".pdf") else up_jd.read().decode("utf-8", errors="ignore")
                        active_jd = build_jd_from_text(Path(up_jd.name).stem, jtxt)
                        st.success(f"Đã đọc `{up_jd.name}` ({len(active_jd['must_have_skills'])} kỹ năng).")
                else:
                    j_title = st.text_input("Tên vị trí:", value="Senior Backend Engineer (Python / FastAPI)")
                    j_body = st.text_area(
                        "Mô tả công việc:",
                        value="Seeking a Backend Engineer with 3+ years in Python, FastAPI, PostgreSQL, Docker, AWS, REST APIs. Redis/Kubernetes is a plus.",
                        height=110,
                    )
                    active_jd = build_jd_from_text(j_title, j_body)

            with col_cv:
                cv_mode = st.radio("Nguồn CV:", ["Tải lên từ máy (.pdf/.txt)", "Nạp nhanh từ kho 500 PDF thật"], horizontal=True)
                up_cvs = None
                n_quick = 5
                if cv_mode.startswith("Tải lên"):
                    up_cvs = st.file_uploader("Chọn 1 hoặc nhiều CV:", type=["pdf", "txt"], accept_multiple_files=True, key="up_cvs")
                else:
                    n_quick = st.slider("Số lượng CV PDF mẫu:", min_value=3, max_value=12, value=5)
                gen_all_iv = st.checkbox("Sinh sẵn 4 câu hỏi PV cho toàn bộ ứng viên", value=True)

            if st.button("🚀 Bắt đầu Tuyển dụng Tự động", type="primary", use_container_width=True):
                pool: List[Dict[str, Any]] = []
                with st.status("🤖 Đang chạy quy trình 5 Agent phân cấp...", expanded=True) as box:
                    t_p = time.perf_counter()
                    if cv_mode.startswith("Tải lên") and up_cvs:
                        for i, uf in enumerate(up_cvs, start=1):
                            pool.append(parse_cv_file(uf.name, uf.read(), pdf_parser, i))
                    else:
                        pdf_dir = PROJECT_ROOT / "data" / "cvs" / "data" / "cvs_500"
                        pdfs = sorted(pdf_dir.glob("*.pdf"))[:n_quick] if pdf_dir.exists() else []
                        if pdfs:
                            for i, pf in enumerate(pdfs, start=1):
                                pool.append(parse_cv_file(pf.name, pf.read_bytes(), pdf_parser, i))
                        else:
                            pool = preset_cvs[:n_quick]
                    p_sec = time.perf_counter() - t_p

                    def on_step(s: Dict[str, Any]) -> None:
                        ic = "✅" if s["status"] == "OK" else "⚠️"
                        st.write(f"{ic} **{s['phase']}** (`{s['duration_sec']}s`) — `{s['engine_source']}` — {s['details']}")

                    res = crew.run_hierarchical_pipeline(
                        jd=active_jd,
                        cvs=pool,
                        interview_mode="all" if gen_all_iv else "top_or_passed",
                        parser_duration_sec=p_sec,
                        progress_callback=on_step,
                    )
                    st.session_state["wf_out"] = res
                    st.session_state["wf_jd"] = res["jd_analysis"]
                    st.session_state["wf_pool"] = res["candidate_pool"]
                    box.update(label=f"✅ Hoàn tất `{res['run_id']}` ({res['execution_metrics']['total_pipeline_sec']}s)", state="complete")
                st.rerun()

        # Incremental Run (add 1-2 new CVs without re-scoring existing CVs)
        if active_out:
            with st.expander("➕ Thêm 1–2 CV mới chạy bổ sung (Không chấm lại CV cũ)", expanded=False):
                ic1, ic2 = st.columns(2)
                inc_up = ic1.file_uploader("Tải thêm CV mới (.pdf/.txt):", type=["pdf", "txt"], accept_multiple_files=True, key="inc_up")
                pdf_dir = PROJECT_ROOT / "data" / "cvs" / "data" / "cvs_500"
                used_fnames = {c.get("pdf_filename") for c in active_out.get("candidate_pool", [])}
                extra_pdfs = [p.name for p in sorted(pdf_dir.glob("*.pdf")) if p.name not in used_fnames][:30] if pdf_dir.exists() else []
                inc_pick = ic2.multiselect("Hoặc chọn nhanh PDF chưa có trong phiên:", extra_pdfs, max_selections=2)

                if st.button("⚡ Chạy bổ sung CHỈ cho CV mới", type="primary", use_container_width=True):
                    if not inc_up and not inc_pick:
                        st.warning("Vui lòng chọn ít nhất 1 file CV mới.")
                    else:
                        new_cvs: List[Dict[str, Any]] = []
                        with st.status("⚡ Đang chấm bổ sung CV mới...", expanded=True) as ibox:
                            tp = time.perf_counter()
                            idx_start = len(active_out.get("candidate_pool", [])) + 1
                            for uf in (inc_up or []):
                                new_cvs.append(parse_cv_file(uf.name, uf.read(), pdf_parser, idx_start))
                                idx_start += 1
                            for pname in inc_pick:
                                pf = pdf_dir / pname
                                if pf.exists():
                                    new_cvs.append(parse_cv_file(pf.name, pf.read_bytes(), pdf_parser, idx_start))
                                    idx_start += 1
                            pdur = time.perf_counter() - tp

                            def on_inc(s: Dict[str, Any]) -> None:
                                st.write(f"✅ **{s['phase']}** (`{s['duration_sec']}s`) — `{s['engine_source']}` — {s['details']}")

                            upd = crew.add_candidates_incremental(
                                existing_run=active_out,
                                new_cvs=new_cvs,
                                interview_new_candidates=True,
                                parser_duration_sec=pdur,
                                progress_callback=on_inc,
                            )
                            st.session_state["wf_out"] = upd
                            st.session_state["wf_jd"] = upd["jd_analysis"]
                            st.session_state["wf_pool"] = upd["candidate_pool"]
                            ibox.update(label=f"✅ Đã thêm {len(new_cvs)} CV mới & xếp hạng lại!", state="complete")
                        st.rerun()

        # ---------------------------------------------------------------------
        # KHU VỰC 2: BẢNG XẾP HẠNG GỌN NHẸ
        # ---------------------------------------------------------------------
        if active_out:
            out = st.session_state["wf_out"]
            cur_jd = out["jd_analysis"]
            rank_out = out["ranking_output"]
            scr_list = out["parallel_screening"]["results"]
            scr_map = {r["cv_id"]: r for r in scr_list}
            iv_map = out.get("interviews", {})
            pool_map = {c["cv_id"]: c for c in out.get("candidate_pool", [])}
            ranked_cands = rank_out["ranked_candidates"]
            exec_m = out.get("execution_metrics", {})

            st.divider()
            st.markdown(f"### 2️⃣ Bảng Xếp hạng Ứng viên — `{cur_jd.get('title', '')}`")
            st.caption(
                f"Phiên: `{out['run_id']}` • Chế độ: `{out.get('llm_mode', '')}` • "
                f"Ngưỡng Đạt vòng CV: `{cur_jd.get('pass_threshold', 65)}/100`"
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tổng CV", f"{rank_out['total_candidates']} hồ sơ")
            k2.metric("Đạt vòng CV", f"{rank_out['shortlisted_count']} ứng viên")
            k3.metric("Thời gian chạy", f"{exec_m.get('total_pipeline_sec', 0)} giây")
            k4.metric("Song song", f"{out['parallel_screening']['parallel_workers']} CV_Screeners")

            # Clean, scannable main ranking table
            main_rows = []
            for r in ranked_cands:
                nm = f"🆕 {r['full_name']}" if r.get("is_incremental_addition") else r["full_name"]
                iv_label = f"{r['interview_score']} (PV thật)" if r.get("interactive_interview_done") else f"{r['interview_score']} (Dự kiến)"
                main_rows.append(
                    {
                        "Hạng": f"#{r['ai_rank']}",
                        "Ứng viên": f"{nm} ({r['cv_id']})",
                        "Điểm CV": r["screening_score"],
                        "Điểm Phỏng vấn": iv_label,
                        "Điểm Tổng": r["final_composite_score"],
                        "Kết quả": "✅ ĐẠT" if r["passed_screening"] else "❌ TRƯỢT",
                        "Lý do Đạt / Trượt": r.get("pass_fail_reason_vi", ""),
                    }
                )
            st.dataframe(pd.DataFrame(main_rows), use_container_width=True, hide_index=True)

            # Secondary details tucked cleanly into 2 compact expanders
            with st.expander("📊 Xem chi tiết điểm thành phần (Transfer ML 30% vs Qwen 70%), Tổng hợp Ranker & EEOC Audit", expanded=False):
                det_rows = [
                    {
                        "Hạng": r["ai_rank"],
                        "Mã CV": r["cv_id"],
                        "Hồ sơ": r["full_name"],
                        "Khuyến nghị": r.get("ranker_tier", "-"),
                        "MiniLM CPU (30%)": r.get("transfer_ml_score"),
                        "Qwen2.5-7B (70%)": r.get("llm_score"),
                        "Điểm CV": r["screening_score"],
                        "Điểm PV": r["interview_score"],
                        "Điểm Tổng": r["final_composite_score"],
                        "Tác tử": r["screener_agent"],
                        "Nguồn": r.get("scoring_source", ""),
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
                    file_name=f"shortlist_{cur_jd['jd_id']}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                d2.download_button(
                    "⬇️ Tải Báo cáo Markdown",
                    data=export_markdown_report(cur_jd, rank_out).encode("utf-8"),
                    file_name=f"report_{cur_jd['jd_id']}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

            trace_rows = out.get("pipeline_trace", [])
            with st.expander(f"📋 Xem nhật ký tiến trình Pipeline ({len(trace_rows)} bước)", expanded=False):
                st.caption(f"JD_Analyzer ({cur_jd.get('analysis_source', '')}): {cur_jd.get('llm_analysis_note', '')}")
                if trace_rows:
                    st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)

            # -----------------------------------------------------------------
            # KHU VỰC 3: HỒ SƠ CHI TIẾT 1 ỨNG VIÊN (3 TAB RÕ RÀNG)
            # -----------------------------------------------------------------
            st.divider()
            st.markdown("### 3️⃣ Hồ sơ Chi tiết 1 Ứng viên")
            cand_opts = {
                f"#{r['ai_rank']} | {r['full_name']} ({r['cv_id']}) — Tổng: {r['final_composite_score']}/100 ({'✅ ĐẠT' if r['passed_screening'] else '❌ TRƯỢT'})": r["cv_id"]
                for r in ranked_cands
            }
            insp_id = cand_opts[st.selectbox("Chọn ứng viên để xem chi tiết:", list(cand_opts.keys()))]
            insp_rank = next(r for r in ranked_cands if r["cv_id"] == insp_id)
            insp_scr = scr_map.get(insp_id, {})
            insp_cv = pool_map.get(insp_id, {})
            insp_iv = iv_map.get(insp_id)

            t_cv, t_score, t_iv = st.tabs(
                [
                    "📄 1. Nội dung CV đầy đủ",
                    "📊 2. Chi tiết điểm & Lý do AI chấm",
                    "💬 3. Câu hỏi & Câu trả lời Phỏng vấn",
                ]
            )

            # TAB 1: FULL CV CONTENT WITH TOGGLE ORIGINAL <-> PII REDACTED
            with t_cv:
                show_redacted = st.toggle(
                    "🛡️ Bật chế độ Ẩn danh PII (Xem đúng văn bản AI đã đọc)",
                    value=True,
                    key=f"pii_toggle_{insp_id}",
                )
                full_text = (
                    insp_scr.get("bias_redacted_text") or insp_cv.get("bias_redacted_text", "")
                    if show_redacted
                    else insp_cv.get("raw_text", "(Không có văn bản gốc)")
                )
                st.caption(
                    f"File: `{insp_cv.get('pdf_filename', insp_id)}` • Độ dài: `{len(full_text):,} ký tự` • "
                    f"Chế độ hiển thị: **{'Đã ẩn danh PII (Tên/Email/SĐT/Giới tính/Tuổi)' if show_redacted else 'Bản gốc trích xuất từ PDF'}**"
                )
                st.text_area("full_cv_viewer", value=full_text, height=420, label_visibility="collapsed")

            # TAB 2: SCORE BREAKDOWN & AI RATIONALE
            with t_score:
                tm_det = insp_scr.get("transfer_ml_details", {})
                rb = insp_scr.get("rubric_breakdown", {})

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Transfer ML MiniLM (30%)", f"{_fmt(insp_scr.get('transfer_ml_score'))}/100", f"prob={tm_det.get('transfer_prob', '—')} | cos={tm_det.get('cosine_similarity', '—')}")
                s2.metric("Qwen2.5-7B LLM (70%)", f"{_fmt(insp_scr.get('llm_score'))}/100", "Live LLM" if insp_scr.get("used_live_llm") else "Fallback")
                s3.metric("Điểm CV Kết hợp", f"{insp_scr.get('screening_score', 0)}/100", "✅ ĐẠT" if insp_scr.get("passed_screening") else "❌ TRƯỢT")
                s4.metric("Khuyến nghị Ranker", insp_rank.get("ranker_tier", "-"), f"Tổng: {insp_rank['final_composite_score']}/100")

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
                    st.markdown("".join(f'<span class="pill-ok">{s}</span>' for s in insp_scr.get("matched_must_have", [])) or "<i>Không có</i>", unsafe_allow_html=True)
                with c_gap:
                    st.markdown("**⚠️ Khoảng trống kỹ năng (Gap):**")
                    for x in insp_scr.get("risks_or_gaps_vi", []):
                        st.markdown(f"- {x}")
                    st.markdown("".join(f'<span class="pill-gap">{s}</span>' for s in insp_scr.get("missing_must_have", [])) or "<i>Đầy đủ</i>", unsafe_allow_html=True)

                with st.expander("🧾 Xem JSON Pydantic gốc", expanded=False):
                    st.json({"CVScreeningLLMOutput": insp_scr.get("pydantic_json"), "RankingSynthesis": rank_out.get("pydantic_json")})

            # TAB 3: INTERVIEW QUESTIONS + REAL ANSWERS & AI GRADING FROM PAGE 2
            with t_iv:
                if insp_iv:
                    jg = insp_iv.get("question_quality_judge", {})
                    done_live = bool(insp_iv.get("interactive_completed"))
                    st.markdown(
                        f"**Trạng thái phỏng vấn:** `{'✅ Đã phỏng vấn trực tiếp (Trang 2)' if done_live else '⏳ Chưa phỏng vấn trực tiếp — Sang Trang 2 để ứng viên trả lời'}` &nbsp;|&nbsp; "
                        f"**Điểm PV:** `{insp_iv.get('interview_score', 0)}/100` &nbsp;|&nbsp; "
                        f"**Chất lượng câu hỏi (Judge):** `{jg.get('overall_score_5', 0)}/5.0`"
                    )
                    if jg.get("judge_comment_vi"):
                        st.caption(f"Nhận xét Quality Judge: {jg['judge_comment_vi']}")

                    for q in insp_iv.get("qa_transcript", []):
                        with st.container(border=True):
                            st.markdown(f"**{q['q_id']} — {q['category']}** (`{q['target_competency']}`)")
                            st.write(q["question"])
                            if done_live:
                                st.markdown(f"**🧑‍💻 Câu trả lời thực tế của ứng viên:**\n> {q.get('candidate_answer', '')}")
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
                    if st.button(f"✨ Sinh 4 câu hỏi phỏng vấn cho {insp_rank['full_name']}", key=f"btn_gen_{insp_id}"):
                        with st.spinner("Đang sinh bộ 4 câu hỏi bằng Qwen2.5-7B..."):
                            out["interviews"][insp_id] = crew.conduct_technical_interview(insp_cv, insp_scr, cur_jd)
                            out["ranking_output"] = crew.rank_and_audit_candidates(cur_jd, scr_list, out["interviews"])
                            st.session_state["wf_out"] = mongo_state.save_pipeline_run(out)
                        st.rerun()

    # =========================================================================
    # PAGE 2: INTERACTIVE AI TECHNICAL INTERVIEW ROOM (SYNCED WITH PAGE 1)
    # =========================================================================
    elif page == "💬 Phòng Phỏng vấn AI":
        st.markdown(
            """
            <div class="hero-box">
                <h2>💬 Phòng Phỏng vấn Kỹ thuật Tương tác</h2>
                <p>Ứng viên trả lời trực tiếp 4 câu hỏi cá nhân hóa — <b>Qwen2.5-7B</b> chấm sâu nội dung kỹ thuật và tự động lưu toàn bộ lịch sử hỏi-đáp + điểm vào hồ sơ ứng viên bên <b>Trang 1</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_offline_warning(use_live_llm, api_key)

        active_run = st.session_state.get("wf_out")
        if active_run:
            cur_jd = active_run["jd_analysis"]
            cur_pool = active_run["candidate_pool"]
            scr_lookup = {r["cv_id"]: r for r in active_run["parallel_screening"]["results"]}
            iv_lookup = active_run.get("interviews", {})
            st.caption(f"Đang gắn với phiên `{active_run['run_id']}` — Vị trí: **{cur_jd['title']}**")
        else:
            cur_jd = preset_jds[0] if preset_jds else build_jd_from_text("Software Engineer", "Python SQL Docker")
            cur_pool = preset_cvs[:6]
            scr_lookup, iv_lookup = {}, {}
            st.info("💡 Mở hoặc chạy 1 phiên ở **Trang 1** trước để điểm phỏng vấn tự động đồng bộ vào Bảng Xếp hạng & Hồ sơ chi tiết.")

        cand_map = {f"{c['cv_id']} — {c['full_name']} ({c.get('experience_years', 0)} năm KN)": c for c in cur_pool}
        sc1, sc2 = st.columns([3.2, 1.0])
        chosen_cand = cand_map[sc1.selectbox("Chọn ứng viên vào phòng phỏng vấn:", list(cand_map.keys()))]
        run_tag = active_run["run_id"] if active_run else "standalone"
        chat_key = f"chat_{run_tag}_{chosen_cand['cv_id']}"

        if sc2.button("🔄 Làm lại buổi PV", use_container_width=True):
            st.session_state.pop(chat_key, None)
            st.rerun()

        if chat_key not in st.session_state:
            with st.spinner("🤖 Đang chuẩn bị 4 câu hỏi cá nhân hóa..."):
                if active_run and chosen_cand["cv_id"] in scr_lookup:
                    analyzed_jd = cur_jd
                    scr_res = scr_lookup[chosen_cand["cv_id"]]
                else:
                    analyzed_jd = crew.analyze_jd(cur_jd)
                    scr_res = crew._screen_single_cv(chosen_cand, analyzed_jd, crew.cv_screener_agents[0], "SECTION 3")
                iv_doc = iv_lookup.get(chosen_cand["cv_id"]) or crew.conduct_technical_interview(chosen_cand, scr_res, analyzed_jd)
                qs = iv_doc["qa_transcript"]

            st.session_state[chat_key] = {
                "step": 0,
                "analyzed_jd": analyzed_jd,
                "scr_res": scr_res,
                "iv_doc": iv_doc,
                "qs": qs,
                "answers": [],
                "evals": [],
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            f"Xin chào **{chosen_cand['full_name']}**! Tôi là **Technical Interviewer Agent** cho vị trí **{analyzed_jd['title']}**.\n\n"
                            f"Buổi phỏng vấn gồm **4 câu hỏi kỹ thuật** cá nhân hóa theo CV của bạn. Bắt đầu nhé!\n\n"
                            f"**Câu 1/4 ({qs[0]['category']} — `{qs[0]['target_competency']}`):**\n{qs[0]['question']}"
                        ),
                    }
                ],
            }

        cs = st.session_state[chat_key]
        qs = cs["qs"]
        for m in cs["messages"]:
            with st.chat_message(m["role"], avatar="🤖" if m["role"] == "assistant" else "🧑‍💻"):
                st.markdown(m["content"])

        if cs["step"] < len(qs):
            b1, b2, _ = st.columns([1.4, 1.4, 1.5])
            quick_ans = None
            if b1.button("✨ Gửi câu trả lời mẫu Tốt", key=f"good_{chat_key}_{cs['step']}"):
                quick_ans = qs[cs["step"]]["candidate_answer"]
            if b2.button("🧪 Thử câu trả lời yếu/ngắn", key=f"weak_{chat_key}_{cs['step']}"):
                quick_ans = "Em chỉ mới nghe tên công nghệ này, chưa từng làm thực tế nên không rõ cách xử lý."

            typed = st.chat_input("Nhập câu trả lời kỹ thuật của ứng viên và nhấn Enter...")
            ans = typed or quick_ans

            if ans:
                idx = cs["step"]
                cs["messages"].append({"role": "user", "content": ans})
                cs["answers"].append(ans)

                with st.spinner(f"🧠 Đang chấm sâu nội dung kỹ thuật câu {idx + 1}/4..."):
                    ev = crew.evaluate_interview_answer(qs[idx], ans, cs["analyzed_jd"], cs["scr_res"])
                cs["evals"].append(ev)
                cs["step"] += 1

                rb = ev["rubric"]
                eval_txt = (
                    f"📝 **Chấm câu {idx + 1} (`{ev['evaluation_source']}` — {ev['elapsed_sec']}s):** **{ev['score_0_100']}/100**\n"
                    f"- Chính xác `{rb['technical_accuracy_40']}/40` • Chiều sâu `{rb['depth_and_metrics_30']}/30` • Kiến trúc `{rb['architecture_clarity_30']}/30`\n"
                    f"- **Điểm tốt:** {ev['strengths_vi']}\n"
                    f"- **Cần bổ sung:** {ev['improvements_vi']}\n"
                    f"- **Nhận xét:** {ev['feedback_vi']}"
                )

                # Save incremental interview progress after EVERY answer so Trang 1 always has latest Q&A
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
                    "interactive_completed": True,
                    "interview_score": avg_now,
                    "qa_transcript": updated_qa,
                }
                if active_run:
                    active_run["interviews"][chosen_cand["cv_id"]] = updated_iv
                    active_run["ranking_output"] = crew.rank_and_audit_candidates(
                        cs["analyzed_jd"],
                        active_run["parallel_screening"]["results"],
                        active_run["interviews"],
                    )
                    st.session_state["wf_out"] = mongo_state.save_pipeline_run(active_run)
                else:
                    mongo_state.insert_document("interviews", updated_iv)

                if cs["step"] < len(qs):
                    nxt = qs[cs["step"]]
                    reply = f"{eval_txt}\n\n---\n**Câu {cs['step'] + 1}/4 ({nxt['category']} — `{nxt['target_competency']}`):**\n{nxt['question']}"
                else:
                    comp = round(0.55 * cs["scr_res"]["screening_score"] + 0.45 * avg_now, 2)
                    reply = (
                        f"{eval_txt}\n\n---\n🎉 **HOÀN TẤT BUỔI PHỎNG VẤN!**\n"
                        f"- **Điểm CV:** `{cs['scr_res']['screening_score']}/100` | **Điểm PV thật (4 câu):** `{avg_now}/100` | "
                        f"**Điểm Tổng (`55/45`):** **`{comp}/100`**\n"
                        f"- ✅ Đã lưu trọn bộ lịch sử hỏi-đáp & điểm vào hồ sơ ứng viên (xem lại tại **Trang 1 → Khu vực 3 → Tab 3**)."
                    )

                cs["messages"].append({"role": "assistant", "content": reply})
                st.rerun()
        else:
            avg_iv = round(sum(e["score_0_100"] for e in cs["evals"]) / max(len(cs["evals"]), 1), 2)
            st.success(f"Đã hoàn tất phỏng vấn **{chosen_cand['full_name']}** — Điểm TB: **{avg_iv}/100** (Đã đồng bộ về Trang 1).")

    # =========================================================================
    # PAGE 3: HR POLICY RAG & PDF PII REDACTION CHECKER
    # =========================================================================
    elif page == "🛡️ Chính sách HR & Ẩn danh":
        st.markdown(
            """
            <div class="hero-box">
                <h2>🛡️ Quy chế Tuyển dụng (HR Policy RAG) & Kiểm thử Ẩn danh PII</h2>
                <p>Chứng minh cơ chế Fairness-by-Design: loại bỏ hoàn toàn Tên, Email, SĐT, Giới tính, Tuổi trước khi đưa CV vào AI chấm điểm.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pdf_dir = PROJECT_ROOT / "data" / "cvs" / "data" / "cvs_500"
        sample_pdfs = sorted(pdf_dir.glob("*.pdf"))[:40] if pdf_dir.exists() else []
        p1, p2 = st.columns(2)
        up_p = p1.file_uploader("Tải 1 file CV PDF để kiểm tra:", type=["pdf"], key="p3_pdf")
        sel_p = p2.selectbox("Hoặc chọn từ kho `cvs_500/`:", [p.name for p in sample_pdfs] if sample_pdfs else ["(Trống)"])

        raw_t = pdf_parser.extract_text_from_pdf(up_p.read()) if up_p else (pdf_parser.extract_text_from_pdf(pdf_dir / sel_p) if sample_pdfs else "")
        if raw_t:
            red_t = redact_all_pii(raw_t, pdf_parser)
            c1, c2 = st.columns(2)
            c1.markdown("**📄 Văn bản gốc:**")
            c1.text_area("p3_raw", value=raw_t, height=320, label_visibility="collapsed")
            c2.markdown("**🛡️ Sau ẩn danh PII:**")
            c2.text_area("p3_red", value=red_t, height=320, label_visibility="collapsed")

        st.divider()
        st.markdown("### Kho Quy chế Tuyển dụng (HR Policy RAG)")
        q_rag = st.text_input("Truy vấn thử RAG:", value="Quy tắc chấm điểm sàng lọc CV và chống thiên vị")
        for ch in policy_rag.retrieve(q_rag, top_k=2):
            with st.expander(f"📌 {ch['title']} (BM25: {ch['relevance_score']})", expanded=True):
                st.markdown(ch["content"])

    # =========================================================================
    # PAGE 4: VERIFIED RESEARCH BENCHMARKS & DATABASE INSPECTOR
    # =========================================================================
    else:
        st.markdown(
            """
            <div class="hero-box">
                <h2>📊 Báo cáo Thực nghiệm Khoa học & Cơ sở Dữ liệu</h2>
                <p>Số liệu đo đạc thực tế trên Colab T4 (Transfer Learning Cross-Encoder, 2×2 Bias Audit, Official CrewAI Qwen2.5-7B vs Gemma2-9B) và trình xem dữ liệu lưu trữ.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ce = verified_reports.get("colab_cross_encoder")
        qj = verified_reports.get("qwen_crewai_vs_gemini_judge")

        if ce:
            st.markdown("### 1. Transfer Learning & 2×2 Bias Audit (500 PDFs × 50 JDs, Colab T4)")
            b1, b2, m = ce["baselines"]["tfidf_cosine"], ce["baselines"]["tfidf_logreg"], ce["cross_encoder_finetuned"]["test_metrics"]
            st.dataframe(
                pd.DataFrame([
                    {"Mô hình": "TF-IDF Cosine", "Accuracy": b1["acc"], "F1": b1["f1"], "AUC": b1["auc"], "Spearman ρ": b1["spearman"]},
                    {"Mô hình": "TF-IDF + LogReg", "Accuracy": b2["acc"], "F1": b2["f1"], "AUC": b2["auc"], "Spearman ρ": b2["spearman"]},
                    {"Mô hình": "Fine-Tuned Cross-Encoder (MiniLM)", "Accuracy": m["acc"], "F1": m["f1"], "AUC": m["auc"], "Spearman ρ": m["spearman"]},
                ]),
                use_container_width=True,
                hide_index=True,
            )
            chart = PROJECT_ROOT / "data" / "results" / "colab_cross_encoder_benchmark.png"
            if chart.exists():
                st.image(str(chart), use_container_width=True)
            ba = ce["counterfactual_bias_audit_2x2"]
            bc1, bc2, bc3 = st.columns(3)
            bc1.metric("Trước ẩn danh — Lệch Giới tính", f"{ba['with_demographics_gender_max_abs_diff']:.4f}", f"p={ba['with_demographics_gender_ttest_pvalue']:.4f}")
            bc2.metric("Trước ẩn danh — Lệch Tuổi tác", f"{ba['with_demographics_age_max_abs_diff']:.4f}", f"p={ba['with_demographics_age_ttest_pvalue']:.4f}")
            bc3.metric("Sau ẩn danh PII", f"{ba['after_pii_redaction_gender_max_abs_diff']:.6f}", "Exact Parity")

        if qj:
            st.divider()
            st.markdown("### 2. Official CrewAI (`Qwen2.5-7B`) vs `Gemma2-9B` Independent Judge")
            par, scr, rk, iv = qj["parallel_execution_benchmark"], qj["cv_screening_vs_gemini_judge_60_pairs"], qj["ranking_correlation_6_jds_x_8_cvs"], qj["interview_question_quality_15_candidates"]
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Tăng tốc 3 Workers", f"{par['measured_speedup_factor']}×", f"{par['sequential_1_worker_seconds']}s → {par['parallel_3_workers_seconds']}s")
            q2.metric("Screening Acc (60 cặp)", f"{scr['accuracy']*100:.2f}%", f"Spearman: {scr['global_spearman_rho']}")
            q3.metric("Per-JD Spearman (6 JD)", f"{rk['mean_per_jd_spearman_rho']:.4f}", f"Max: {max(rk['per_jd_spearman_rhos']):.4f}")
            q4.metric("Fairness Câu hỏi", f"{iv['dimension_averages']['fairness_bias_free']}/5.0", f"Overall: {iv['mean_overall_score_5']}/5")

        st.divider()
        with st.expander("🗄️ Trình xem Dữ liệu Shared State (MongoDB / JSON)", expanded=True):
            st.write(f"**Chế độ:** `{db_stats['backend_mode']}` | **Bản ghi:** `{db_stats['collection_counts']}`")
            col_sel = st.selectbox("Collection:", ["pipeline_runs", "agent_logs", "jd_analyses", "cv_screenings", "interviews", "rankings"])
            docs = mongo_state.find_documents(col_sel)
            st.json(docs[-3:] if len(docs) > 3 else docs)


if __name__ == "__main__":
    main()
