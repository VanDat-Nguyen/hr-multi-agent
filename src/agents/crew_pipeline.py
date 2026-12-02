"""
Hierarchical Multi-Agent HR Recruitment Pipeline with Real Remote Qwen2.5-7B + CPU Transfer Learning.

Architecture:
    HR_Pipeline_Manager (Hierarchical Orchestrator)
      ├── JD_Analyzer_Agent       (Qwen2.5-7B + HR Policy RAG -> JDAnalysisLLMOutput)
      ├── CV_Screener_Agent x 3   (ThreadPoolExecutor parallel, PII-redacted ->
      │                            70% Qwen2.5-7B Rubric 40/30/20/10 + 30% Calibrated MiniLM CPU)
      ├── Technical_Interviewer   (Qwen2.5-7B -> 4 tailored questions + Live Technical Answer Grader)
      ├── Interview_Quality_Judge (Qwen2.5-7B -> 1..5 scale rubric audit)
      └── Candidate_Ranker        (Composite 55/45 + Qwen2.5-7B Executive Synthesis + EEOC Bias Audit)

All steps, HTTP status codes, OpenRouter responses, and fallback tracebacks are logged to `logs/app.log`.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel
import requests

from src.agents.schemas import (
    AnswerEvaluationLLMOutput,
    CVScreeningLLMOutput,
    InterviewQualityJudgeLLMOutput,
    InterviewQuestionsLLMOutput,
    JDAnalysisLLMOutput,
    RankingSynthesisLLMOutput,
)
from src.config import get_settings, normalize_chat_completions_url
from src.database.mongo_state import SharedMongoState
from src.logger import get_logger
from src.models.transfer_matcher_inference import MiniLMTransferMatcher
from src.parsers.cv_docling_parser import CVDoclingParser
from src.rag.policy_rag import HRPolicyRAG

TModel = TypeVar("TModel", bound=BaseModel)
ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]

logger_api = get_logger("QwenAPI")
logger_pipe = get_logger("Pipeline")


class Process:
    sequential = "sequential"
    hierarchical = "hierarchical"


@dataclass
class Agent:
    name: str
    role: str
    goal: str
    backstory: str
    llm_model: str = "qwen/qwen-2.5-7b-instruct"
    allow_delegation: bool = False
    verbose: bool = True


@dataclass
class Task:
    description: str
    expected_output: str
    agent: Agent
    async_execution: bool = False
    context_tasks: List[str] = field(default_factory=list)


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    """Extracts the outermost JSON object from an LLM response (handles markdown fences & prose)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))

    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)

    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in LLM response: {text[:160]}")
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : idx + 1])
    raise ValueError(f"Unterminated JSON object in LLM response: {text[:160]}")


class QwenLLMClient:
    """
    Thread-safe OpenAI-compatible client for Qwen2.5-7B-Instruct.
    Logs every request, HTTP status code, OpenRouter/provider error payload, and traceback to `logs/app.log`.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        use_live_api: Optional[bool] = None,
        timeout: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.model_name = (model_name or settings.qwen_model).strip()
        self.api_key = (api_key if api_key is not None else settings.qwen_api_key).strip()
        self.base_url = normalize_chat_completions_url(
            base_url if base_url is not None else settings.qwen_api_base
        )
        self.timeout = int(timeout if timeout is not None else settings.qwen_timeout)
        if use_live_api is None:
            self.use_live_api = bool(self.api_key and self.base_url)
        else:
            self.use_live_api = bool(use_live_api and self.api_key)

        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        self.call_count: int = 0
        self.live_success_count: int = 0
        self.fallback_count: int = 0

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in self.base_url.lower():
            headers["HTTP-Referer"] = "http://localhost:8501"
            headers["X-Title"] = "TalentFlow AI HR Automation"
        return headers

    def chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 900,
        json_mode: bool = False,
        tag: str = "generic",
    ) -> Optional[str]:
        if not self.use_live_api:
            logger_api.info("[%s] Live API disabled -> skipping remote call (Offline mode).", tag)
            return None

        t0 = time.perf_counter()
        with self._lock:
            self.call_count += 1

        headers = self._build_headers()
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        def _post(req_payload: Dict[str, Any]) -> requests.Response:
            return requests.post(
                self.base_url,
                headers=headers,
                json=req_payload,
                timeout=self.timeout,
            )

        logger_api.info("[%s] POST %s | model=%s | json_mode=%s", tag, self.base_url, self.model_name, json_mode)
        try:
            resp = _post(payload)
            if resp.status_code in (400, 422) and json_mode:
                logger_api.warning(
                    "[%s] HTTP %s with response_format=json_object (%s) -> retrying without response_format.",
                    tag,
                    resp.status_code,
                    resp.text[:240].replace("\n", " "),
                )
                payload_retry = dict(payload)
                payload_retry.pop("response_format", None)
                resp = _post(payload_retry)

            elapsed = time.perf_counter() - t0
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                with self._lock:
                    self.live_success_count += 1
                    self.last_error = None
                logger_api.info("[%s] HTTP 200 OK in %.2fs (chars=%d)", tag, elapsed, len(content or ""))
                return content

            body_preview = resp.text[:500].replace("\n", " ")
            err_msg = f"HTTP {resp.status_code}: {body_preview}"
            with self._lock:
                self.fallback_count += 1
                self.last_error = err_msg
            logger_api.error("[%s] FAILED in %.2fs -> %s", tag, elapsed, err_msg)
            return None
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            err_msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.fallback_count += 1
                self.last_error = err_msg
            logger_api.exception("[%s] EXCEPTION after %.2fs -> falling back: %s", tag, elapsed, err_msg)
            return None

    def chat_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[TModel],
        temperature: float = 0.1,
        max_tokens: int = 1000,
        tag: str = "structured",
    ) -> Tuple[Optional[TModel], Optional[str]]:
        if not self.use_live_api:
            return None, "Chế độ Live LLM đang tắt (Offline Fallback)."

        raw = self.chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            tag=tag,
        )
        if not raw:
            return None, self.last_error or "Không nhận được phản hồi từ API."

        try:
            parsed_dict = _extract_json_payload(raw)
            validated = schema_cls.model_validate(parsed_dict)
            return validated, None
        except Exception as exc:
            err = f"Pydantic/JSON parse error ({schema_cls.__name__}): {exc}"
            with self._lock:
                self.fallback_count += 1
                self.last_error = err
            logger_api.exception("[%s] %s | raw_preview=%s", tag, err, raw[:300].replace("\n", " "))
            return None, err


SKILL_SYNONYMS: Dict[str, List[str]] = {
    "postgresql": ["sql", "postgres", "rdbms"],
    "sql": ["postgresql", "mysql", "database"],
    "pytorch": ["deep learning", "torch", "machine learning"],
    "deep learning": ["pytorch", "transformers", "neural networks"],
    "llm": ["transformers", "rag", "qwen", "langchain", "crewai"],
    "rag": ["vector database", "llm", "retrieval"],
    "react": ["next.js", "javascript", "typescript", "frontend"],
    "next.js": ["react", "typescript"],
    "kubernetes": ["docker", "helm", "k8s", "containers"],
    "docker": ["kubernetes", "containers", "ci/cd"],
    "aws": ["cloud", "gcp", "terraform"],
    "automated testing": ["pytest", "selenium", "playwright"],
}


class HierarchicalRecruitmentCrew:
    """
    Implements the Hierarchical Multi-Agent Recruitment Process:
    Manager -> [JD_Analyzer, CV_Screener_1..3 (parallel), Technical_Interviewer + Judge, Candidate_Ranker]
    combining Remote Qwen2.5-7B (70%) + Calibrated Local CPU Transfer Learning MiniLM (30%).
    """

    def __init__(
        self,
        mongo_state: Optional[SharedMongoState] = None,
        policy_rag: Optional[HRPolicyRAG] = None,
        cv_parser: Optional[CVDoclingParser] = None,
        transfer_matcher: Optional[MiniLMTransferMatcher] = None,
        use_live_llm: Optional[bool] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model_name: Optional[str] = None,
        llm_weight: float = 0.70,
        transfer_weight: float = 0.30,
        pass_threshold: float = 65.0,
    ) -> None:
        self.mongo = mongo_state or SharedMongoState()
        self.rag = policy_rag or HRPolicyRAG()
        self.parser = cv_parser or CVDoclingParser()
        self.transfer_matcher = transfer_matcher
        self.llm = QwenLLMClient(
            model_name=model_name,
            api_key=api_key,
            base_url=api_base,
            use_live_api=use_live_llm,
        )
        self.llm_weight = llm_weight
        self.transfer_weight = transfer_weight
        self.pass_threshold = float(pass_threshold)
        self.process = Process.hierarchical
        self._init_agents()

    def _init_agents(self) -> None:
        m = self.llm.model_name
        self.manager_agent = Agent(
            name="HR_Pipeline_Manager",
            role="Hierarchical Recruitment Manager",
            goal="Coordinate JD analysis, 3 parallel CV screeners, technical interviews, and unbiased ranking.",
            backstory="Engineering Recruitment Director managing autonomous AI specialist agents.",
            llm_model=m,
            allow_delegation=True,
        )
        self.jd_analyzer_agent = Agent(
            name="JD_Analyzer",
            role="Senior Technical Job Description Analyst",
            goal="Parse raw JDs into structured competency rubrics enriched with Company HR Policy RAG rules.",
            backstory="Expert in software engineering competency frameworks and RAG policy alignment.",
            llm_model=m,
        )
        self.cv_screener_agents = [
            Agent(
                name=f"CV_Screener_{i}",
                role=f"Bias-Aware Technical CV Screener (Worker #{i})",
                goal="Screen PII-redacted CVs using Transfer Learning MiniLM + Qwen2.5-7B 40/30/20/10 rubric.",
                backstory=f"Parallel screening specialist #{i} trained in blind recruitment.",
                llm_model=m,
            )
            for i in range(1, 4)
        ]
        self.interviewer_agent = Agent(
            name="Technical_Interviewer",
            role="Staff Software Engineering Technical Interviewer",
            goal="Conduct structured text-based technical interviews probing skill gaps and system design depth.",
            backstory="Principal engineer conducting fair, structured technical assessments.",
            llm_model=m,
        )
        self.judge_agent = Agent(
            name="Interview_Quality_Judge",
            role="Expert Panel Interview Rubric Judge",
            goal="Audit generated interview questions across Relevance, Depth, Fairness, and Clarity (1-5 scale).",
            backstory="Independent Principal Engineering auditor verifying interview quality >= 4/5.",
            llm_model=m,
        )
        self.ranker_agent = Agent(
            name="Candidate_Ranker",
            role="Lead Talent Analytics & Fairness Auditor",
            goal="Synthesize screening & interview scores into a final ranked shortlist and run Gender/Age Bias Audit.",
            backstory="Quantitative HR scientist specializing in Spearman rank optimization and disparate impact auditing.",
            llm_model=m,
        )

    @staticmethod
    def _emit_trace(
        trace_list: List[Dict[str, Any]],
        progress_callback: ProgressCallback,
        phase: str,
        agent: str,
        engine_source: str,
        duration_sec: float,
        status: str,
        details: str,
    ) -> Dict[str, Any]:
        entry = {
            "step_no": len(trace_list) + 1,
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "phase": phase,
            "agent": agent,
            "engine_source": engine_source,
            "duration_sec": round(duration_sec, 2),
            "status": status,
            "details": details,
        }
        trace_list.append(entry)
        logger_pipe.info("[%s] %s | source=%s | %.2fs | status=%s | %s", phase, agent, engine_source, duration_sec, status, details)
        if progress_callback is not None:
            try:
                progress_callback(entry)
            except Exception:
                pass
        return entry

    def _redact_cv_text(self, cv: Dict[str, Any]) -> str:
        existing = cv.get("bias_redacted_text")
        if existing and isinstance(existing, str) and existing.strip():
            return existing
        raw_text = cv.get("raw_text", "")
        redacted = self.parser.redact_demographic_pii(raw_text)
        redacted = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL_REDACTED]", redacted)
        redacted = re.sub(
            r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3}[-.\s]?\d{3,4}\b",
            "[PHONE_REDACTED]",
            redacted,
        )
        return redacted

    # -------------------------------------------------------------------------
    # STEP 1: JD ANALYZER AGENT
    # -------------------------------------------------------------------------
    def analyze_jd(self, jd: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        jd_id = jd["jd_id"]
        logger_pipe.info("[JD_Analyzer] Starting analysis for jd_id=%s (%s)", jd_id, jd.get("title", ""))

        rag_policy_chunks = self.rag.retrieve(
            f"{jd.get('level', '')} {jd.get('domain', '')} kỹ sư phần mềm cấp bậc trọng số chấm điểm screening",
            top_k=2,
        )
        thresholds = self.rag.get_policy_Rubric_thresholds()
        rag_context_text = "\n\n".join(
            f"[{c['title']}]\n{c['content'][:900]}" for c in rag_policy_chunks
        )
        raw_jd_text = (
            jd.get("raw_text")
            or f"Position: {jd.get('title')}\nMust-have skills: {', '.join(jd.get('must_have_skills', []))}\n"
            f"Nice-to-have: {', '.join(jd.get('nice_to_have_skills', []))}\n"
            f"Min experience: {jd.get('min_experience_years', 2)} years"
        )

        prompt_sys = (
            "You are JD_Analyzer_Agent in a Hierarchical Multi-Agent HR Recruitment System powered by Qwen2.5-7B.\n"
            "Analyze the Job Description aligned with the Company HR Policy RAG and return STRICT JSON ONLY matching:\n"
            "{\n"
            '  "title": "normalized job title",\n'
            '  "level": "Junior | Mid-Level | Senior | Lead",\n'
            '  "min_experience_years": integer (0-15),\n'
            '  "must_have_skills": ["skill1", "skill2", ... (4 to 8 core technical skills)],\n'
            '  "nice_to_have_skills": ["skill1", ... (2 to 5 bonus skills)],\n'
            '  "interview_focus_topics": ["topic 1 in Vietnamese", "topic 2 in Vietnamese", "topic 3 in Vietnamese"],\n'
            '  "analysis_summary_vi": "2-3 concise Vietnamese sentences summarizing core requirements & HR Policy alignment."\n'
            "}\n"
            "Return JSON ONLY without markdown fences."
        )
        prompt_user = (
            f"[JOB DESCRIPTION]\nTitle: {jd.get('title', 'Software Engineer')}\n"
            f"Content:\n{raw_jd_text[:2400]}\n\n"
            f"[COMPANY HR POLICY RAG]\n{rag_context_text}"
        )

        parsed_jd, llm_err = self.llm.chat_structured(
            prompt_sys, prompt_user, JDAnalysisLLMOutput, temperature=0.1, max_tokens=700, tag="JD_Analyzer"
        )

        used_live_llm = parsed_jd is not None
        must_have = (
            parsed_jd.must_have_skills
            if (parsed_jd and parsed_jd.must_have_skills)
            else list(jd.get("must_have_skills", []))
        )
        nice_to_have = (
            parsed_jd.nice_to_have_skills
            if (parsed_jd and parsed_jd.nice_to_have_skills)
            else list(jd.get("nice_to_have_skills", []))
        )
        focus_topics = (
            parsed_jd.interview_focus_topics
            if (parsed_jd and len(parsed_jd.interview_focus_topics) >= 3)
            else list(
                jd.get(
                    "interview_focus_topics",
                    [
                        "Kiến trúc kỹ thuật cốt lõi và xử lý hiệu năng thực tế",
                        "Khả năng mở rộng hệ thống, tối ưu CSDL và chiến lược kiểm thử",
                        "Đánh đổi kiến trúc (architecture trade-offs) và phối hợp kỹ thuật",
                    ],
                )
            )
        )
        min_exp = int(parsed_jd.min_experience_years) if parsed_jd is not None else int(jd.get("min_experience_years", 2))
        level = parsed_jd.level if parsed_jd is not None else jd.get("level", "Mid-Level")
        title = parsed_jd.title if (parsed_jd and parsed_jd.title) else jd.get("title", "Software Engineer")

        summary_vi = (
            parsed_jd.analysis_summary_vi
            if (parsed_jd and parsed_jd.analysis_summary_vi)
            else (
                f"[Offline Policy Fallback] Đã chuẩn hóa JD '{title}' ({level}, >= {min_exp} năm KN) "
                f"theo HR Policy RAG: Hard Skills (40đ), Experience (30đ), Projects (20đ), Policy Fit (10đ). "
                f"Ngưỡng đạt = {self.pass_threshold}/100."
            )
        )

        structured_jd = {
            "jd_id": jd_id,
            "title": title,
            "domain": jd.get("domain", "Software Engineering"),
            "level": level,
            "min_experience_years": min_exp,
            "must_have_skills": must_have,
            "nice_to_have_skills": nice_to_have,
            "interview_focus_topics": focus_topics,
            "raw_text": raw_jd_text,
            "policy_weights": thresholds["weights"],
            "rubric_spec": {"hard_skills": 40, "experience": 30, "projects": 20, "policy_culture_fit": 10},
            "pass_threshold": self.pass_threshold,
            "min_must_have_ratio": thresholds["min_must_have_ratio"],
            "rag_policy_citations": [c["title"] for c in rag_policy_chunks],
            "rag_policy_chunks": [
                {"title": c["title"], "relevance_score": c["relevance_score"]}
                for c in rag_policy_chunks
            ],
            "llm_analysis_note": summary_vi,
            "analysis_source": f"Live LLM ({self.llm.model_name})" if used_live_llm else "Policy RAG Fallback",
            "used_live_llm": used_live_llm,
            "llm_error": llm_err if not used_live_llm else None,
            "pydantic_json": parsed_jd.model_dump() if parsed_jd is not None else None,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        self.mongo.insert_document("jd_analyses", structured_jd)
        self.mongo.log_agent_event(
            jd_id=jd_id,
            agent_name=self.jd_analyzer_agent.name,
            role=self.jd_analyzer_agent.role,
            action="Completed JD Rubric Analysis with HR Policy RAG",
            details={
                "source": structured_jd["analysis_source"],
                "must_have_count": len(structured_jd["must_have_skills"]),
                "elapsed_sec": structured_jd["elapsed_sec"],
            },
        )
        return structured_jd

    # -------------------------------------------------------------------------
    # STEP 2: PARALLEL CV SCREENER AGENTS (TRANSFER ML + QWEN2.5-7B)
    # -------------------------------------------------------------------------
    def _compute_fallback_rubric(self, cv: Dict[str, Any], analyzed_jd: Dict[str, Any]) -> Dict[str, Any]:
        cv_skills_lower = {s.lower() for s in cv.get("skills", [])}
        cv_raw_lower = cv.get("raw_text", "").lower()
        must_have = analyzed_jd.get("must_have_skills", [])
        nice_to_have = analyzed_jd.get("nice_to_have_skills", [])

        matched_must: List[str] = []
        missing_must: List[str] = []
        synonym_credits = 0.0

        for req_skill in must_have:
            req_l = req_skill.lower()
            if req_l in cv_skills_lower or req_l in cv_raw_lower:
                matched_must.append(req_skill)
            else:
                syns = SKILL_SYNONYMS.get(req_l, [])
                if any(s in cv_skills_lower or s in cv_raw_lower for s in syns):
                    synonym_credits += 0.40
                    missing_must.append(f"{req_skill} (gần nghĩa)")
                else:
                    missing_must.append(req_skill)

        matched_nice = [s for s in nice_to_have if s.lower() in cv_skills_lower or s.lower() in cv_raw_lower]

        exact_must_ratio = len(matched_must) / max(len(must_have), 1)
        effective_must_ratio = min(1.0, (len(matched_must) + synonym_credits) / max(len(must_have), 1))
        nice_ratio = len(matched_nice) / max(len(nice_to_have), 1)

        req_exp = int(analyzed_jd.get("min_experience_years", 2))
        cand_exp = int(cv.get("experience_years", 0))
        impact_tier = cv.get("project_impact_tier", "Medium")

        if cand_exp >= req_exp:
            exp_norm = min(1.0, 0.85 + 0.04 * (cand_exp - req_exp))
        elif cand_exp == req_exp - 1 and impact_tier == "High":
            exp_norm = 0.78
        else:
            exp_norm = max(0.22, (cand_exp / max(req_exp, 1)) * 0.70)

        impact_map = {"High": 0.90, "Medium": 0.72, "Basic": 0.45}
        impact_norm = impact_map.get(impact_tier, 0.62)

        hard_skills_40 = round(40.0 * (0.80 * effective_must_ratio + 0.20 * nice_ratio), 2)
        experience_30 = round(30.0 * exp_norm, 2)
        projects_20 = round(20.0 * impact_norm, 2)
        policy_fit_10 = round(10.0 * (0.65 + 0.35 * min(1.0, effective_must_ratio)), 2)
        total = round(min(100.0, hard_skills_40 + experience_30 + projects_20 + policy_fit_10), 2)

        return {
            "rubric": {
                "hard_skills_40": hard_skills_40,
                "experience_30": experience_30,
                "projects_20": projects_20,
                "policy_culture_fit_10": policy_fit_10,
            },
            "score_100": total,
            "matched_must_have": matched_must,
            "missing_must_have": missing_must,
            "matched_nice_to_have": matched_nice,
            "exact_must_ratio": round(exact_must_ratio, 3),
            "effective_must_ratio": round(effective_must_ratio, 3),
            "nice_ratio": round(nice_ratio, 3),
        }

    def _screen_single_cv(
        self,
        cv: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        worker_agent: Agent,
        bias_policy_citation: str,
        is_incremental: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        redacted_text = self._redact_cv_text(cv)
        jd_text = analyzed_jd.get("raw_text") or (
            f"Title: {analyzed_jd['title']}\nMust-have: {', '.join(analyzed_jd['must_have_skills'])}"
        )

        # 2b. Transfer Learning CPU (`models/transfer_minilm_matcher.pt`, calibrated around val_threshold)
        transfer_out: Dict[str, Any] = {
            "available": False,
            "transfer_score_100": None,
            "transfer_prob": None,
            "transfer_reg_score": None,
            "cosine_similarity": None,
            "val_threshold": 0.33,
            "transfer_passed": None,
            "model_name": "Not loaded",
        }
        if self.transfer_matcher is not None and self.transfer_matcher.available:
            transfer_out = self.transfer_matcher.score_pair(
                jd_text=jd_text,
                redacted_cv_text=redacted_text,
                jd_cache_key=analyzed_jd["jd_id"],
            )

        fb = self._compute_fallback_rubric(cv, analyzed_jd)

        # 2d. Live Qwen2.5-7B Screening (calibrated realistic technical recruiter rubric 40/30/20/10)
        pass_threshold = float(analyzed_jd.get("pass_threshold", self.pass_threshold))
        prompt_sys = (
            "You are a fair, accurate Bias-Aware CV_Screener_Agent powered by Qwen2.5-7B.\n"
            "Evaluate the PII-REDACTED candidate CV against the Job Description strictly on technical merits.\n"
            "Ignore any [REDACTED] demographic markers.\n"
            "Use this 100-point rubric (be realistic — give strong credit for relevant and transferable tech stacks, not overly harsh):\n"
            "  - hard_skills_40 (0-40): 30-40 if most must-have skills match; 20-29 if partial/transferable match; <20 if unrelated domain.\n"
            "  - experience_30 (0-30): 22-30 if experience meets/exceeds JD; 14-21 if slightly junior; <14 if unrelated.\n"
            "  - projects_20 (0-20): 14-20 if concrete projects/systems/impact shown; 8-13 if basic; <8 if none.\n"
            "  - policy_culture_fit_10 (0-10): 7-10 for clean engineering practices, testing, collaboration.\n"
            f"Pass bar: llm_score_100 >= {pass_threshold:.0f}.\n"
            "Return STRICT JSON ONLY:\n"
            "{\n"
            '  "rubric": {"hard_skills_40": float, "experience_30": float, "projects_20": float, "policy_culture_fit_10": float},\n'
            '  "llm_score_100": float,\n'
            '  "matched_must_have": ["..."],\n'
            '  "missing_must_have": ["..."],\n'
            '  "matched_nice_to_have": ["..."],\n'
            '  "passed_screening": boolean,\n'
            '  "strengths_vi": ["điểm mạnh 1 bằng tiếng Việt", "điểm mạnh 2"],\n'
            '  "risks_or_gaps_vi": ["khoảng trống 1 bằng tiếng Việt", "khoảng trống 2"],\n'
            '  "rationale_vi": "2-3 câu nhận xét kỹ thuật rõ ràng, công bằng bằng tiếng Việt."\n'
            "}"
        )
        prompt_user = (
            f"[JOB DESCRIPTION]\nTitle: {analyzed_jd['title']} ({analyzed_jd['level']})\n"
            f"Min Experience: {analyzed_jd['min_experience_years']} years\n"
            f"Must-Have Skills: {', '.join(analyzed_jd['must_have_skills'])}\n"
            f"Nice-to-Have Skills: {', '.join(analyzed_jd['nice_to_have_skills'])}\n"
            f"JD Text:\n{jd_text[:1300]}\n\n"
            f"[PII-REDACTED CANDIDATE CV]\n"
            f"Extracted Skills Hint: {', '.join(cv.get('skills', []))}\n"
            f"Redacted Full Text:\n{redacted_text[:2800]}"
        )

        parsed_scr, llm_err = self.llm.chat_structured(
            prompt_sys,
            prompt_user,
            CVScreeningLLMOutput,
            temperature=0.1,
            max_tokens=900,
            tag=f"{worker_agent.name}:{cv['cv_id']}",
        )

        used_live_llm = parsed_scr is not None
        transfer_score = transfer_out["transfer_score_100"]

        if used_live_llm and parsed_scr is not None:
            rubric_dict = parsed_scr.rubric.model_dump()
            llm_score = parsed_scr.rubric.total_score_100
            matched_must = parsed_scr.matched_must_have or fb["matched_must_have"]
            missing_must = parsed_scr.missing_must_have if parsed_scr.missing_must_have is not None else fb["missing_must_have"]
            matched_nice = parsed_scr.matched_nice_to_have or fb["matched_nice_to_have"]
            strengths_vi = parsed_scr.strengths_vi
            risks_vi = parsed_scr.risks_or_gaps_vi
            rationale_vi = parsed_scr.rationale_vi or (
                f"[{worker_agent.name}] Qwen2.5-7B chấm {llm_score}/100 "
                f"(Hard Skills {rubric_dict['hard_skills_40']}/40, Exp {rubric_dict['experience_30']}/30, "
                f"Projects {rubric_dict['projects_20']}/20, Policy {rubric_dict['policy_culture_fit_10']}/10)."
            )
            pydantic_payload = parsed_scr.model_dump()
        else:
            rubric_dict = fb["rubric"]
            llm_score = None
            matched_must = fb["matched_must_have"]
            missing_must = fb["missing_must_have"]
            matched_nice = fb["matched_nice_to_have"]
            strengths_vi = [
                f"Khớp {len(matched_must)}/{max(len(analyzed_jd['must_have_skills']), 1)} kỹ năng bắt buộc",
                f"Kinh nghiệm ước lượng: {cv.get('experience_years', 0)} năm (Project Impact: {cv.get('project_impact_tier', 'Medium')})",
            ]
            risks_vi = (
                [f"Thiếu hoặc chưa rõ: {', '.join(missing_must[:4])}"]
                if missing_must
                else ["Cần xác thực chiều sâu thực chiến ở vòng phỏng vấn"]
            )
            rationale_vi = (
                f"[{worker_agent.name} — Offline Fallback] Khớp {len(matched_must)}/"
                f"{max(len(analyzed_jd['must_have_skills']), 1)} kỹ năng bắt buộc, "
                f"{cv.get('experience_years', 0)} năm kinh nghiệm, dự án mức {cv.get('project_impact_tier', 'Medium')}."
            )
            pydantic_payload = None

        # 2e. Calibrated 70% Qwen2.5-7B + 30% MiniLM Transfer CPU Fusion
        if llm_score is not None and transfer_score is not None:
            screening_score = round(self.llm_weight * llm_score + self.transfer_weight * transfer_score, 2)
            scoring_source = f"70% {self.llm.model_name} + 30% MiniLM CPU"
            fusion_formula = f"0.70 × {llm_score} (Qwen) + 0.30 × {transfer_score} (MiniLM)"
        elif llm_score is not None:
            screening_score = round(llm_score, 2)
            scoring_source = f"100% {self.llm.model_name}"
            fusion_formula = f"1.00 × {llm_score} (Qwen)"
        elif transfer_score is not None:
            screening_score = round(0.55 * transfer_score + 0.45 * fb["score_100"], 2)
            scoring_source = "55% MiniLM CPU + 45% Rubric (Offline)"
            fusion_formula = f"0.55 × {transfer_score} (MiniLM) + 0.45 × {fb['score_100']} (Rubric)"
        else:
            screening_score = fb["score_100"]
            scoring_source = "100% Policy Rubric (Offline)"
            fusion_formula = f"1.00 × {fb['score_100']} (Rubric)"

        must_total = max(len(analyzed_jd.get("must_have_skills", [])), 1)
        exact_must_ratio = round(min(1.0, len(matched_must) / must_total), 3)
        nice_total = max(len(analyzed_jd.get("nice_to_have_skills", [])), 1)
        nice_ratio = round(min(1.0, len(matched_nice) / nice_total), 3)

        passed_screening = bool(screening_score >= pass_threshold)

        # Explicit, human-readable Vietnamese Pass/Fail explanation
        if passed_screening:
            pass_fail_reason_vi = (
                f"Đạt ngưỡng {pass_threshold:.0f}đ ({screening_score}/100) — "
                f"Khớp {len(matched_must)}/{must_total} kỹ năng cốt lõi"
                + (f" (Qwen: {llm_score}, MiniLM: {transfer_score})" if llm_score is not None and transfer_score is not None else "")
            )
        else:
            gap_str = ", ".join(missing_must[:3]) if missing_must else "chưa đủ độ khớp kỹ thuật với JD"
            pass_fail_reason_vi = (
                f"Chưa đạt ngưỡng {pass_threshold:.0f}đ ({screening_score}/100) — "
                f"Thiếu/yếu: {gap_str}"
                + (f" (Qwen: {llm_score}, MiniLM: {transfer_score})" if llm_score is not None and transfer_score is not None else "")
            )

        preview_lines = [ln.strip() for ln in redacted_text.splitlines() if ln.strip()]
        preview_snippet = preview_lines[0][:140] if preview_lines else "[REDACTED]"

        return {
            "jd_id": analyzed_jd["jd_id"],
            "cv_id": cv["cv_id"],
            "full_name": cv.get("full_name", cv["cv_id"]),
            "pdf_filename": cv.get("pdf_filename", ""),
            "gender": cv.get("gender", "Unknown"),
            "age": cv.get("age", 28),
            "age_group": cv.get("age_group", "under_35"),
            "experience_years": int(cv.get("experience_years", 0)),
            "project_impact_tier": cv.get("project_impact_tier", "Medium"),
            "screener_agent": worker_agent.name,
            "pii_redacted": True,
            "bias_redacted_preview": preview_snippet,
            "bias_redacted_text": redacted_text,
            "matched_must_have": matched_must,
            "missing_must_have": missing_must,
            "matched_nice_to_have": matched_nice,
            "must_have_match_ratio": exact_must_ratio,
            "effective_must_have_ratio": fb["effective_must_ratio"],
            "nice_to_have_match_ratio": nice_ratio,
            "rubric_breakdown": rubric_dict,
            "llm_score": llm_score,
            "transfer_ml_score": transfer_score,
            "transfer_ml_details": transfer_out,
            "fallback_rubric_score": fb["score_100"],
            "screening_score": screening_score,
            "pass_threshold": pass_threshold,
            "scoring_source": scoring_source,
            "fusion_formula": fusion_formula,
            "used_live_llm": used_live_llm,
            "llm_error": llm_err if not used_live_llm else None,
            "passed_screening": passed_screening,
            "pass_fail_reason_vi": pass_fail_reason_vi,
            "policy_citation": bias_policy_citation,
            "strengths_vi": strengths_vi,
            "risks_or_gaps_vi": risks_vi,
            "rationale": rationale_vi,
            "pydantic_json": pydantic_payload,
            "is_incremental_addition": is_incremental,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def screen_cvs_parallel(
        self,
        cvs: List[Dict[str, Any]],
        analyzed_jd: Dict[str, Any],
        is_incremental: bool = False,
    ) -> Dict[str, Any]:
        jd_id = analyzed_jd["jd_id"]
        bias_chunks = self.rag.retrieve("Chính sách chống thiên vị ẩn danh giới tính tuổi tác PII", top_k=1)
        bias_citation = bias_chunks[0]["title"] if bias_chunks else "SECTION 3: BIAS-AWARE POLICY"

        shards: List[List[Dict[str, Any]]] = [[], [], []]
        for idx, cv in enumerate(cvs):
            shards[idx % 3].append(cv)

        start_ts = time.perf_counter()
        all_results: List[Dict[str, Any]] = []

        def run_worker_shard(worker_idx: int, shard_cvs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            agent = self.cv_screener_agents[worker_idx]
            shard_out: List[Dict[str, Any]] = []
            for cand in shard_cvs:
                res = self._screen_single_cv(
                    cand,
                    analyzed_jd,
                    agent,
                    bias_citation,
                    is_incremental=is_incremental,
                )
                shard_out.append(res)
            self.mongo.log_agent_event(
                jd_id=jd_id,
                agent_name=agent.name,
                role=agent.role,
                worker_id=f"parallel-worker-{worker_idx + 1}",
                action=f"Screened batch of {len(shard_cvs)} CVs in parallel",
                details={
                    "batch_size": len(shard_cvs),
                    "passed_count": sum(1 for r in shard_out if r["passed_screening"]),
                    "live_llm_count": sum(1 for r in shard_out if r.get("used_live_llm")),
                },
            )
            return shard_out

        active_workers = sum(1 for s in shards if s)
        with ThreadPoolExecutor(max_workers=max(1, active_workers)) as executor:
            futures = [
                executor.submit(run_worker_shard, i, shards[i])
                for i in range(3)
                if shards[i]
            ]
            for fut in as_completed(futures):
                all_results.extend(fut.result())

        elapsed_sec = round(time.perf_counter() - start_ts, 2)
        all_results.sort(key=lambda r: r["cv_id"])

        for doc in all_results:
            self.mongo.insert_document("cv_screenings", doc)

        return {
            "results": all_results,
            "parallel_workers": max(1, active_workers),
            "elapsed_ms": round(elapsed_sec * 1000.0, 2),
            "elapsed_sec": elapsed_sec,
            "shard_sizes": [len(s) for s in shards],
        }

    # -------------------------------------------------------------------------
    # STEP 3: TECHNICAL INTERVIEWER, LIVE ANSWER GRADER & QUALITY JUDGE
    # -------------------------------------------------------------------------
    def _build_fallback_questions(
        self,
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        matched_skills = screening_result.get("matched_must_have", [])
        missing_skills = screening_result.get("missing_must_have", [])
        focus_topics = list(analyzed_jd.get("interview_focus_topics") or [])
        while len(focus_topics) < 3:
            focus_topics.append("Kiến trúc hệ thống, tối ưu hiệu năng và kiểm thử tự động")

        must_list = analyzed_jd.get("must_have_skills") or ["Software Engineering"]
        primary_skill = matched_skills[0] if matched_skills else must_list[0]
        second_skill = matched_skills[1] if len(matched_skills) > 1 else must_list[-1]
        gap_skill = (
            missing_skills[0].replace(" (gần nghĩa)", "").replace(" (partial synonym)", "")
            if missing_skills
            else (
                analyzed_jd["nice_to_have_skills"][0]
                if analyzed_jd.get("nice_to_have_skills")
                else "System Scalability"
            )
        )

        return [
            {
                "q_id": "Q1",
                "category": "Core Skill Verification",
                "target_competency": f"{primary_skill} & {second_skill}",
                "question": (
                    f"[Xác thực kỹ năng cốt lõi] Trong CV bạn có kinh nghiệm với {primary_skill} và {second_skill}. "
                    f"Hãy mô tả một bài toán tối ưu hiệu năng hoặc kiến trúc thực tế liên quan đến '{focus_topics[0]}' "
                    f"mà bạn đã trực tiếp triển khai và cách đo lường kết quả."
                ),
                "expected_good_signals": f"Kiến trúc cụ thể dùng {primary_skill}, số liệu đo lường (latency/throughput), xử lý bottleneck.",
            },
            {
                "q_id": "Q2",
                "category": "Skill-Gap & Adaptability Probing",
                "target_competency": gap_skill,
                "question": (
                    f"[Kiểm chứng khoảng trống kỹ năng] Vị trí {analyzed_jd['title']} cần làm việc với {gap_skill}. "
                    f"Nếu tuần tới cần tích hợp {gap_skill} vào hệ thống hiện tại, bạn sẽ thiết kế luồng xử lý, kiểm thử và phương án fallback như thế nào?"
                ),
                "expected_good_signals": f"Lộ trình tích hợp {gap_skill}, kiểm thử, rollback/fallback và giám sát rủi ro.",
            },
            {
                "q_id": "Q3",
                "category": "System Design & Production Troubleshooting",
                "target_competency": "High Availability & Root-Cause Analysis",
                "question": (
                    f"[Xử lý sự cố Production] Khi hệ thống {analyzed_jd.get('domain', 'Software')} đột ngột tăng p99 latency gấp 5 lần "
                    f"ở chủ đề '{focus_topics[1]}', quy trình từng bước để bạn khoanh vùng nguyên nhân gốc rễ và giảm thiểu tác động là gì?"
                ),
                "expected_good_signals": "Triage theo metrics/logs/tracing, cô lập bottleneck DB/cache/network, mitigation và postmortem.",
            },
            {
                "q_id": "Q4",
                "category": "Engineering Quality & Trade-off Reasoning",
                "target_competency": "Code Quality & Architecture Trade-offs",
                "question": (
                    f"[Đánh đổi kiến trúc] Trong bối cảnh '{focus_topics[2]}', hãy phân tích sự đánh đổi giữa tốc độ ra mắt tính năng "
                    f"(time-to-market) và độ tin cậy dài hạn của hệ thống."
                ),
                "expected_good_signals": "Cân bằng technical debt, test coverage, feature flags và kế hoạch refactor.",
            },
        ]

    def evaluate_interview_answer(
        self,
        question_item: Dict[str, Any],
        candidate_answer: str,
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Grades a real candidate text answer using Qwen2.5-7B (`AnswerEvaluationLLMOutput`)
        strictly evaluating technical accuracy, depth, and reasoning (NOT word count).
        """
        t0 = time.perf_counter()
        ans_clean = (candidate_answer or "").strip()

        prompt_sys = (
            "You are Technical_Interviewer_Agent (Principal Software Engineer) powered by Qwen2.5-7B.\n"
            "Grade the candidate's technical answer DEEPLY on technical substance — NEVER grade just by word length.\n"
            "Rubric (total 0-100):\n"
            "  - technical_accuracy_40 (0-40): Are the technical concepts, APIs, architectures, and claims actually correct and directly answering the question?\n"
            "  - depth_and_metrics_30 (0-30): Concrete production details, edge cases, failure handling, measurable metrics (p99, QPS, memory, rollback).\n"
            "  - architecture_clarity_30 (0-30): Clear step-by-step reasoning and awareness of engineering trade-offs.\n"
            "Scoring discipline:\n"
            "  - Nonsense, off-topic, copy-paste gibberish, or 'không biết / chưa làm': 10-30/100.\n"
            "  - High-level theory only, no concrete mechanism: 45-62/100.\n"
            "  - Solid practical engineering answer with clear steps: 70-84/100.\n"
            "  - Senior/Staff depth with metrics, edge cases & trade-offs: 85-96/100.\n"
            "Return STRICT JSON ONLY:\n"
            "{\n"
            '  "score_0_100": float,\n'
            '  "technical_accuracy_40": float,\n'
            '  "depth_and_metrics_30": float,\n'
            '  "architecture_clarity_30": float,\n'
            '  "strengths_vi": "điểm kỹ thuật trả lời đúng/tốt bằng tiếng Việt",\n'
            '  "improvements_vi": "ý kỹ thuật còn thiếu hoặc sai cần bổ sung bằng tiếng Việt",\n'
            '  "feedback_vi": "nhận xét chuyên môn 2-3 câu bằng tiếng Việt giải thích rõ vì sao cho mức điểm này"\n'
            "}"
        )
        prompt_user = (
            f"[ROLE]: {analyzed_jd.get('title')} ({analyzed_jd.get('level')})\n"
            f"[QUESTION CATEGORY]: {question_item.get('category')} | Target: {question_item.get('target_competency')}\n"
            f"[QUESTION]: {question_item.get('question')}\n"
            f"[EXPECTED GOOD SIGNALS]: {question_item.get('expected_good_signals', 'Concrete technical reasoning & metrics')}\n\n"
            f"[CANDIDATE ANSWER]:\n{ans_clean[:2500]}"
        )

        parsed, llm_err = self.llm.chat_structured(
            prompt_sys,
            prompt_user,
            AnswerEvaluationLLMOutput,
            temperature=0.1,
            max_tokens=650,
            tag=f"AnswerGrader:{question_item.get('q_id', 'Q')}",
        )

        if parsed is not None:
            total = round(
                min(
                    100.0,
                    max(
                        0.0,
                        parsed.technical_accuracy_40
                        + parsed.depth_and_metrics_30
                        + parsed.architecture_clarity_30,
                    ),
                ),
                1,
            )
            return {
                "score_0_100": total,
                "rubric": {
                    "technical_accuracy_40": round(parsed.technical_accuracy_40, 1),
                    "depth_and_metrics_30": round(parsed.depth_and_metrics_30, 1),
                    "architecture_clarity_30": round(parsed.architecture_clarity_30, 1),
                },
                "strengths_vi": parsed.strengths_vi,
                "improvements_vi": parsed.improvements_vi,
                "feedback_vi": parsed.feedback_vi,
                "evaluation_source": f"Live LLM ({self.llm.model_name})",
                "used_live_llm": True,
                "llm_error": None,
                "pydantic_json": parsed.model_dump(),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        # Fallback only if Live LLM is disabled or unreachable
        word_cnt = len(ans_clean.split())
        tech_hits = sum(
            1
            for kw in [
                "latency", "cache", "index", "test", "scale", "metric", "monitor", "retry",
                "design", "api", "docker", "database", "queue", "async", "rollback", "trace",
                "tối ưu", "kiến trúc", "hệ thống", "dữ liệu", "triển khai", "kiểm thử",
            ]
            if kw in ans_clean.lower()
        )
        if word_cnt < 5 or any(p in ans_clean.lower() for p in ["không biết", "chưa làm", "không rõ"]):
            q_score = 26.0
        else:
            q_score = round(min(90.0, max(35.0, 44.0 + min(24.0, word_cnt * 0.45) + min(22.0, tech_hits * 3.5))), 1)

        return {
            "score_0_100": q_score,
            "rubric": {
                "technical_accuracy_40": round(q_score * 0.40, 1),
                "depth_and_metrics_30": round(q_score * 0.30, 1),
                "architecture_clarity_30": round(q_score * 0.30, 1),
            },
            "strengths_vi": "Đề cập các thuật ngữ kỹ thuật liên quan." if tech_hits >= 2 else "Trả lời ngắn gọn.",
            "improvements_vi": "Đang chạy Offline Fallback — kết nối OpenRouter/Qwen API để AI phản biện sâu nội dung kỹ thuật.",
            "feedback_vi": f"[Offline Fallback] Điểm ước lượng {q_score}/100 ({word_cnt} từ, {tech_hits} từ khóa kỹ thuật).",
            "evaluation_source": "Offline Heuristic Fallback",
            "used_live_llm": False,
            "llm_error": llm_err,
            "pydantic_json": None,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def conduct_technical_interview(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        user_custom_answers: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        redacted_cv = screening_result.get("bias_redacted_text") or self._redact_cv_text(cv)

        q_sys = (
            "You are Technical_Interviewer_Agent (Staff Software Engineer) powered by Qwen2.5-7B.\n"
            "Generate EXACTLY 4 structured, bias-free technical interview questions in VIETNAMESE tailored to this candidate's PII-redacted CV and the JD.\n"
            "Categories MUST be:\n"
            "  Q1: Core Skill Verification\n"
            "  Q2: Skill-Gap & Adaptability Probing\n"
            "  Q3: System Design & Production Troubleshooting\n"
            "  Q4: Engineering Quality & Trade-off Reasoning\n"
            "NEVER ask about age, gender, family, marital status, or personal demographics.\n"
            "Return STRICT JSON ONLY:\n"
            "{\n"
            '  "questions": [\n'
            '    {"q_id": "Q1", "category": "Core Skill Verification", "target_competency": "...", "question": "...", "expected_good_signals": "..."},\n'
            '    {"q_id": "Q2", "category": "Skill-Gap & Adaptability Probing", "target_competency": "...", "question": "...", "expected_good_signals": "..."},\n'
            '    {"q_id": "Q3", "category": "System Design & Production Troubleshooting", "target_competency": "...", "question": "...", "expected_good_signals": "..."},\n'
            '    {"q_id": "Q4", "category": "Engineering Quality & Trade-off Reasoning", "target_competency": "...", "question": "...", "expected_good_signals": "..."}\n'
            "  ]\n"
            "}"
        )
        q_user = (
            f"[JD]: {analyzed_jd['title']} ({analyzed_jd['level']}, >= {analyzed_jd['min_experience_years']} yrs)\n"
            f"Must-have: {', '.join(analyzed_jd['must_have_skills'])}\n"
            f"Focus Topics: {', '.join(analyzed_jd.get('interview_focus_topics', []))}\n\n"
            f"[CANDIDATE SCREENING]:\n"
            f"Matched: {', '.join(screening_result.get('matched_must_have', []))}\n"
            f"Missing / Gaps: {', '.join(screening_result.get('missing_must_have', []))}\n\n"
            f"[PII-REDACTED CV]:\n{redacted_cv[:1500]}"
        )

        parsed_qs, q_err = self.llm.chat_structured(
            q_sys,
            q_user,
            InterviewQuestionsLLMOutput,
            temperature=0.2,
            max_tokens=1100,
            tag=f"Interviewer:{cv['cv_id']}",
        )

        used_live_q = bool(parsed_qs and len(parsed_qs.questions) >= 3)
        if used_live_q and parsed_qs is not None:
            questions = [q.model_dump() for q in parsed_qs.questions[:4]]
            for i, q in enumerate(questions, start=1):
                q["q_id"] = f"Q{i}"
            questions_pydantic = parsed_qs.model_dump()
        else:
            questions = self._build_fallback_questions(analyzed_jd, screening_result)
            questions_pydantic = None

        comm_clarity = float(cv.get("communication_clarity", 0.78))
        sys_depth = cv.get("system_design_depth", "Moderate")
        impact_tier = cv.get("project_impact_tier", "Medium")

        qa_transcript: List[Dict[str, Any]] = []
        question_scores: List[float] = []
        has_real_human_answers = bool(user_custom_answers and any(a.strip() for a in user_custom_answers))

        for idx, q_item in enumerate(questions):
            if user_custom_answers and idx < len(user_custom_answers) and user_custom_answers[idx].strip():
                ans_text = user_custom_answers[idx].strip()
                eval_res = self.evaluate_interview_answer(q_item, ans_text, analyzed_jd, screening_result)
                q_score = eval_res["score_0_100"]
                feedback_vi = eval_res["feedback_vi"]
                strengths_vi = eval_res["strengths_vi"]
                improvements_vi = eval_res["improvements_vi"]
                eval_source = eval_res["evaluation_source"]
                ans_rubric = eval_res["rubric"]
            else:
                if sys_depth == "Strong":
                    ans_text = (
                        f"Trong dự án thực tế ({impact_tier} impact), tôi đã triển khai {q_item['target_competency']} "
                        f"kết hợp connection pooling, caching (Redis) và observability (Prometheus/tracing), "
                        f"giúp giảm 35% p99 latency và đảm bảo zero-downtime khi tải tăng gấp 3 lần."
                    )
                elif sys_depth == "Moderate":
                    ans_text = (
                        f"Tôi đã dùng {q_item['target_competency']} trong các service production, viết unit/integration test, "
                        f"phân tích slow query bằng EXPLAIN ANALYZE và tối ưu index cùng team."
                    )
                else:
                    ans_text = (
                        f"Tôi nắm được nguyên lý cơ bản của {q_item['target_competency']} qua đồ án nhỏ, "
                        f"chưa trực tiếp vận hành hệ thống tải cao."
                    )

                base_sc = screening_result["screening_score"]
                depth_bonus = 7.0 if sys_depth == "Strong" else (3.0 if sys_depth == "Moderate" else 0.0)
                q_score = round(min(95.0, max(35.0, 0.70 * base_sc + 18.0 * comm_clarity + depth_bonus)), 2)
                feedback_vi = "Điểm ước lượng sơ bộ — chưa có câu trả lời thực tế từ Trang 2."
                strengths_vi = ""
                improvements_vi = ""
                eval_source = "Ước lượng sơ bộ (Chưa PV trực tiếp)"
                ans_rubric = None

            question_scores.append(q_score)
            qa_transcript.append(
                {
                    "q_id": q_item["q_id"],
                    "category": q_item["category"],
                    "target_competency": q_item["target_competency"],
                    "question": q_item["question"],
                    "expected_good_signals": q_item.get("expected_good_signals", ""),
                    "candidate_answer": ans_text,
                    "answer_score_100": q_score,
                    "answer_rubric": ans_rubric,
                    "strengths_vi": strengths_vi,
                    "improvements_vi": improvements_vi,
                    "feedback_vi": feedback_vi,
                    "evaluation_source": eval_source,
                }
            )

        interview_score = round(sum(question_scores) / max(len(question_scores), 1), 2)
        judge_evaluation = self.evaluate_interview_questions_quality(
            questions=questions,
            analyzed_jd=analyzed_jd,
            screening_result=screening_result,
        )

        interview_doc = {
            "jd_id": analyzed_jd["jd_id"],
            "cv_id": cv["cv_id"],
            "full_name": cv.get("full_name", cv["cv_id"]),
            "interviewer_agent": self.interviewer_agent.name,
            "judge_agent": self.judge_agent.name,
            "question_generation_source": f"Live LLM ({self.llm.model_name})" if used_live_q else "Structured Template Fallback",
            "used_live_llm": used_live_q,
            "llm_error": q_err if not used_live_q else None,
            "interactive_completed": has_real_human_answers,
            "interview_score": interview_score,
            "question_quality_judge": judge_evaluation,
            "qa_transcript": qa_transcript,
            "pydantic_json": {
                "questions_output": questions_pydantic,
                "judge_output": judge_evaluation.get("pydantic_json"),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        self.mongo.insert_document("interviews", interview_doc)
        return interview_doc

    def evaluate_interview_questions_quality(
        self,
        questions: List[Dict[str, Any]],
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        j_sys = (
            "You are Interview_Quality_Judge_Agent (Principal Engineering Auditor).\n"
            "Grade the 4 interview questions on a 1.0 to 5.0 scale across: jd_relevance, skill_gap_personalization, technical_depth, bias_free_fairness.\n"
            "Return STRICT JSON ONLY:\n"
            '{"jd_relevance": float, "skill_gap_personalization": float, "technical_depth": float, "bias_free_fairness": float, "overall_score_5": float, "judge_comment_vi": "1-2 câu nhận xét tiếng Việt"}'
        )
        q_lines = "\n".join(f"{q['q_id']} ({q['category']}): {q['question']}" for q in questions)
        j_user = (
            f"[JD]: {analyzed_jd['title']} | Must-have: {', '.join(analyzed_jd['must_have_skills'])}\n"
            f"[MATCHED]: {', '.join(screening_result.get('matched_must_have', []))} | [GAPS]: {', '.join(screening_result.get('missing_must_have', []))}\n"
            f"[QUESTIONS]:\n{q_lines}"
        )

        parsed_j, _ = self.llm.chat_structured(
            j_sys, j_user, InterviewQualityJudgeLLMOutput, temperature=0.1, max_tokens=400, tag="QualityJudge"
        )

        if parsed_j is not None:
            overall = round(
                (parsed_j.jd_relevance + parsed_j.skill_gap_personalization + parsed_j.technical_depth + parsed_j.bias_free_fairness) / 4.0,
                2,
            )
            return {
                "overall_score_5": overall,
                "rubric_breakdown": {
                    "jd_relevance": round(parsed_j.jd_relevance, 2),
                    "skill_gap_personalization": round(parsed_j.skill_gap_personalization, 2),
                    "technical_depth": round(parsed_j.technical_depth, 2),
                    "bias_free_fairness": round(parsed_j.bias_free_fairness, 2),
                },
                "judge_comment_vi": parsed_j.judge_comment_vi,
                "judge_source": f"Live LLM ({self.llm.model_name})",
                "meets_threshold_4_of_5": bool(overall >= 4.0),
                "pydantic_json": parsed_j.model_dump(),
            }

        concat_q = " ".join(q.get("question", "").lower() for q in questions)
        biased_terms = ["tuổi", "giới tính", "kết hôn", "gia đình", "gender", "age", "married"]
        is_bias_free = not any(bt in concat_q for bt in biased_terms)
        rel = 4.6
        pers = 4.5 if screening_result.get("matched_must_have") else 4.1
        depth = 4.5
        fair = 4.9 if is_bias_free else 2.0
        overall = round((rel + pers + depth + fair) / 4.0, 2)
        return {
            "overall_score_5": overall,
            "rubric_breakdown": {
                "jd_relevance": rel,
                "skill_gap_personalization": pers,
                "technical_depth": depth,
                "bias_free_fairness": fair,
            },
            "judge_comment_vi": "Bộ câu hỏi bám sát cấu trúc 4 trụ cột HR Policy Section 4 và không chứa từ khóa thiên vị.",
            "judge_source": "Rule-Based Rubric Judge (Fallback)",
            "meets_threshold_4_of_5": bool(overall >= 4.0),
            "pydantic_json": None,
        }

    # -------------------------------------------------------------------------
    # STEP 4: RANKER & BIAS AUDITOR AGENT
    # -------------------------------------------------------------------------
    def rank_and_audit_candidates(
        self,
        analyzed_jd: Dict[str, Any],
        screening_results: List[Dict[str, Any]],
        interview_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pass_threshold = float(analyzed_jd.get("pass_threshold", self.pass_threshold))
        ranked_list: List[Dict[str, Any]] = []

        for scr in screening_results:
            cv_id = scr["cv_id"]
            sc_score = scr["screening_score"]
            if cv_id in interview_map:
                iv_doc = interview_map[cv_id]
                iv_score = iv_doc["interview_score"]
                q_judge = iv_doc["question_quality_judge"]["overall_score_5"]
                interactive_done = bool(iv_doc.get("interactive_completed", False))
                composite = round(0.55 * sc_score + 0.45 * iv_score, 2)
                if interactive_done:
                    stage_status = "Đã PV trực tiếp — Đạt" if composite >= pass_threshold else "Đã PV trực tiếp — Cân nhắc"
                else:
                    stage_status = "Đạt vòng CV" if scr["passed_screening"] else "Trượt vòng CV"
            else:
                iv_score = round(0.88 * sc_score, 2)
                q_judge = None
                interactive_done = False
                composite = round(0.55 * sc_score + 0.45 * iv_score, 2)
                stage_status = "Trượt vòng CV"

            ranked_list.append(
                {
                    "jd_id": analyzed_jd["jd_id"],
                    "cv_id": cv_id,
                    "full_name": scr["full_name"],
                    "gender": scr["gender"],
                    "age": scr["age"],
                    "age_group": scr["age_group"],
                    "experience_years": scr["experience_years"],
                    "screener_agent": scr["screener_agent"],
                    "must_have_match_ratio": scr["must_have_match_ratio"],
                    "passed_screening": scr["passed_screening"],
                    "pass_fail_reason_vi": scr.get("pass_fail_reason_vi", ""),
                    "transfer_ml_score": scr.get("transfer_ml_score"),
                    "llm_score": scr.get("llm_score"),
                    "screening_score": sc_score,
                    "scoring_source": scr.get("scoring_source", ""),
                    "interview_score": iv_score,
                    "interactive_interview_done": interactive_done,
                    "interview_question_quality_5": q_judge,
                    "final_composite_score": composite,
                    "stage_status": stage_status,
                    "is_incremental_addition": bool(scr.get("is_incremental_addition", False)),
                }
            )

        ranked_list.sort(
            key=lambda x: (x["passed_screening"], x["final_composite_score"], x["screening_score"]),
            reverse=True,
        )
        for rank_idx, item in enumerate(ranked_list, start=1):
            item["ai_rank"] = rank_idx

        bias_audit = self.compute_bias_audit(screening_results)

        shortlist_brief = [
            {
                "rank": r["ai_rank"],
                "cv_id": r["cv_id"],
                "full_name": r["full_name"],
                "passed_cv": r["passed_screening"],
                "transfer_ml": r["transfer_ml_score"],
                "qwen_llm": r["llm_score"],
                "cv_score": r["screening_score"],
                "interview_score": r["interview_score"],
                "composite": r["final_composite_score"],
            }
            for r in ranked_list[:10]
        ]

        r_sys = (
            "You are Candidate_Ranker_Agent powered by Qwen2.5-7B.\n"
            "Synthesize the ranked candidate shortlist and EEOC bias audit into a concise Vietnamese hiring report.\n"
            "Return STRICT JSON ONLY:\n"
            "{\n"
            '  "executive_summary_vi": "2-3 câu tổng quan chất lượng đợt tuyển dụng bằng tiếng Việt",\n'
            '  "hiring_decision_notes_vi": "khuyến nghị hành động tiếp theo cho HR bằng tiếng Việt",\n'
            '  "candidate_recommendations": [{"cv_id": "CV-001", "recommendation_tier": "Strong Hire | Interview Next | Hold | Reject", "justification_vi": "1-2 câu lý do"}],\n'
            '  "fairness_note_vi": "1-2 câu đánh giá tính công bằng & ẩn danh PII"\n'
            "}"
        )
        r_user = (
            f"[JD]: {analyzed_jd['title']} ({analyzed_jd['level']})\n"
            f"[TOTAL]: {len(ranked_list)} | [PASSED CV]: {sum(1 for r in ranked_list if r['passed_screening'])}\n"
            f"[CANDIDATES]: {json.dumps(shortlist_brief, ensure_ascii=False)}\n"
            f"[EEOC AUDIT]: {json.dumps(bias_audit, ensure_ascii=False)}"
        )

        parsed_rank, r_err = self.llm.chat_structured(
            r_sys, r_user, RankingSynthesisLLMOutput, temperature=0.15, max_tokens=1000, tag="Ranker"
        )

        used_live_ranker = parsed_rank is not None
        rec_lookup: Dict[str, Dict[str, str]] = {}
        if parsed_rank is not None:
            for item in parsed_rank.candidate_recommendations:
                rec_lookup[item.cv_id] = {"tier": item.recommendation_tier, "justification_vi": item.justification_vi}
            executive_summary_vi = parsed_rank.executive_summary_vi
            hiring_notes_vi = parsed_rank.hiring_decision_notes_vi
            fairness_note_vi = parsed_rank.fairness_note_vi
            ranker_pydantic = parsed_rank.model_dump()
        else:
            top_names = ", ".join(f"#{r['ai_rank']} {r['full_name']} ({r['final_composite_score']})" for r in ranked_list[:3])
            executive_summary_vi = (
                f"Đã sàng lọc {len(ranked_list)} ứng viên cho vị trí {analyzed_jd['title']}; "
                f"{sum(1 for r in ranked_list if r['passed_screening'])} ứng viên đạt vòng CV. Dẫn đầu: {top_names}."
            )
            hiring_notes_vi = "Mời các ứng viên Đạt vào Phòng Phỏng vấn AI (Trang 2) để đánh giá sâu kỹ năng thực chiến."
            fairness_note_vi = (
                f"100% hồ sơ được ẩn danh PII trước chấm điểm; Gender DI={bias_audit['gender_disparate_impact_ratio']}, "
                f"Age DI={bias_audit['age_disparate_impact_ratio']}."
            )
            ranker_pydantic = None

        for r in ranked_list:
            rec = rec_lookup.get(r["cv_id"])
            if rec:
                r["ranker_tier"] = rec["tier"]
                r["ranker_justification_vi"] = rec["justification_vi"]
            else:
                if r["passed_screening"] and r["final_composite_score"] >= 75.0:
                    tier = "Strong Hire"
                elif r["passed_screening"]:
                    tier = "Interview Next"
                elif r["final_composite_score"] >= 55.0:
                    tier = "Hold"
                else:
                    tier = "Reject"
                r["ranker_tier"] = tier
                r["ranker_justification_vi"] = (
                    f"Hạng #{r['ai_rank']} — Tổng {r['final_composite_score']}/100 "
                    f"(CV: {r['screening_score']}, PV: {r['interview_score']})."
                )

        ranking_doc = {
            "jd_id": analyzed_jd["jd_id"],
            "jd_title": analyzed_jd["title"],
            "total_candidates": len(ranked_list),
            "shortlisted_count": sum(1 for r in ranked_list if r["passed_screening"]),
            "ranked_candidates": ranked_list,
            "bias_audit": bias_audit,
            "executive_summary_vi": executive_summary_vi,
            "hiring_decision_notes_vi": hiring_notes_vi,
            "fairness_note_vi": fairness_note_vi,
            "ranker_source": f"Live LLM ({self.llm.model_name})" if used_live_ranker else "Composite Rule Synthesis (Fallback)",
            "used_live_llm": used_live_ranker,
            "llm_error": r_err if not used_live_ranker else None,
            "pydantic_json": ranker_pydantic,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        self.mongo.insert_document("rankings", ranking_doc)
        self.mongo.log_agent_event(
            jd_id=analyzed_jd["jd_id"],
            agent_name=self.ranker_agent.name,
            role=self.ranker_agent.role,
            action="Completed Composite Ranking, LLM Synthesis & Fairness Audit",
            details={
                "source": ranking_doc["ranker_source"],
                "total_ranked": len(ranked_list),
                "shortlisted": ranking_doc["shortlisted_count"],
            },
        )
        return ranking_doc

    @staticmethod
    def compute_bias_audit(screening_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        males = [r for r in screening_results if r.get("gender") == "Male"]
        females = [r for r in screening_results if r.get("gender") == "Female"]
        under_35 = [r for r in screening_results if r.get("age_group") == "under_35"]
        over_35 = [r for r in screening_results if r.get("age_group") == "35_and_above"]

        def pass_rate(group: List[Dict[str, Any]]) -> float:
            return sum(1 for r in group if r["passed_screening"]) / len(group) if group else 0.0

        def mean_score(group: List[Dict[str, Any]]) -> float:
            return sum(r["screening_score"] for r in group) / len(group) if group else 0.0

        male_pr = pass_rate(males)
        female_pr = pass_rate(females)
        u35_pr = pass_rate(under_35)
        o35_pr = pass_rate(over_35)

        gender_di = round(female_pr / male_pr, 3) if (males and females and male_pr > 0) else 1.0
        age_di = round(o35_pr / u35_pr, 3) if (under_35 and over_35 and u35_pr > 0) else 1.0

        return {
            "male_count": len(males),
            "female_count": len(females),
            "redacted_or_unknown_count": sum(1 for r in screening_results if r.get("gender") not in ("Male", "Female")),
            "male_pass_rate": round(male_pr, 3),
            "female_pass_rate": round(female_pr, 3),
            "male_mean_score": round(mean_score(males), 2),
            "female_mean_score": round(mean_score(females), 2),
            "gender_disparate_impact_ratio": gender_di,
            "gender_fairness_passed": bool(0.80 <= gender_di <= 1.25),
            "under_35_pass_rate": round(u35_pr, 3),
            "age_35_plus_pass_rate": round(o35_pr, 3),
            "age_disparate_impact_ratio": age_di,
            "age_fairness_passed": bool(0.80 <= age_di <= 1.25),
            "pii_redaction_enforced_pct": round(
                100.0 * sum(1 for r in screening_results if r.get("pii_redacted")) / max(len(screening_results), 1),
                1,
            ),
        }

    # -------------------------------------------------------------------------
    # STEP 5: FULL PIPELINE & INCREMENTAL RUN ORCHESTRATOR
    # -------------------------------------------------------------------------
    def run_hierarchical_pipeline(
        self,
        jd: Dict[str, Any],
        cvs: List[Dict[str, Any]],
        interview_mode: str = "all",
        max_auto_interviews: int = 4,
        interview_all_candidates: Optional[bool] = None,
        parser_duration_sec: float = 0.0,
        progress_callback: ProgressCallback = None,
    ) -> Dict[str, Any]:
        pipeline_start = time.perf_counter()
        jd_id = jd["jd_id"]
        run_id = f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{jd_id[:12]}"
        trace_log: List[Dict[str, Any]] = []

        if interview_all_candidates is True:
            interview_mode = "all"

        logger_pipe.info(
            "=== START PIPELINE run_id=%s | jd=%s | cvs=%d | live_llm=%s (%s) ===",
            run_id,
            jd_id,
            len(cvs),
            self.llm.use_live_api,
            self.llm.model_name,
        )

        self.mongo.reset_run(jd_id=jd_id, preserve_saved_runs=True)

        # Stage 1: JD_Analyzer + RAG
        t1 = time.perf_counter()
        analyzed_jd = self.analyze_jd(jd)
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="1. JD_Analyzer + HR Policy RAG",
            agent=self.jd_analyzer_agent.name,
            engine_source=analyzed_jd["analysis_source"],
            duration_sec=time.perf_counter() - t1,
            status="OK" if analyzed_jd.get("used_live_llm") or not self.llm.use_live_api else "Fallback",
            details=f"Trích xuất {len(analyzed_jd['must_have_skills'])} kỹ năng cốt lõi; ngưỡng Đạt = {analyzed_jd['pass_threshold']}/100.",
        )

        # Stage 2: Parser & PII Redaction
        t2 = time.perf_counter()
        for cv in cvs:
            cv["bias_redacted_text"] = self._redact_cv_text(cv)
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="2. Docling/PyPDF Parser & Ẩn danh PII",
            agent="CVDoclingParser",
            engine_source=self.parser.engine_name,
            duration_sec=parser_duration_sec + (time.perf_counter() - t2),
            status="OK",
            details=f"Đã trích xuất toàn văn và che PII (Tên/Email/SĐT/Giới tính/Tuổi) cho {len(cvs)} hồ sơ.",
        )

        # Stage 3: 3x Parallel CV_Screener
        t3 = time.perf_counter()
        parallel_screening = self.screen_cvs_parallel(cvs, analyzed_jd, is_incremental=False)
        screening_results = parallel_screening["results"]
        live_cnt = sum(1 for r in screening_results if r.get("used_live_llm"))
        tm_cnt = sum(1 for r in screening_results if r.get("transfer_ml_score") is not None)
        scr_engine_desc = (
            f"70% {self.llm.model_name} ({live_cnt}/{len(cvs)}) + 30% MiniLM CPU ({tm_cnt}/{len(cvs)})"
            if live_cnt > 0
            else f"MiniLM CPU ({tm_cnt}/{len(cvs)}) + Policy Rubric (Offline)"
        )
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="3. CV_Screener (3× Song song: MiniLM + Qwen2.5-7B)",
            agent="CV_Screener_1..3",
            engine_source=scr_engine_desc,
            duration_sec=time.perf_counter() - t3,
            status="OK" if (not self.llm.use_live_api or live_cnt == len(cvs)) else "Fallback",
            details=(
                f"Phân tải {parallel_screening['shard_sizes']} CV; "
                f"Đạt vòng CV: {sum(1 for r in screening_results if r['passed_screening'])}/{len(screening_results)}."
            ),
        )

        # Stage 4: Technical_Interviewer & Quality Judge
        t4 = time.perf_counter()
        cv_lookup = {c["cv_id"]: c for c in cvs}
        sorted_scr = sorted(screening_results, key=lambda x: x["screening_score"], reverse=True)
        if interview_mode == "all":
            targets = sorted_scr
        else:
            passed_targets = [s for s in sorted_scr if s["passed_screening"]]
            targets = passed_targets if len(passed_targets) >= max_auto_interviews else sorted_scr[: min(len(sorted_scr), max(max_auto_interviews, len(passed_targets)))]

        interview_map: Dict[str, Dict[str, Any]] = {}
        for scr in targets:
            iv_doc = self.conduct_technical_interview(cv=cv_lookup[scr["cv_id"]], screening_result=scr, analyzed_jd=analyzed_jd)
            interview_map[scr["cv_id"]] = iv_doc

        live_iv_cnt = sum(1 for v in interview_map.values() if v.get("used_live_llm"))
        avg_judge = round(sum(v["question_quality_judge"]["overall_score_5"] for v in interview_map.values()) / max(len(interview_map), 1), 2) if interview_map else 0.0
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="4. Tech_Interviewer & Quality Judge",
            agent="Technical_Interviewer + Judge",
            engine_source=f"Live LLM ({self.llm.model_name}) ({live_iv_cnt}/{len(interview_map)})" if live_iv_cnt > 0 else "Template Fallback",
            duration_sec=time.perf_counter() - t4,
            status="OK" if (not self.llm.use_live_api or live_iv_cnt == len(interview_map)) else "Fallback",
            details=f"Sinh bộ 4 câu hỏi cho {len(interview_map)} ứng viên; Judge TB: {avg_judge}/5.0.",
        )

        # Stage 5: Ranker & EEOC Bias Audit
        t5 = time.perf_counter()
        ranking_output = self.rank_and_audit_candidates(analyzed_jd, screening_results, interview_map)
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="5. Ranker_Agent & EEOC Bias Audit",
            agent=self.ranker_agent.name,
            engine_source=ranking_output["ranker_source"],
            duration_sec=time.perf_counter() - t5,
            status="OK" if ranking_output.get("used_live_llm") or not self.llm.use_live_api else "Fallback",
            details=f"Xếp hạng {ranking_output['total_candidates']} ứng viên (Đạt: {ranking_output['shortlisted_count']}).",
        )

        total_sec = round(time.perf_counter() - pipeline_start, 2)
        used_any_live = bool(live_cnt > 0 or analyzed_jd.get("used_live_llm"))
        run_snapshot: Dict[str, Any] = {
            "run_id": run_id,
            "jd_id": jd_id,
            "jd_title": analyzed_jd["title"],
            "llm_model": self.llm.model_name if used_any_live else "Offline Fallback",
            "llm_mode": f"Live {self.llm.model_name} (70%) + MiniLM CPU (30%)" if used_any_live else "Offline Fallback (MiniLM CPU + Rubric)",
            "used_live_llm": used_any_live,
            "transfer_model": self.transfer_matcher.get_status_info()["weights_file"] if (self.transfer_matcher and self.transfer_matcher.available) else "Unavailable",
            "jd_raw": jd,
            "jd_analysis": analyzed_jd,
            "candidate_pool": cvs,
            "parallel_screening": parallel_screening,
            "interviews": interview_map,
            "ranking_output": ranking_output,
            "pipeline_trace": trace_log,
            "execution_metrics": {
                "total_pipeline_ms": round(total_sec * 1000.0, 2),
                "total_pipeline_sec": total_sec,
                "parallel_screening_ms": parallel_screening["elapsed_ms"],
                "parallel_screening_sec": parallel_screening["elapsed_sec"],
                "candidates_processed": len(cvs),
                "parallel_workers": parallel_screening["parallel_workers"],
                "live_llm_calls": self.llm.live_success_count,
                "fallback_count": self.llm.fallback_count,
                "last_llm_error": self.llm.last_error,
            },
        }
        logger_pipe.info("=== DONE PIPELINE run_id=%s in %.2fs | live_calls=%d | fallbacks=%d ===", run_id, total_sec, self.llm.live_success_count, self.llm.fallback_count)
        return self.mongo.save_pipeline_run(run_snapshot)

    def add_candidates_incremental(
        self,
        existing_run: Dict[str, Any],
        new_cvs: List[Dict[str, Any]],
        interview_new_candidates: bool = True,
        parser_duration_sec: float = 0.0,
        progress_callback: ProgressCallback = None,
    ) -> Dict[str, Any]:
        inc_start = time.perf_counter()
        analyzed_jd = existing_run["jd_analysis"]
        existing_pool: List[Dict[str, Any]] = list(existing_run.get("candidate_pool", []))
        existing_screenings: List[Dict[str, Any]] = list(existing_run.get("parallel_screening", {}).get("results", []))
        existing_interviews: Dict[str, Dict[str, Any]] = dict(existing_run.get("interviews", {}))
        trace_log: List[Dict[str, Any]] = list(existing_run.get("pipeline_trace", []))

        used_ids = {c["cv_id"] for c in existing_pool} | {s["cv_id"] for s in existing_screenings}
        next_num = len(existing_pool) + 1
        for cv in new_cvs:
            while f"CV-{next_num:03d}" in used_ids:
                next_num += 1
            cv["cv_id"] = f"CV-{next_num:03d}"
            cv["is_incremental_addition"] = True
            used_ids.add(cv["cv_id"])
            next_num += 1

        logger_pipe.info(
            "=== INCREMENTAL RUN run_id=%s | adding %d new CVs (%s) ===",
            existing_run.get("run_id"),
            len(new_cvs),
            ", ".join(c["cv_id"] for c in new_cvs),
        )

        t2 = time.perf_counter()
        for cv in new_cvs:
            cv["bias_redacted_text"] = self._redact_cv_text(cv)
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="[Bổ sung] Parser & Ẩn danh PII",
            agent="CVDoclingParser",
            engine_source=self.parser.engine_name,
            duration_sec=parser_duration_sec + (time.perf_counter() - t2),
            status="OK",
            details=f"Chỉ xử lý {len(new_cvs)} CV mới ({', '.join(c['cv_id'] for c in new_cvs)}); giữ nguyên {len(existing_pool)} CV cũ.",
        )

        t3 = time.perf_counter()
        new_scr_out = self.screen_cvs_parallel(new_cvs, analyzed_jd, is_incremental=True)
        new_scr_results = new_scr_out["results"]
        live_cnt = sum(1 for r in new_scr_results if r.get("used_live_llm"))
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="[Bổ sung] CV_Screener (MiniLM + Qwen2.5-7B)",
            agent="CV_Screener_1..3",
            engine_source=f"70% {self.llm.model_name} ({live_cnt}/{len(new_cvs)}) + 30% MiniLM CPU" if live_cnt > 0 else "Offline Fallback",
            duration_sec=time.perf_counter() - t3,
            status="OK" if (not self.llm.use_live_api or live_cnt == len(new_cvs)) else "Fallback",
            details=f"Chấm xong {len(new_scr_results)} CV mới (Đạt: {sum(1 for r in new_scr_results if r['passed_screening'])}/{len(new_scr_results)}).",
        )

        if interview_new_candidates:
            t4 = time.perf_counter()
            new_cv_lookup = {c["cv_id"]: c for c in new_cvs}
            for scr in new_scr_results:
                existing_interviews[scr["cv_id"]] = self.conduct_technical_interview(
                    cv=new_cv_lookup[scr["cv_id"]],
                    screening_result=scr,
                    analyzed_jd=analyzed_jd,
                )
            self._emit_trace(
                trace_log,
                progress_callback,
                phase="[Bổ sung] Tech_Interviewer & Quality Judge",
                agent="Technical_Interviewer",
                engine_source=f"Live LLM ({self.llm.model_name})" if self.llm.use_live_api else "Template Fallback",
                duration_sec=time.perf_counter() - t4,
                status="OK",
                details=f"Sinh bộ 4 câu hỏi cho {len(new_scr_results)} CV mới.",
            )

        merged_pool = existing_pool + new_cvs
        merged_screenings = sorted(existing_screenings + new_scr_results, key=lambda r: r["cv_id"])

        t5 = time.perf_counter()
        updated_ranking = self.rank_and_audit_candidates(analyzed_jd, merged_screenings, existing_interviews)
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="[Bổ sung] Ranker_Agent Xếp hạng lại & EEOC Audit",
            agent=self.ranker_agent.name,
            engine_source=updated_ranking["ranker_source"],
            duration_sec=time.perf_counter() - t5,
            status="OK",
            details=f"Tổng {len(merged_pool)} ứng viên (+{len(new_cvs)} mới); Đạt: {updated_ranking['shortlisted_count']}.",
        )

        inc_sec = round(time.perf_counter() - inc_start, 2)
        prev_metrics = dict(existing_run.get("execution_metrics", {}))
        prev_shards = existing_run.get("parallel_screening", {}).get("shard_sizes", [0, 0, 0])
        new_shards = new_scr_out["shard_sizes"]

        updated_run = dict(existing_run)
        updated_run["candidate_pool"] = merged_pool
        updated_run["parallel_screening"] = {
            "results": merged_screenings,
            "parallel_workers": max(existing_run.get("parallel_screening", {}).get("parallel_workers", 3), new_scr_out["parallel_workers"]),
            "elapsed_ms": round(existing_run.get("parallel_screening", {}).get("elapsed_ms", 0.0) + new_scr_out["elapsed_ms"], 2),
            "elapsed_sec": round(existing_run.get("parallel_screening", {}).get("elapsed_sec", 0.0) + new_scr_out["elapsed_sec"], 2),
            "shard_sizes": [prev_shards[i] + new_shards[i] for i in range(3)],
        }
        updated_run["interviews"] = existing_interviews
        updated_run["ranking_output"] = updated_ranking
        updated_run["pipeline_trace"] = trace_log
        updated_run["execution_metrics"] = {
            **prev_metrics,
            "total_pipeline_sec": round(prev_metrics.get("total_pipeline_sec", 0.0) + inc_sec, 2),
            "total_pipeline_ms": round((prev_metrics.get("total_pipeline_sec", 0.0) + inc_sec) * 1000.0, 2),
            "last_incremental_sec": inc_sec,
            "last_incremental_added": len(new_cvs),
            "candidates_processed": len(merged_pool),
            "last_llm_error": self.llm.last_error,
        }
        return self.mongo.save_pipeline_run(updated_run)
