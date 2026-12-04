"""
Hierarchical Multi-Agent HR Recruitment Pipeline — High-Speed Qwen2.5-72B + Local CPU Transfer Learning MiniLM.

Architecture:
    HR_Pipeline_Manager (Hierarchical Orchestrator + BackgroundPipelineJob + Graceful Cancel)
      ├── JD_Analyzer_Agent       (Qwen2.5-72B + HR Policy RAG + In-Memory Cache -> JDAnalysisLLMOutput)
      ├── CV_Screener_Agent x N   (ThreadPoolExecutor 1..10 workers, keep-alive pooling, Blind PII Redaction ->
      │                            LLM% Qwen2.5-72B Rubric 40/30/20/10 + Transfer% Calibrated MiniLM CPU)
      ├── Technical_Interviewer   (Parallel Qwen2.5-72B: 1-shot Questions OR 1-shot Unified Auto-Interview
      │                            (Questions + CV-faithful Answers + 3-Criterion Rubric in 1 single LLM call))
      ├── Interview_Quality_Judge (Fast Rule-Based Rubric Judge 0.00s by default; optional LLM Judge)
      └── Candidate_Ranker        (Configurable CV/PV Composite + Qwen2.5-72B Executive Synthesis + EEOC Bias Audit)

All steps, HTTP status codes, OpenRouter timings, and fallback tracebacks are logged to `logs/app.log`.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel
import requests
from requests.adapters import HTTPAdapter

from src.agents.schemas import (
    AnswerEvaluationLLMOutput,
    BatchAutoAnswerLLMOutput,
    CVScreeningLLMOutput,
    InterviewQualityJudgeLLMOutput,
    InterviewQuestionsLLMOutput,
    JDAnalysisLLMOutput,
    RankingSynthesisLLMOutput,
    UnifiedAutoInterviewLLMOutput,
)
from src.config import DEFAULT_QWEN_MODEL, get_settings, normalize_chat_completions_url
from src.database.mongo_state import SharedMongoState
from src.logger import get_logger
from src.models.transfer_matcher_inference import MiniLMTransferMatcher
from src.parsers.cv_docling_parser import (
    CVDoclingParser,
    DEFAULT_PII_FIELDS,
    detect_primary_domain,
)
from src.rag.policy_rag import HRPolicyRAG

TModel = TypeVar("TModel", bound=BaseModel)
ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]
PartialResultCallback = Optional[Callable[[Dict[str, Any]], None]]

logger_api = get_logger("QwenAPI")
logger_pipe = get_logger("Pipeline")

# Process-level thread-safe cache for JD analysis (makes repeated runs on the same JD instant: 0.00s)
_JD_CACHE_LOCK = threading.Lock()
_JD_ANALYSIS_CACHE: Dict[str, Dict[str, Any]] = {}


class Process:
    sequential = "sequential"
    hierarchical = "hierarchical"


@dataclass
class Agent:
    name: str
    role: str
    goal: str
    backstory: str
    llm_model: str = DEFAULT_QWEN_MODEL
    allow_delegation: bool = False
    verbose: bool = True


@dataclass
class Task:
    description: str
    expected_output: str
    agent: Agent
    async_execution: bool = False
    context_tasks: List[str] = field(default_factory=list)


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except Exception:
        return default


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
    Thread-safe OpenAI-compatible client tuned for `qwen/qwen-2.5-72b-instruct` on OpenRouter.
    Features:
    - Persistent HTTP keep-alive connection pool (`HTTPAdapter(pool_connections=24, pool_maxsize=24)`)
    - OpenRouter fast routing (`provider: {"sort": "latency" | "throughput"}`) with safe fallback
    - Cached `_supports_json_mode` detection (never wastes repeated 400/422 retries)
    - Cooperative cancellation (`cancel_event`)
    - Full logging to `logs/app.log`
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        use_live_api: Optional[bool] = None,
        timeout: Optional[int] = None,
        provider_sort: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.model_name = (model_name or settings.qwen_model).strip()
        self.api_key = (api_key if api_key is not None else settings.qwen_api_key).strip()
        self.base_url = normalize_chat_completions_url(
            base_url if base_url is not None else settings.qwen_api_base
        )
        self.timeout = int(timeout if timeout is not None else settings.qwen_timeout)
        self.provider_sort = (
            provider_sort if provider_sort is not None else settings.openrouter_provider_sort
        ).strip().lower()
        if use_live_api is None:
            self.use_live_api = bool(self.api_key and self.base_url)
        else:
            self.use_live_api = bool(use_live_api and self.api_key)

        self._lock = threading.Lock()
        self._supports_json_mode: Optional[bool] = None
        self._supports_provider_routing: Optional[bool] = None
        self.last_error: Optional[str] = None
        self.call_count: int = 0
        self.live_success_count: int = 0
        self.fallback_count: int = 0

        # Thread-safe persistent HTTP keep-alive pool
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=24, pool_maxsize=24)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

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
        max_tokens: int = 500,
        json_mode: bool = False,
        tag: str = "generic",
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[str]:
        if cancel_event is not None and cancel_event.is_set():
            logger_api.info("[%s] Cancelled before POST.", tag)
            return None
        if not self.use_live_api:
            logger_api.info("[%s] Live API disabled -> skipping remote call (Offline mode).", tag)
            return None

        t0 = time.perf_counter()
        is_openrouter = "openrouter.ai" in self.base_url.lower()
        with self._lock:
            self.call_count += 1
            use_json_format = bool(json_mode and self._supports_json_mode is not False)
            use_provider_sort = bool(
                is_openrouter
                and self.provider_sort in ("latency", "throughput")
                and self._supports_provider_routing is not False
            )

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
        if use_json_format:
            payload["response_format"] = {"type": "json_object"}
        if use_provider_sort:
            payload["provider"] = {"sort": self.provider_sort}

        def _post(req_payload: Dict[str, Any]) -> requests.Response:
            return self._session.post(
                self.base_url,
                headers=headers,
                json=req_payload,
                timeout=self.timeout,
            )

        logger_api.info(
            "[%s] POST %s | model=%s | json_mode=%s | max_tokens=%d | sort=%s",
            tag,
            self.base_url,
            self.model_name,
            use_json_format,
            max_tokens,
            self.provider_sort if use_provider_sort else "default",
        )
        try:
            resp = _post(payload)
            if resp.status_code in (400, 422) and (use_json_format or use_provider_sort):
                with self._lock:
                    if use_json_format:
                        self._supports_json_mode = False
                    if use_provider_sort and "provider" in resp.text.lower():
                        self._supports_provider_routing = False
                logger_api.warning(
                    "[%s] HTTP %s (%s) -> disabling incompatible optional fields & retrying.",
                    tag,
                    resp.status_code,
                    resp.text[:220].replace("\n", " "),
                )
                payload_retry = dict(payload)
                payload_retry.pop("response_format", None)
                if "provider" in resp.text.lower():
                    payload_retry.pop("provider", None)
                resp = _post(payload_retry)
                use_json_format = False

            elapsed = time.perf_counter() - t0
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                prov = data.get("provider", "")
                with self._lock:
                    if use_json_format and self._supports_json_mode is None:
                        self._supports_json_mode = True
                    if use_provider_sort and self._supports_provider_routing is None:
                        self._supports_provider_routing = True
                    self.live_success_count += 1
                    self.last_error = None
                logger_api.info(
                    "[%s] HTTP 200 OK in %.2fs (chars=%d%s)",
                    tag,
                    elapsed,
                    len(content or ""),
                    f", provider={prov}" if prov else "",
                )
                return content

            body_preview = resp.text[:400].replace("\n", " ")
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
        max_tokens: int = 600,
        tag: str = "structured",
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Optional[TModel], Optional[str]]:
        if cancel_event is not None and cancel_event.is_set():
            return None, "Đã dừng theo yêu cầu người dùng."
        if not self.use_live_api:
            return None, "Chế độ Live LLM đang tắt (Offline Fallback)."

        raw = self.chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            tag=tag,
            cancel_event=cancel_event,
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
    Implements the High-Speed Hierarchical Multi-Agent Recruitment Process:
    Manager -> [JD_Analyzer (cached), CV_Screener_1..N (parallel), Technical_Interviewer (parallel 1-shot), Candidate_Ranker]
    combining Remote Qwen2.5-72B + Calibrated Local CPU Transfer Learning MiniLM.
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
        provider_sort: Optional[str] = None,
        llm_weight: float = 0.70,
        transfer_weight: float = 0.30,
        cv_weight: float = 0.55,
        interview_weight: float = 0.45,
        pass_threshold: float = 65.0,
        num_questions: int = 4,
        num_workers: int = 6,
        strictness_mode: str = "balanced",
        output_language: str = "vi",
        enable_pii_redaction: bool = True,
        pii_redact_fields: Optional[List[str]] = None,
        use_llm_quality_judge: bool = False,
        hr_custom_criteria: str = "",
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
            provider_sort=provider_sort,
        )
        self.llm_weight = max(0.0, min(1.0, float(llm_weight)))
        self.transfer_weight = max(0.0, min(1.0, float(transfer_weight)))
        if abs((self.llm_weight + self.transfer_weight) - 1.0) > 1e-4:
            self.transfer_weight = round(1.0 - self.llm_weight, 4)

        self.cv_weight = max(0.20, min(0.80, float(cv_weight)))
        self.interview_weight = round(1.0 - self.cv_weight, 4)
        if interview_weight is not None and abs((self.cv_weight + float(interview_weight)) - 1.0) <= 1e-4:
            self.interview_weight = float(interview_weight)

        self.pass_threshold = float(pass_threshold)
        self.num_questions = _clamp_int(num_questions, 1, 10, 4)
        self.num_workers = _clamp_int(num_workers, 1, 10, 6)
        self.strictness_mode = strictness_mode if strictness_mode in ("balanced", "strict", "lenient") else "balanced"
        self.output_language = output_language if output_language in ("vi", "en", "bilingual") else "vi"
        self.enable_pii_redaction = bool(enable_pii_redaction)
        self.pii_redact_fields = list(pii_redact_fields) if pii_redact_fields is not None else list(DEFAULT_PII_FIELDS)
        self.use_llm_quality_judge = bool(use_llm_quality_judge)
        self.hr_custom_criteria = (hr_custom_criteria or "").strip()

        self.process = Process.hierarchical
        self._init_agents()

    def _init_agents(self) -> None:
        m = self.llm.model_name
        self.manager_agent = Agent(
            name="HR_Pipeline_Manager",
            role="Hierarchical Recruitment Manager",
            goal=f"Coordinate JD analysis, {self.num_workers} parallel CV screeners, technical interviews, and unbiased ranking.",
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
                goal="Screen PII-redacted CVs using Transfer Learning MiniLM + Qwen2.5-72B 40/30/20/10 rubric.",
                backstory=f"Parallel screening specialist #{i} trained in blind recruitment.",
                llm_model=m,
            )
            for i in range(1, self.num_workers + 1)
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

    def _language_instruction(self) -> str:
        if self.output_language == "en":
            return "Write narrative fields in concise, clear ENGLISH."
        if self.output_language == "bilingual":
            return "Write narrative fields BILINGUALLY (concise Vietnamese + short English)."
        return "Write narrative fields in concise, natural VIETNAMESE."

    def _strictness_instruction(self) -> str:
        if self.strictness_mode == "strict":
            return "STRICTNESS: STRICT (Senior/Lead bar — demand proven production scale and direct mastery)."
        if self.strictness_mode == "lenient":
            return "STRICTNESS: LENIENT (Intern/Fresher bar — value projects and transferable potential, still flag off-domain)."
        return "STRICTNESS: BALANCED (realistic & fair; reward transferable stacks, penalize clear skill/domain gaps)."

    def _custom_criteria_prompt_block(self) -> str:
        if not self.hr_custom_criteria:
            return ""
        return f"\n[HR PRIORITY CRITERIA]: {self.hr_custom_criteria[:400]}\n"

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
        logger_pipe.info(
            "[%s] %s | source=%s | %.2fs | status=%s | %s",
            phase,
            agent,
            engine_source,
            duration_sec,
            status,
            details,
        )
        if progress_callback is not None:
            try:
                progress_callback(entry)
            except Exception:
                pass
        return entry

    def _redact_cv_text(self, cv: Dict[str, Any]) -> Tuple[str, Dict[str, int]]:
        raw_text = cv.get("raw_text", "")
        if not self.enable_pii_redaction:
            return raw_text, {"Email": 0, "SĐT": 0, "Giới tính": 0, "Tuổi": 0, "Tên riêng": 0, "total": 0}
        if raw_text:
            redacted, stats = self.parser.redact_pii_with_stats(
                raw_text,
                enabled=True,
                redact_fields=self.pii_redact_fields,
                candidate_name_hint=cv.get("full_name") or cv.get("pdf_filename"),
            )
            return redacted, stats
        existing = cv.get("bias_redacted_text")
        if existing and isinstance(existing, str):
            return existing, cv.get("pii_redaction_stats") or {
                "Email": 0,
                "SĐT": 0,
                "Giới tính": 0,
                "Tuổi": 0,
                "Tên riêng": 0,
                "total": 0,
            }
        return "", {"Email": 0, "SĐT": 0, "Giới tính": 0, "Tuổi": 0, "Tên riêng": 0, "total": 0}

    # -------------------------------------------------------------------------
    # STEP 1: JD ANALYZER AGENT (WITH IN-MEMORY CACHE)
    # -------------------------------------------------------------------------
    def analyze_jd(
        self,
        jd: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        jd_id = jd["jd_id"]
        raw_jd_text = (
            jd.get("raw_text")
            or f"Position: {jd.get('title')}\nMust-have skills: {', '.join(jd.get('must_have_skills', []))}\n"
            f"Nice-to-have: {', '.join(jd.get('nice_to_have_skills', []))}\n"
            f"Min experience: {jd.get('min_experience_years', 2)} years"
        )

        # Fast cache key so repeated runs on the exact same JD finish Step 1 in 0.00s
        cache_sig = hashlib.md5(
            json.dumps(
                {
                    "title": jd.get("title", ""),
                    "raw": raw_jd_text[:1200],
                    "must": jd.get("must_have_skills", []),
                    "nice": jd.get("nice_to_have_skills", []),
                    "exp": jd.get("min_experience_years", 2),
                    "criteria": self.hr_custom_criteria,
                    "model": self.llm.model_name if self.llm.use_live_api else "offline",
                    "lang": self.output_language,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        with _JD_CACHE_LOCK:
            cached = _JD_ANALYSIS_CACHE.get(cache_sig)
        if cached is not None:
            out_cached = dict(cached)
            out_cached["jd_id"] = jd_id
            out_cached["pass_threshold"] = self.pass_threshold
            out_cached["elapsed_sec"] = 0.0
            out_cached["analysis_source"] = f"{cached.get('analysis_source', 'Cache')} (Cached 0.00s)"
            logger_pipe.info("[JD_Analyzer] Cache HIT for jd_id=%s -> 0.00s", jd_id)
            return out_cached

        logger_pipe.info("[JD_Analyzer] Starting analysis for jd_id=%s (%s)", jd_id, jd.get("title", ""))
        rag_policy_chunks = self.rag.retrieve(
            f"{jd.get('level', '')} {jd.get('domain', '')} kỹ sư phần mềm cấp bậc trọng số chấm điểm screening",
            top_k=2,
        )
        thresholds = self.rag.get_policy_Rubric_thresholds()
        rag_context_text = "\n".join(f"[{c['title']}]: {c['content'][:380]}" for c in rag_policy_chunks)

        prompt_sys = (
            "You are JD_Analyzer_Agent. Parse the JD concisely aligned with HR Policy RAG.\n"
            f"{self._language_instruction()}\n"
            "Keep every value SHORT & CRISP. Do NOT fabricate IT skills for non-IT JDs.\n"
            "Return MINIFIED single-line STRICT JSON ONLY:\n"
            '{"title":"...","level":"Junior|Mid-Level|Senior|Lead","min_experience_years":2,'
            '"must_have_skills":["..."],"nice_to_have_skills":["..."],'
            '"interview_focus_topics":["topic1","topic2","topic3"],"analysis_summary_vi":"1-2 concise sentences"}'
        )
        prompt_user = (
            f"[JD] Title: {jd.get('title', 'Job Position')}\n"
            f"Content:\n{raw_jd_text[:1000]}\n"
            f"{self._custom_criteria_prompt_block()}"
            f"[HR POLICY]\n{rag_context_text}"
        )

        parsed_jd, llm_err = self.llm.chat_structured(
            prompt_sys,
            prompt_user,
            JDAnalysisLLMOutput,
            temperature=0.1,
            max_tokens=450,
            tag="JD_Analyzer",
            cancel_event=cancel_event,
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
                        "Khả năng mở rộng hệ thống, tối ưu CSDL và kiểm thử tự động",
                        "Đánh đổi kiến trúc và phối hợp đội nhóm",
                    ],
                )
            )
        )
        min_exp = int(parsed_jd.min_experience_years) if parsed_jd is not None else int(jd.get("min_experience_years", 2))
        level = parsed_jd.level if parsed_jd is not None else jd.get("level", "Mid-Level")
        title = parsed_jd.title if (parsed_jd and parsed_jd.title) else jd.get("title", "Software Engineer")
        detected_domain = jd.get("domain") or detect_primary_domain(f"{title}\n{raw_jd_text}", must_have)

        summary_vi = (
            parsed_jd.analysis_summary_vi
            if (parsed_jd and parsed_jd.analysis_summary_vi)
            else (
                f"[Offline Policy Fallback] Chuẩn hóa JD '{title}' ({level}, >= {min_exp} năm KN, {detected_domain}) "
                f"theo Rubric 40/30/20/10, ngưỡng đạt {self.pass_threshold}/100."
            )
        )

        structured_jd = {
            "jd_id": jd_id,
            "title": title,
            "domain": detected_domain,
            "level": level,
            "min_experience_years": min_exp,
            "must_have_skills": must_have,
            "nice_to_have_skills": nice_to_have,
            "interview_focus_topics": focus_topics,
            "hr_custom_criteria": self.hr_custom_criteria,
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

        if used_live_llm or not self.llm.use_live_api:
            with _JD_CACHE_LOCK:
                if len(_JD_ANALYSIS_CACHE) > 40:
                    _JD_ANALYSIS_CACHE.pop(next(iter(_JD_ANALYSIS_CACHE)), None)
                _JD_ANALYSIS_CACHE[cache_sig] = dict(structured_jd)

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
    # STEP 2: PARALLEL CV SCREENER AGENTS (TRANSFER ML + QWEN2.5-72B)
    # -------------------------------------------------------------------------
    @staticmethod
    def _detect_domain_mismatch(
        cv: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        matched_must: List[str],
        matched_nice: List[str],
        hard_skills_40: float,
    ) -> bool:
        cv_domain = cv.get("primary_domain") or detect_primary_domain(
            cv.get("raw_text", ""), cv.get("skills", [])
        )
        jd_domain = analyzed_jd.get("domain") or detect_primary_domain(
            f"{analyzed_jd.get('title', '')}\n{analyzed_jd.get('raw_text', '')}",
            analyzed_jd.get("must_have_skills", []),
        )
        jd_is_tech = jd_domain != "Non-IT / Khác"
        cv_is_non_it = cv_domain == "Non-IT / Khác"
        cv_skills = cv.get("skills", [])
        must_have = analyzed_jd.get("must_have_skills", [])

        if jd_is_tech and cv_is_non_it and len(matched_must) == 0 and len(cv_skills) <= 1:
            return True
        if (not jd_is_tech) and (not cv_is_non_it) and len(matched_must) == 0 and hard_skills_40 < 12.0:
            return True
        if jd_is_tech and must_have and len(matched_must) == 0 and len(matched_nice) == 0 and len(cv_skills) == 0 and hard_skills_40 < 10.0:
            return True
        return False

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
            if req_l in cv_skills_lower or (
                len(req_l) >= 2 and re.search(r"(?<![a-z0-9])" + re.escape(req_l) + r"(?![a-z0-9])", cv_raw_lower)
            ):
                matched_must.append(req_skill)
            else:
                syns = SKILL_SYNONYMS.get(req_l, [])
                if any(s in cv_skills_lower or s in cv_raw_lower for s in syns):
                    synonym_credits += 0.40
                    missing_must.append(f"{req_skill} (gần nghĩa)")
                else:
                    missing_must.append(req_skill)

        matched_nice = [
            s
            for s in nice_to_have
            if s.lower() in cv_skills_lower
            or (len(s) >= 2 and re.search(r"(?<![a-z0-9])" + re.escape(s.lower()) + r"(?![a-z0-9])", cv_raw_lower))
        ]

        if must_have:
            exact_must_ratio = len(matched_must) / len(must_have)
            effective_must_ratio = min(1.0, (len(matched_must) + synonym_credits) / len(must_have))
        else:
            jd_tokens = set(re.findall(r"[a-zA-ZÀ-ỹ]{3,}", analyzed_jd.get("raw_text", "").lower()))
            cv_tokens = set(re.findall(r"[a-zA-ZÀ-ỹ]{3,}", cv_raw_lower))
            overlap = len(jd_tokens & cv_tokens) / max(len(jd_tokens), 1)
            exact_must_ratio = min(1.0, overlap * 1.8)
            effective_must_ratio = exact_must_ratio

        nice_ratio = len(matched_nice) / max(len(nice_to_have), 1) if nice_to_have else effective_must_ratio * 0.5

        req_exp = int(analyzed_jd.get("min_experience_years", 2))
        cand_exp = int(cv.get("experience_years", 0))
        impact_tier = cv.get("project_impact_tier", "Medium")

        hard_skills_40 = round(40.0 * (0.80 * effective_must_ratio + 0.20 * nice_ratio), 2)
        is_mismatch = self._detect_domain_mismatch(cv, analyzed_jd, matched_must, matched_nice, hard_skills_40)

        if is_mismatch:
            hard_skills_40 = min(hard_skills_40, 8.0)
            exp_norm = 0.20
            impact_norm = 0.25
            policy_norm = 0.35
        else:
            if cand_exp >= req_exp:
                exp_norm = min(1.0, 0.85 + 0.04 * (cand_exp - req_exp))
            elif cand_exp == req_exp - 1 and impact_tier == "High":
                exp_norm = 0.78
            else:
                exp_norm = max(0.22, (cand_exp / max(req_exp, 1)) * 0.70)
            impact_map = {"High": 0.90, "Medium": 0.72, "Basic": 0.45}
            impact_norm = impact_map.get(impact_tier, 0.62)
            policy_norm = 0.65 + 0.35 * min(1.0, effective_must_ratio)

        experience_30 = round(30.0 * exp_norm, 2)
        projects_20 = round(20.0 * impact_norm, 2)
        policy_fit_10 = round(10.0 * policy_norm, 2)

        strict_delta = -5.0 if self.strictness_mode == "strict" else (5.0 if self.strictness_mode == "lenient" else 0.0)
        if is_mismatch:
            strict_delta = min(0.0, strict_delta)
        total = round(min(100.0, max(5.0, hard_skills_40 + experience_30 + projects_20 + policy_fit_10 + strict_delta)), 2)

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
            "is_domain_mismatch": is_mismatch,
        }

    def _screen_single_cv(
        self,
        cv: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        worker_agent: Agent,
        bias_policy_citation: str,
        is_incremental: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        redacted_text, pii_stats = self._redact_cv_text(cv)
        jd_text = analyzed_jd.get("raw_text") or (
            f"Title: {analyzed_jd['title']}\nMust-have: {', '.join(analyzed_jd['must_have_skills'])}"
        )

        # Transfer Learning CPU (MiniLM)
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

        # Concise high-speed Qwen2.5-72B screening prompt (~140-200 output tokens -> ~3-5s)
        pass_threshold = float(analyzed_jd.get("pass_threshold", self.pass_threshold))
        prompt_sys = (
            "You are Bias-Aware CV_Screener_Agent. Ignore [REDACTED] markers.\n"
            f"{self._strictness_instruction()} {self._language_instruction()}\n"
            "OFF-DOMAIN RULE: If CV is a completely different profession from JD (e.g. Accounting/Marketing for Backend Engineer), "
            "score hard_skills_40<=10, experience_30<=8, set is_domain_mismatch=true, and tag '[Lệch ngành so với JD]' in risks_or_gaps_vi.\n"
            f"Rubric (0-100, pass>={pass_threshold:.0f}): hard_skills_40(0-40), experience_30(0-30), projects_20(0-20), policy_culture_fit_10(0-10).\n"
            "Keep bullets and rationale VERY CONCISE (max 2 short bullets each, 1-2 short sentences rationale).\n"
            "Return MINIFIED single-line STRICT JSON ONLY:\n"
            '{"rubric":{"hard_skills_40":0,"experience_30":0,"projects_20":0,"policy_culture_fit_10":0},'
            '"llm_score_100":0,"matched_must_have":[],"missing_must_have":[],"matched_nice_to_have":[],'
            '"passed_screening":false,"is_domain_mismatch":false,'
            '"strengths_vi":["..."],"risks_or_gaps_vi":["..."],"rationale_vi":"..."}'
        )
        cv_skills_hint = ", ".join(cv.get("skills", [])) if cv.get("skills") else "(Không có từ khóa IT)"
        prompt_user = (
            f"[JD] {analyzed_jd['title']} ({analyzed_jd['level']}, >={analyzed_jd['min_experience_years']}y) | Domain: {analyzed_jd.get('domain','')}\n"
            f"Must: {', '.join(analyzed_jd['must_have_skills']) or '(See text)'} | Nice: {', '.join(analyzed_jd['nice_to_have_skills']) or '-'}\n"
            f"JD:\n{jd_text[:900]}\n"
            f"{self._custom_criteria_prompt_block()}"
            f"[CV] Domain: {cv.get('primary_domain','?')} | Skills: {cv_skills_hint}\n"
            f"{redacted_text[:1800]}"
        )

        parsed_scr, llm_err = self.llm.chat_structured(
            prompt_sys,
            prompt_user,
            CVScreeningLLMOutput,
            temperature=0.1,
            max_tokens=560,
            tag=f"{worker_agent.name}:{cv['cv_id']}",
            cancel_event=cancel_event,
        )

        used_live_llm = parsed_scr is not None
        transfer_score = transfer_out["transfer_score_100"]

        if used_live_llm and parsed_scr is not None:
            rubric_dict = parsed_scr.rubric.model_dump()
            llm_score = parsed_scr.rubric.total_score_100
            matched_must = parsed_scr.matched_must_have or fb["matched_must_have"]
            missing_must = (
                parsed_scr.missing_must_have
                if parsed_scr.missing_must_have is not None
                else fb["missing_must_have"]
            )
            matched_nice = parsed_scr.matched_nice_to_have or fb["matched_nice_to_have"]
            strengths_vi = list(parsed_scr.strengths_vi)
            risks_vi = list(parsed_scr.risks_or_gaps_vi)
            is_domain_mismatch = bool(
                parsed_scr.is_domain_mismatch
                or any("lệch ngành" in r.lower() for r in risks_vi)
                or self._detect_domain_mismatch(
                    cv, analyzed_jd, matched_must, matched_nice, float(rubric_dict.get("hard_skills_40", 0.0))
                )
            )
            rationale_vi = parsed_scr.rationale_vi or (
                f"[{worker_agent.name}] Qwen chấm {llm_score}/100 "
                f"(Hard Skills {rubric_dict['hard_skills_40']}/40, Exp {rubric_dict['experience_30']}/30)."
            )
            pydantic_payload = parsed_scr.model_dump()
        else:
            rubric_dict = fb["rubric"]
            llm_score = None
            matched_must = fb["matched_must_have"]
            missing_must = fb["missing_must_have"]
            matched_nice = fb["matched_nice_to_have"]
            is_domain_mismatch = bool(fb["is_domain_mismatch"])
            strengths_vi = [
                f"Khớp {len(matched_must)}/{max(len(analyzed_jd['must_have_skills']), 1)} kỹ năng bắt buộc",
                f"Kinh nghiệm ước lượng: {cv.get('experience_years', 0)} năm ({cv.get('primary_domain', 'Chưa rõ')})",
            ]
            risks_vi = (
                [f"Thiếu hoặc chưa rõ: {', '.join(missing_must[:4])}"]
                if missing_must
                else ["Cần xác thực chiều sâu thực chiến ở vòng phỏng vấn"]
            )
            rationale_vi = (
                f"[{worker_agent.name} — Offline Fallback] Khớp {len(matched_must)}/"
                f"{max(len(analyzed_jd['must_have_skills']), 1)} kỹ năng cốt lõi, "
                f"{cv.get('experience_years', 0)} năm kinh nghiệm ({cv.get('primary_domain', 'Chưa rõ')})."
            )
            pydantic_payload = None

        if is_domain_mismatch and not any("lệch ngành" in r.lower() for r in risks_vi):
            risks_vi.insert(
                0,
                f"[Lệch ngành so với JD] Hồ sơ ({cv.get('primary_domain', 'Khác')}) không cùng chuyên môn với '{analyzed_jd['title']}'.",
            )

        llm_pct = int(round(self.llm_weight * 100))
        tm_pct = int(round(self.transfer_weight * 100))

        if llm_score is not None and transfer_score is not None:
            screening_score = round(self.llm_weight * llm_score + self.transfer_weight * transfer_score, 2)
            scoring_source = f"{llm_pct}% {self.llm.model_name} + {tm_pct}% MiniLM CPU"
            fusion_formula = f"{self.llm_weight:.2f} × {llm_score} (Qwen) + {self.transfer_weight:.2f} × {transfer_score} (MiniLM)"
        elif llm_score is not None:
            screening_score = round(llm_score, 2)
            scoring_source = f"100% {self.llm.model_name}"
            fusion_formula = f"1.00 × {llm_score} (Qwen)"
        elif transfer_score is not None:
            if self.llm_weight <= 0.01:
                screening_score = round(transfer_score, 2)
                scoring_source = "100% MiniLM CPU (Offline)"
                fusion_formula = f"1.00 × {transfer_score} (MiniLM)"
            else:
                screening_score = round(0.55 * transfer_score + 0.45 * fb["score_100"], 2)
                scoring_source = "55% MiniLM CPU + 45% Rubric (Offline)"
                fusion_formula = f"0.55 × {transfer_score} (MiniLM) + 0.45 × {fb['score_100']} (Rubric)"
        else:
            screening_score = fb["score_100"]
            scoring_source = "100% Policy Rubric (Offline)"
            fusion_formula = f"1.00 × {fb['score_100']} (Rubric)"

        if is_domain_mismatch and screening_score >= pass_threshold and float(rubric_dict.get("hard_skills_40", 0.0)) < 12.0:
            screening_score = round(min(screening_score, pass_threshold - 12.0), 2)

        must_total = max(len(analyzed_jd.get("must_have_skills", [])), 1)
        exact_must_ratio = round(min(1.0, len(matched_must) / must_total), 3)
        nice_total = max(len(analyzed_jd.get("nice_to_have_skills", [])), 1)
        nice_ratio = round(min(1.0, len(matched_nice) / nice_total), 3)
        passed_screening = bool(screening_score >= pass_threshold)

        mismatch_prefix = "[Lệch ngành so với JD] " if is_domain_mismatch else ""
        if passed_screening:
            pass_fail_reason_vi = (
                f"{mismatch_prefix}Đạt ngưỡng {pass_threshold:.0f}đ ({screening_score}/100) — "
                f"Khớp {len(matched_must)}/{must_total} kỹ năng cốt lõi"
                + (
                    f" (Qwen: {llm_score}, MiniLM: {transfer_score})"
                    if llm_score is not None and transfer_score is not None
                    else ""
                )
            )
        else:
            gap_str = ", ".join(missing_must[:3]) if missing_must else "chưa đủ độ khớp kỹ thuật với JD"
            pass_fail_reason_vi = (
                f"{mismatch_prefix}Chưa đạt ngưỡng {pass_threshold:.0f}đ ({screening_score}/100) — "
                f"Thiếu/yếu: {gap_str}"
                + (
                    f" (Qwen: {llm_score}, MiniLM: {transfer_score})"
                    if llm_score is not None and transfer_score is not None
                    else ""
                )
            )

        preview_lines = [ln.strip() for ln in redacted_text.splitlines() if ln.strip()]
        preview_snippet = preview_lines[0][:140] if preview_lines else "[REDACTED]"

        return {
            "jd_id": analyzed_jd["jd_id"],
            "cv_id": cv["cv_id"],
            "full_name": cv.get("full_name", cv["cv_id"]),
            "pdf_filename": cv.get("pdf_filename", ""),
            "primary_domain": cv.get("primary_domain", detect_primary_domain(cv.get("raw_text", ""), cv.get("skills", []))),
            "gender": cv.get("gender", "Unknown"),
            "age": cv.get("age", 28),
            "age_group": cv.get("age_group", "under_35"),
            "experience_years": int(cv.get("experience_years", 0)),
            "project_impact_tier": cv.get("project_impact_tier", "Medium"),
            "screener_agent": worker_agent.name,
            "pii_redacted": self.enable_pii_redaction,
            "pii_redaction_stats": pii_stats,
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
            "llm_weight": self.llm_weight,
            "transfer_weight": self.transfer_weight,
            "used_live_llm": used_live_llm,
            "llm_error": llm_err if not used_live_llm else None,
            "passed_screening": passed_screening,
            "is_domain_mismatch": is_domain_mismatch,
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
        on_partial_result: PartialResultCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        jd_id = analyzed_jd["jd_id"]
        bias_chunks = self.rag.retrieve("Chính sách chống thiên vị ẩn danh giới tính tuổi tác PII", top_k=1)
        bias_citation = bias_chunks[0]["title"] if bias_chunks else "SECTION 3: BIAS-AWARE POLICY"

        n_workers = max(1, len(self.cv_screener_agents))
        shard_counts = [0 for _ in range(n_workers)]
        worker_stats: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(n_workers)}

        start_ts = time.perf_counter()
        all_results: List[Dict[str, Any]] = []
        total_cvs = len(cvs)
        active_workers = min(n_workers, max(1, total_cvs))

        def _emit_log(agent_name: str, cv_id: str, msg: str) -> None:
            if on_partial_result is not None:
                try:
                    on_partial_result(
                        {
                            "event": "log",
                            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                            "stage": "CV_Screener",
                            "agent": agent_name,
                            "cv_id": cv_id,
                            "message": msg,
                        }
                    )
                except Exception:
                    pass

        def _screen_task(worker_idx: int, cand: Dict[str, Any]) -> Optional[Tuple[int, Dict[str, Any]]]:
            if cancel_event is not None and cancel_event.is_set():
                return None
            agent = self.cv_screener_agents[worker_idx]
            _emit_log(agent.name, cand["cv_id"], f"Đang chấm `{cand['cv_id']}` ({cand.get('full_name', '')}) bằng MiniLM + {self.llm.model_name}...")
            res = self._screen_single_cv(
                cand,
                analyzed_jd,
                agent,
                bias_citation,
                is_incremental=is_incremental,
                cancel_event=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                return None
            return worker_idx, res

        with ThreadPoolExecutor(max_workers=active_workers) as executor:
            futures = []
            for idx, cv in enumerate(cvs):
                w_idx = idx % n_workers
                shard_counts[w_idx] += 1
                futures.append(executor.submit(_screen_task, w_idx, cv))

            done_cnt = 0
            for fut in as_completed(futures):
                out_pair = fut.result()
                if out_pair is None:
                    continue
                w_idx, res = out_pair
                all_results.append(res)
                worker_stats[w_idx].append(res)
                done_cnt += 1
                st_lbl = "ĐẠT" if res["passed_screening"] else "TRƯỢT"
                _emit_log(
                    res["screener_agent"],
                    res["cv_id"],
                    f"Xong `{res['cv_id']}` ({res['full_name']}): **{res['screening_score']}/100 ({st_lbl})** "
                    f"[Qwen={res.get('llm_score')}, MiniLM={res.get('transfer_ml_score')}] trong {res['elapsed_sec']}s",
                )
                if on_partial_result is not None:
                    try:
                        on_partial_result(
                            {
                                "event": "cv_screened",
                                "done": done_cnt,
                                "total": total_cvs,
                                "elapsed_sec": round(time.perf_counter() - start_ts, 1),
                                "result": res,
                            }
                        )
                    except Exception:
                        pass

        for w_idx, w_results in worker_stats.items():
            if not w_results:
                continue
            agent = self.cv_screener_agents[w_idx]
            self.mongo.log_agent_event(
                jd_id=jd_id,
                agent_name=agent.name,
                role=agent.role,
                worker_id=f"parallel-worker-{worker_idx + 1}" if (worker_idx := w_idx) >= 0 else "parallel-worker",
                action=f"Screened batch of {len(w_results)} CVs in parallel",
                details={
                    "batch_size": len(w_results),
                    "passed_count": sum(1 for r in w_results if r["passed_screening"]),
                    "live_llm_count": sum(1 for r in w_results if r.get("used_live_llm")),
                },
            )

        elapsed_sec = round(time.perf_counter() - start_ts, 2)
        all_results.sort(key=lambda r: r["cv_id"])

        for doc in all_results:
            self.mongo.insert_document("cv_screenings", doc)

        return {
            "results": all_results,
            "parallel_workers": active_workers,
            "elapsed_ms": round(elapsed_sec * 1000.0, 2),
            "elapsed_sec": elapsed_sec,
            "shard_sizes": shard_counts,
        }

    # -------------------------------------------------------------------------
    # STEP 3: TECHNICAL INTERVIEWER, 1-SHOT UNIFIED AUTO-INTERVIEW, LIVE GRADER & JUDGE
    # -------------------------------------------------------------------------
    def _build_fallback_questions(
        self,
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
        num_questions: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        n_q = _clamp_int(num_questions if num_questions is not None else self.num_questions, 1, 10, 4)
        matched_skills = screening_result.get("matched_must_have", [])
        missing_skills = screening_result.get("missing_must_have", [])
        focus_topics = list(analyzed_jd.get("interview_focus_topics") or [])
        while len(focus_topics) < 3:
            focus_topics.append("Kiến trúc hệ thống, tối ưu hiệu năng và kiểm thử tự động")

        must_list = analyzed_jd.get("must_have_skills") or [analyzed_jd.get("title", "Software Engineering")]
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
        title = analyzed_jd.get("title", "Software Engineer")
        domain = analyzed_jd.get("domain", "Software / IT")

        bank: List[Dict[str, Any]] = [
            {
                "q_id": "Q1",
                "category": "Core Skill Verification",
                "target_competency": f"{primary_skill} & {second_skill}",
                "question": (
                    f"[Xác thực kỹ năng cốt lõi] Trong CV bạn đề cập kinh nghiệm với {primary_skill} và {second_skill}. "
                    f"Hãy mô tả một bài toán tối ưu hiệu năng hoặc kiến trúc thực tế liên quan đến '{focus_topics[0]}' "
                    f"mà bạn trực tiếp triển khai và cách đo lường kết quả."
                ),
                "expected_good_signals": f"Kiến trúc cụ thể dùng {primary_skill}, số liệu đo lường (latency/throughput), xử lý bottleneck.",
            },
            {
                "q_id": "Q2",
                "category": "Skill-Gap & Adaptability Probing",
                "target_competency": gap_skill,
                "question": (
                    f"[Kiểm chứng khoảng trống kỹ năng] Vị trí {title} yêu cầu làm việc với {gap_skill}. "
                    f"Nếu tuần tới cần tích hợp {gap_skill} vào hệ thống hiện tại, bạn sẽ thiết kế luồng xử lý, kiểm thử và phương án fallback ra sao?"
                ),
                "expected_good_signals": f"Lộ trình tích hợp {gap_skill}, kiểm thử, rollback/fallback và giám sát rủi ro.",
            },
            {
                "q_id": "Q3",
                "category": "System Design & Architecture",
                "target_competency": f"{domain} Architecture",
                "question": (
                    f"[Thiết kế hệ thống] Hãy thiết kế kiến trúc tổng thể cho một module cốt lõi của vị trí {title} "
                    f"gắn với chủ đề '{focus_topics[1]}': bạn chia tách service, lưu trữ dữ liệu và xử lý đồng bộ/bất đồng bộ như thế nào?"
                ),
                "expected_good_signals": "Phân tách tầng rõ ràng, mô hình dữ liệu, message queue/cache, đảm bảo idempotency và tính sẵn sàng cao.",
            },
            {
                "q_id": "Q4",
                "category": "Production Troubleshooting",
                "target_competency": "Root-Cause Analysis & Observability",
                "question": (
                    f"[Xử lý sự cố Production] Khi hệ thống {domain} đột ngột tăng p99 latency gấp 5 lần hoặc phát sinh lỗi 5xx hàng loạt "
                    f"ngay sau đợt release, quy trình từng bước để bạn khoanh vùng nguyên nhân gốc rễ và khôi phục dịch vụ là gì?"
                ),
                "expected_good_signals": "Triage theo metrics/logs/tracing, cô lập bottleneck DB/cache/network, rollback/mitigation và postmortem.",
            },
            {
                "q_id": "Q5",
                "category": "Testing & CI/CD Automation",
                "target_competency": "Automated Testing & Release Safety",
                "question": (
                    f"[Kiểm thử & CI/CD] Bạn xây dựng chiến lược kiểm thử (unit, integration, end-to-end) và pipeline CI/CD như thế nào "
                    f"cho dự án sử dụng {primary_skill} để đảm bảo phát hành an toàn nhiều lần mỗi tuần?"
                ),
                "expected_good_signals": "Test pyramid hợp lý, mocking/testcontainers, chất lượng gate CI, canary/blue-green deployment.",
            },
            {
                "q_id": "Q6",
                "category": "Data Modeling & Security",
                "target_competency": "Data Integrity & Application Security",
                "question": (
                    f"[Dữ liệu & Bảo mật] Trong hệ thống liên quan đến {title}, bạn thiết kế schema/index và bảo vệ dữ liệu nhạy cảm "
                    f"(xác thực, phân quyền, chống injection, ẩn danh PII) như thế nào?"
                ),
                "expected_good_signals": "Index tối ưu theo query pattern, nguyên tắc least-privilege, mã hóa/validation đầu vào và audit log.",
            },
            {
                "q_id": "Q7",
                "category": "Architecture Trade-offs",
                "target_competency": "Engineering Trade-off Reasoning",
                "question": (
                    f"[Đánh đổi kiến trúc] Trong bối cảnh '{focus_topics[2]}', hãy phân tích một quyết định đánh đổi thực tế "
                    f"giữa tốc độ ra mắt tính năng (time-to-market), chi phí hạ tầng và độ tin cậy dài hạn."
                ),
                "expected_good_signals": "Phân tích rõ ưu/nhược điểm từng phương án, quản lý technical debt, feature flags và lộ trình refactor.",
            },
            {
                "q_id": "Q8",
                "category": "Code Quality & Refactoring",
                "target_competency": "Maintainability & Code Review",
                "question": (
                    f"[Chất lượng mã nguồn] Khi tiếp quản một codebase legacy nhiều lỗi và thiếu tài liệu liên quan tới {primary_skill}, "
                    f"bạn áp dụng quy trình code review và refactor từng bước ra sao để không làm gián đoạn nghiệp vụ?"
                ),
                "expected_good_signals": "Characterization tests, strangler-fig refactoring, coding standards, PR nhỏ có kiểm chứng.",
            },
            {
                "q_id": "Q9",
                "category": "Scalability & Performance",
                "target_competency": "High-Throughput Scaling",
                "question": (
                    f"[Mở rộng & Hiệu năng] Nếu lưu lượng người dùng tăng gấp 10 lần trong dịp cao điểm, thành phần nào trong kiến trúc "
                    f"{domain} sẽ nghẽn trước tiên và bạn sẽ tối ưu caching, sharding hoặc autoscaling ra sao?"
                ),
                "expected_good_signals": "Load testing, xác định điểm nghẽn DB/CPU/IO, chiến lược cache invalidation, read replicas/queue.",
            },
            {
                "q_id": "Q10",
                "category": "Teamwork & Technical Ownership",
                "target_competency": "Cross-Team Collaboration & Delivery",
                "question": (
                    f"[Phối hợp & Làm việc nhóm] Hãy kể một tình huống bạn bất đồng quan điểm kỹ thuật với đồng nghiệp hoặc Product/QA "
                    f"trong dự án gần đây — bạn đã sử dụng dữ liệu/thực nghiệm nào để thống nhất giải pháp cuối cùng?"
                ),
                "expected_good_signals": "Giao tiếp tôn trọng, chứng minh bằng benchmark/POC, lắng nghe phản biện và nhận trách nhiệm end-to-end.",
            },
        ]
        return bank[:n_q]

    def _offline_simulated_answer(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        question_item: Dict[str, Any],
    ) -> str:
        matched = screening_result.get("matched_must_have", [])
        missing = screening_result.get("missing_must_have", [])
        scr_score = float(screening_result.get("screening_score", 50.0))
        exp_years = int(cv.get("experience_years", screening_result.get("experience_years", 0)))
        cv_domain = cv.get("primary_domain", screening_result.get("primary_domain", "Unknown"))
        is_mismatch = bool(screening_result.get("is_domain_mismatch", False))
        target_comp = str(question_item.get("target_competency", ""))
        target_l = target_comp.lower()
        cv_skills = cv.get("skills", [])
        skill_matched_for_q = any(m.lower() in target_l or target_l in m.lower() for m in matched)
        skill_missing_for_q = any(
            m.replace(" (gần nghĩa)", "").lower() in target_l
            or target_l in m.replace(" (gần nghĩa)", "").lower()
            for m in missing
        )

        if is_mismatch:
            return (
                f"Thú thật chuyên môn chính trong CV của tôi thuộc lĩnh vực {cv_domain} ({exp_years} năm kinh nghiệm), "
                f"tôi chưa từng trực tiếp triển khai kỹ thuật với {target_comp} trong môi trường production. "
                f"Tôi chỉ nghe qua khái niệm cơ bản nên chưa rõ cách thiết kế kiến trúc hay xử lý sự cố chuyên sâu cho bài toán này."
            )
        if scr_score >= 75.0 and not skill_missing_for_q:
            tools_str = ", ".join((matched or cv_skills)[:3]) or target_comp
            return (
                f"Với {exp_years} năm kinh nghiệm làm việc trực tiếp cùng {tools_str}, trong dự án gần nhất tôi đã xử lý bài toán "
                f"{target_comp} bằng kiến trúc phân tầng, áp dụng caching (Redis), tối ưu index CSDL bằng EXPLAIN ANALYZE "
                f"và thiết lập monitoring/tracing (Prometheus, structured logs). Kết quả giúp giảm khoảng 35-40% p99 latency, "
                f"có unit/integration test tự động trên CI/CD và cơ chế rollback/feature flag an toàn khi mở rộng tải."
            )
        if scr_score >= 60.0 and (skill_matched_for_q or not skill_missing_for_q):
            tools_str = ", ".join((matched or cv_skills)[:2]) or target_comp
            return (
                f"Trong khoảng {exp_years} năm kinh nghiệm, tôi đã có cơ hội sử dụng {tools_str} ở mức thực tế cho bài toán {target_comp}. "
                f"Thông thường tôi kiểm tra log ứng dụng, rà soát câu truy vấn chậm và viết test cho luồng chính trước khi deploy. "
                f"Tuy nhiên với các kịch bản tải rất lớn hoặc phân tán phức tạp tôi vẫn cần phối hợp thêm với thành viên senior trong nhóm."
            )
        if skill_missing_for_q or scr_score < 55.0:
            known = ", ".join((matched or cv_skills)[:3]) or cv_domain
            return (
                f"Kỹ năng {target_comp} hiện chưa phải thế mạnh trực tiếp trong CV của tôi, nhưng tôi có nền tảng {exp_years} năm "
                f"với {known} nên hiểu được các nguyên tắc cơ bản về API, log hệ thống và kiểm thử. "
                f"Nếu triển khai {target_comp}, tôi sẽ bắt đầu từ tài liệu chính thức, viết test nhỏ kiểm chứng từng bước và xin review từ team."
            )
        return (
            f"Với nền tảng {exp_years} năm kinh nghiệm ở mảng {cv_domain}, tôi tiếp cận {target_comp} theo hướng chia nhỏ vấn đề, "
            f"kiểm thử từng thành phần và bám sát log hệ thống, dù một số phần tối ưu chuyên sâu vẫn cần trao đổi thêm với team."
        )

    def generate_simulated_candidate_answer(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        question_item: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Generates a single realistic, CV-faithful simulated candidate answer (used in Page 2 or fallback)."""
        if self.llm.use_live_api:
            cv_text = (screening_result.get("bias_redacted_text") or cv.get("raw_text") or "")[:1100]
            matched = screening_result.get("matched_must_have", [])
            missing = screening_result.get("missing_must_have", [])
            scr_score = float(screening_result.get("screening_score", 50.0))
            exp_years = int(cv.get("experience_years", screening_result.get("experience_years", 0)))
            cv_domain = cv.get("primary_domain", screening_result.get("primary_domain", "Unknown"))
            is_mismatch = bool(screening_result.get("is_domain_mismatch", False))

            sim_sys = (
                "Roleplay as the job candidate in a technical interview strictly faithful to their CV.\n"
                f"{self._language_instruction()}\n"
                "Strong/matched -> concrete metrics & architecture. Missing skill -> honest partial knowledge. "
                "Off-domain -> clearly struggle with tech specifics. Return 2-4 concise natural sentences ONLY."
            )
            sim_user = (
                f"[JOB] {analyzed_jd.get('title')} | [CV] {exp_years}y, {cv_domain}, Score={scr_score}, Mismatch={is_mismatch}\n"
                f"Matched: {', '.join(matched) or '-'} | Missing: {', '.join(missing) or '-'}\n"
                f"CV:\n{cv_text}\n\n[Q]: {question_item.get('question')}"
            )
            sim_raw = self.llm.chat_completion(
                system_prompt=sim_sys,
                user_prompt=sim_user,
                temperature=0.3,
                max_tokens=200,
                json_mode=False,
                tag=f"SimCandidate:{cv.get('cv_id')}:{question_item.get('q_id')}",
                cancel_event=cancel_event,
            )
            if sim_raw and sim_raw.strip():
                return sim_raw.strip()

        return self._offline_simulated_answer(cv, screening_result, question_item)

    def _offline_evaluate_answer(self, candidate_answer: str, llm_err: Optional[str] = None) -> Dict[str, Any]:
        ans_clean = (candidate_answer or "").strip()
        ans_l = ans_clean.lower()
        word_cnt = len(ans_clean.split())
        tech_hits = sum(
            1
            for kw in [
                "latency", "cache", "caching", "redis", "index", "explain", "test", "scale",
                "metric", "monitor", "monitoring", "prometheus", "retry", "design", "api",
                "docker", "database", "csdl", "queue", "async", "rollback", "trace", "tracing",
                "ci/cd", "feature flag", "tối ưu", "kiến trúc", "hệ thống", "triển khai", "kiểm thử",
            ]
            if kw in ans_l
        )
        weak_phrases = [
            "không biết", "chưa làm", "không rõ", "chưa từng trực tiếp", "chưa từng làm",
            "chưa phải thế mạnh", "mới tìm hiểu lý thuyết", "chưa rõ cách", "mới nghe",
        ]
        weak_hits = sum(1 for p in weak_phrases if p in ans_l)
        has_metrics = bool(re.search(r"\b\d+\s*(?:%|ms|qps|rps|x|lần)\b", ans_l))

        if word_cnt < 6 or weak_hits >= 2:
            acc = round(min(18.0, 9.0 + tech_hits * 2.0), 1)
            dep = round(min(10.0, 5.0 + (3.0 if has_metrics else 0.0)), 1)
            clr = round(min(12.0, 7.0 + min(4.0, word_cnt * 0.1)), 1)
            strengths = "Ứng viên trung thực về mức độ kinh nghiệm hiện tại."
            improvements = "Cần bổ sung kiến thức chuyên sâu, trải nghiệm thực chiến và giải pháp kỹ thuật cụ thể."
        elif weak_hits == 1:
            acc = round(min(24.0, 14.0 + tech_hits * 2.2), 1)
            dep = round(min(15.0, 8.0 + tech_hits * 1.2), 1)
            clr = round(min(17.0, 11.0 + min(5.0, word_cnt * 0.12)), 1)
            strengths = "Có định hướng tiếp cận cơ bản và nhận thức được điểm cần học thêm."
            improvements = "Thiếu dẫn chứng thực chiến production, số liệu đo lường và xử lý edge-case."
        else:
            acc = round(min(38.0, 20.0 + tech_hits * 2.6), 1)
            dep = round(min(28.0, 11.0 + tech_hits * 2.0 + (5.0 if has_metrics else 0.0)), 1)
            clr = round(min(28.0, 14.0 + min(8.0, word_cnt * 0.15) + min(6.0, tech_hits * 0.9)), 1)
            strengths = (
                f"Đề cập rõ {tech_hits} cơ chế kỹ thuật thực tế" + (" kèm số liệu đo lường." if has_metrics else ".")
                if tech_hits >= 2
                else "Trả lời có cấu trúc rõ ràng."
            )
            improvements = (
                "Có thể phân tích sâu hơn về trade-offs và phương án dự phòng ở quy mô lớn."
                if tech_hits >= 3
                else "Cần bổ sung chi tiết kỹ thuật cụ thể, công cụ giám sát và chỉ số hiệu năng."
            )

        strict_adj = -4.0 if self.strictness_mode == "strict" else (3.0 if self.strictness_mode == "lenient" else 0.0)
        q_score = round(min(96.0, max(12.0, acc + dep + clr + strict_adj)), 1)
        scale_fix = q_score / max(acc + dep + clr, 1.0)
        acc = round(min(40.0, acc * scale_fix), 1)
        dep = round(min(30.0, dep * scale_fix), 1)
        clr = round(min(30.0, max(0.0, q_score - acc - dep)), 1)

        return {
            "score_0_100": q_score,
            "rubric": {
                "technical_accuracy_40": acc,
                "depth_and_metrics_30": dep,
                "architecture_clarity_30": clr,
            },
            "strengths_vi": strengths,
            "improvements_vi": improvements,
            "feedback_vi": (
                f"[Offline Rubric] Đạt {q_score}/100 (Chính xác {acc}/40, Chiều sâu {dep}/30, Kiến trúc {clr}/30)."
            ),
            "evaluation_source": "Offline Rubric Grader (Fallback)",
            "used_live_llm": False,
            "llm_error": llm_err,
            "pydantic_json": None,
        }

    def evaluate_interview_answer(
        self,
        question_item: Dict[str, Any],
        candidate_answer: str,
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Grades a single live candidate answer cleanly in 1 fast Qwen2.5-72B call (~3-6s)."""
        t0 = time.perf_counter()
        ans_clean = (candidate_answer or "").strip()

        prompt_sys = (
            "You are Technical_Interviewer_Agent (Principal Engineer). Grade the answer strictly on technical substance.\n"
            f"{self._strictness_instruction()} {self._language_instruction()}\n"
            "Rubric (0-100): technical_accuracy_40(0-40), depth_and_metrics_30(0-30), architecture_clarity_30(0-30).\n"
            "Nonsense/off-topic/'không biết': 10-32; High-level theory: 38-58; Solid practical: 68-82; Senior depth+metrics: 84-96.\n"
            "Keep strengths_vi, improvements_vi, feedback_vi SHORT (1 concise sentence each).\n"
            "Return MINIFIED single-line STRICT JSON ONLY:\n"
            '{"score_0_100":0,"technical_accuracy_40":0,"depth_and_metrics_30":0,"architecture_clarity_30":0,'
            '"strengths_vi":"...","improvements_vi":"...","feedback_vi":"..."}'
        )
        prompt_user = (
            f"[ROLE] {analyzed_jd.get('title')} ({analyzed_jd.get('level')})\n"
            f"[Q ({question_item.get('target_competency')})] {question_item.get('question')}\n"
            f"[GOOD SIGNALS] {question_item.get('expected_good_signals', '')}\n"
            f"[ANSWER]\n{ans_clean[:1600]}"
        )

        parsed, llm_err = self.llm.chat_structured(
            prompt_sys,
            prompt_user,
            AnswerEvaluationLLMOutput,
            temperature=0.1,
            max_tokens=480,
            tag=f"AnswerGrader:{question_item.get('q_id', 'Q')}",
            cancel_event=cancel_event,
        )

        if parsed is not None:
            total = round(
                min(100.0, max(0.0, parsed.technical_accuracy_40 + parsed.depth_and_metrics_30 + parsed.architecture_clarity_30)),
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

        fb = self._offline_evaluate_answer(ans_clean, llm_err=llm_err)
        fb["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return fb

    def grade_candidate_answers_batch(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        existing_iv: Dict[str, Any],
        answers_by_qid: Dict[str, str],
        only_qids: Optional[List[str]] = None,
        force_regrade: bool = False,
    ) -> Dict[str, Any]:
        """
        Grades 1..N human-entered candidate answers concurrently using `ThreadPoolExecutor`,
        updating `qa_transcript`, `interview_score`, and `interview_source_tag='live_human'`.
        """
        t0 = time.perf_counter()
        base_iv = dict(existing_iv)
        qs = [dict(q) for q in base_iv.get("qa_transcript", [])]
        only_set = set(only_qids) if only_qids is not None else None
        prev_tag = str(base_iv.get("interview_source_tag", "unanswered"))

        tasks_to_grade: List[Tuple[int, Dict[str, Any], str]] = []
        cleared_indices = set()

        for idx, q in enumerate(qs):
            qid = q.get("q_id", f"Q{idx + 1}")
            if only_set is not None and qid not in only_set:
                continue
            raw_ans = (answers_by_qid.get(qid) or "").strip()
            was_graded = (
                q.get("answer_rubric") is not None
                and not str(q.get("evaluation_source", "")).startswith("Chưa PV")
            )
            if not raw_ans:
                if only_set is None and was_graded and prev_tag == "live_human":
                    cleared_indices.add(idx)
                continue
            same_human_ans = (
                was_graded
                and prev_tag == "live_human"
                and raw_ans == (q.get("candidate_answer") or "").strip()
            )
            if same_human_ans and not force_regrade and only_set is None:
                continue
            tasks_to_grade.append((idx, q, raw_ans))

        graded_by_idx: Dict[int, Dict[str, Any]] = {}
        if tasks_to_grade:
            max_w = min(max(1, self.num_workers), len(tasks_to_grade))
            if max_w == 1:
                idx0, q0, ans0 = tasks_to_grade[0]
                graded_by_idx[idx0] = self.evaluate_interview_answer(q0, ans0, analyzed_jd, screening_result)
            else:
                def _grade_one(item: Tuple[int, Dict[str, Any], str]) -> Tuple[int, Dict[str, Any]]:
                    i_q, q_obj, a_txt = item
                    return i_q, self.evaluate_interview_answer(q_obj, a_txt, analyzed_jd, screening_result)

                with ThreadPoolExecutor(max_workers=max_w) as executor:
                    for i_done, ev_res in executor.map(_grade_one, tasks_to_grade):
                        graded_by_idx[i_done] = ev_res

        est_score = round(0.88 * float(screening_result.get("screening_score", 50.0)), 2)
        updated_qa: List[Dict[str, Any]] = []
        graded_scores: List[float] = []

        for idx, q in enumerate(qs):
            qid = q.get("q_id", f"Q{idx + 1}")
            if idx in graded_by_idx:
                ev = graded_by_idx[idx]
                ans_txt = (answers_by_qid.get(qid) or "").strip()
                new_q = {
                    **q,
                    "candidate_answer": ans_txt,
                    "answer_score_100": ev["score_0_100"],
                    "answer_rubric": ev["rubric"],
                    "strengths_vi": ev["strengths_vi"],
                    "improvements_vi": ev["improvements_vi"],
                    "feedback_vi": ev["feedback_vi"],
                    "evaluation_source": ev["evaluation_source"],
                }
                graded_scores.append(float(ev["score_0_100"]))
                updated_qa.append(new_q)
            elif idx in cleared_indices:
                updated_qa.append(
                    {
                        **q,
                        "candidate_answer": "",
                        "answer_score_100": est_score,
                        "answer_rubric": None,
                        "strengths_vi": "",
                        "improvements_vi": "",
                        "feedback_vi": "Điểm ước lượng sơ bộ — chưa có câu trả lời phỏng vấn.",
                        "evaluation_source": "Chưa PV (Ước lượng sơ bộ)",
                    }
                )
            else:
                was_graded = (
                    q.get("answer_rubric") is not None
                    and not str(q.get("evaluation_source", "")).startswith("Chưa PV")
                )
                # If switching from auto_ai to live_human via partial answer, clear untouched auto_ai answers unless kept
                if prev_tag == "auto_ai" and only_set is None and not (answers_by_qid.get(qid) or "").strip():
                    updated_qa.append(
                        {
                            **q,
                            "candidate_answer": "",
                            "answer_score_100": est_score,
                            "answer_rubric": None,
                            "strengths_vi": "",
                            "improvements_vi": "",
                            "feedback_vi": "Điểm ước lượng sơ bộ — chưa có câu trả lời phỏng vấn.",
                            "evaluation_source": "Chưa PV (Ước lượng sơ bộ)",
                        }
                    )
                else:
                    if was_graded:
                        graded_scores.append(float(q.get("answer_score_100", 0.0)))
                    updated_qa.append(q)

        has_any_graded = len(graded_scores) > 0
        avg_score = round(sum(graded_scores) / len(graded_scores), 2) if has_any_graded else est_score
        updated_iv = {
            **base_iv,
            "num_questions": len(updated_qa),
            "graded_count": len(graded_scores),
            "interactive_completed": has_any_graded,
            "auto_interview_completed": False,
            "interview_mode_label": (
                f"Phỏng vấn trực tiếp ({len(graded_scores)}/{len(updated_qa)} câu)"
                if has_any_graded
                else "Chưa phỏng vấn"
            ),
            "interview_source_tag": "live_human" if has_any_graded else "unanswered",
            "interview_score": avg_score,
            "qa_transcript": updated_qa,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        self.mongo.insert_document("interviews", updated_iv)
        return updated_iv

    def reset_candidate_interview_answers(
        self,
        existing_iv: Dict[str, Any],
        screening_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Clears graded answers on an existing interview doc in 0.00s while keeping its tailored questions."""
        est_score = round(0.88 * float(screening_result.get("screening_score", 50.0)), 2)
        cleaned_qa = [
            {
                **q,
                "candidate_answer": "",
                "answer_score_100": est_score,
                "answer_rubric": None,
                "strengths_vi": "",
                "improvements_vi": "",
                "feedback_vi": "Điểm ước lượng sơ bộ — chưa có câu trả lời phỏng vấn.",
                "evaluation_source": "Chưa PV (Ước lượng sơ bộ)",
            }
            for q in existing_iv.get("qa_transcript", [])
        ]
        reset_doc = {
            **existing_iv,
            "num_questions": len(cleaned_qa),
            "graded_count": 0,
            "interactive_completed": False,
            "auto_interview_completed": False,
            "interview_mode_label": "Chưa phỏng vấn",
            "interview_source_tag": "unanswered",
            "interview_score": est_score,
            "qa_transcript": cleaned_qa,
        }
        return reset_doc

    def conduct_technical_interview(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        user_custom_answers: Optional[List[str]] = None,
        num_questions: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Generates concise tailored interview questions (1 fast LLM call per candidate)."""
        t0 = time.perf_counter()
        n_q = _clamp_int(num_questions if num_questions is not None else self.num_questions, 1, 10, 4)
        redacted_cv = screening_result.get("bias_redacted_text") or self._redact_cv_text(cv)[0]
        fallback_qs = self._build_fallback_questions(analyzed_jd, screening_result, num_questions=10)
        cat_guide = ", ".join(f"Q{i + 1}:{q['category']}" for i, q in enumerate(fallback_qs[:n_q]))

        q_sys = (
            "You are Technical_Interviewer_Agent. Generate bias-free technical interview questions tailored to the CV & JD.\n"
            f"Generate EXACTLY {n_q} VERY CONCISE questions (<=25 words each, expected_good_signals <=12 words).\n"
            f"{self._language_instruction()}\n"
            f"Categories: {cat_guide}. NEVER ask about age, gender, family, or demographics.\n"
            "Return MINIFIED single-line STRICT JSON ONLY (no pretty indentation, no markdown):\n"
            '{"questions":[{"q_id":"Q1","category":"...","target_competency":"...","question":"...","expected_good_signals":"..."}]}'
        )
        q_user = (
            f"[JD] {analyzed_jd['title']} ({analyzed_jd['level']}) | Must: {', '.join(analyzed_jd['must_have_skills'])}\n"
            f"[CV MATCH] Matched: {', '.join(screening_result.get('matched_must_have', []))} | Gaps: {', '.join(screening_result.get('missing_must_have', []))}\n"
            f"{self._custom_criteria_prompt_block()}"
            f"[CV]\n{redacted_cv[:1100]}"
        )

        parsed_qs, q_err = self.llm.chat_structured(
            q_sys,
            q_user,
            InterviewQuestionsLLMOutput,
            temperature=0.2,
            max_tokens=min(1800, 320 + n_q * 170),
            tag=f"Interviewer:{cv['cv_id']}",
            cancel_event=cancel_event,
        )

        used_live_q = bool(parsed_qs and len(parsed_qs.questions) >= 1)
        if used_live_q and parsed_qs is not None:
            questions = [q.model_dump() for q in parsed_qs.questions[:n_q]]
            if len(questions) < n_q:
                existing_cats = {q.get("category", "").lower() for q in questions}
                for fb_q in fallback_qs:
                    if len(questions) >= n_q:
                        break
                    if fb_q["category"].lower() not in existing_cats:
                        questions.append(dict(fb_q))
                        existing_cats.add(fb_q["category"].lower())
                for fb_q in fallback_qs:
                    if len(questions) >= n_q:
                        break
                    questions.append(dict(fb_q))
            for i, q in enumerate(questions, start=1):
                q["q_id"] = f"Q{i}"
            questions_pydantic = parsed_qs.model_dump()
        else:
            questions = [dict(q) for q in fallback_qs[:n_q]]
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
                eval_res = self.evaluate_interview_answer(q_item, ans_text, analyzed_jd, screening_result, cancel_event=cancel_event)
                q_score = eval_res["score_0_100"]
                feedback_vi = eval_res["feedback_vi"]
                strengths_vi = eval_res["strengths_vi"]
                improvements_vi = eval_res["improvements_vi"]
                eval_source = eval_res["evaluation_source"]
                ans_rubric = eval_res["rubric"]
            else:
                if sys_depth == "Strong":
                    ans_text = (
                        f"Trong dự án thực tế ({impact_tier} impact), tôi triển khai {q_item['target_competency']} "
                        f"kết hợp caching (Redis) và observability, giảm ~35% p99 latency."
                    )
                elif sys_depth == "Moderate":
                    ans_text = (
                        f"Tôi đã áp dụng {q_item['target_competency']} trong các service production, viết unit/integration test và tối ưu query."
                    )
                else:
                    ans_text = f"Tôi nắm kiến thức cơ bản về {q_item['target_competency']} qua dự án nhỏ."

                base_sc = screening_result["screening_score"]
                depth_bonus = 7.0 if sys_depth == "Strong" else (3.0 if sys_depth == "Moderate" else 0.0)
                q_score = round(min(95.0, max(20.0, 0.70 * base_sc + 18.0 * comm_clarity + depth_bonus)), 2)
                feedback_vi = "Điểm ước lượng sơ bộ — chưa có câu trả lời phỏng vấn."
                strengths_vi = ""
                improvements_vi = ""
                eval_source = "Chưa PV (Ước lượng sơ bộ)"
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

        interview_mode_label = "Phỏng vấn trực tiếp" if has_real_human_answers else "Chưa phỏng vấn"
        interview_source_tag = "live_human" if has_real_human_answers else "unanswered"

        interview_doc = {
            "jd_id": analyzed_jd["jd_id"],
            "cv_id": cv["cv_id"],
            "full_name": cv.get("full_name", cv["cv_id"]),
            "interviewer_agent": self.interviewer_agent.name,
            "judge_agent": self.judge_agent.name,
            "num_questions": len(qa_transcript),
            "question_generation_source": f"Live LLM ({self.llm.model_name})" if used_live_q else "Structured Template Fallback",
            "used_live_llm": used_live_q,
            "llm_error": q_err if not used_live_q else None,
            "interactive_completed": has_real_human_answers,
            "auto_interview_completed": False,
            "interview_mode_label": interview_mode_label,
            "interview_source_tag": interview_source_tag,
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

    def conduct_unified_auto_interview(
        self,
        cv: Dict[str, Any],
        screening_result: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        num_questions: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        ULTRA-FAST 1-SHOT UNIFIED AUTO-INTERVIEW:
        Replaces `1 + 2 * N_Q` (9-11 sequential calls!) with ONE SINGLE LLM CALL per candidate
        generating all N_Q tailored questions + CV-faithful simulated answers + 3-criterion rubric grades!
        """
        t0 = time.perf_counter()
        n_q = _clamp_int(num_questions if num_questions is not None else self.num_questions, 1, 10, 4)
        redacted_cv = screening_result.get("bias_redacted_text") or self._redact_cv_text(cv)[0]
        fallback_qs = self._build_fallback_questions(analyzed_jd, screening_result, num_questions=10)
        cat_guide = ", ".join(f"Q{i + 1}:{q['category']}" for i, q in enumerate(fallback_qs[:n_q]))

        matched = screening_result.get("matched_must_have", [])
        missing = screening_result.get("missing_must_have", [])
        scr_score = float(screening_result.get("screening_score", 50.0))
        exp_years = int(cv.get("experience_years", screening_result.get("experience_years", 0)))
        cv_domain = cv.get("primary_domain", screening_result.get("primary_domain", "Unknown"))
        is_mismatch = bool(screening_result.get("is_domain_mismatch", False))

        parsed_uni = None
        uni_err = None
        if self.llm.use_live_api:
            u_sys = (
                "You are Technical_Interviewer_Agent executing a 1-shot structured technical interview & grading.\n"
                f"Generate EXACTLY {n_q} bias-free technical questions tailored to the JD & CV, "
                "simulate the candidate's realistic answer grounded strictly in their ACTUAL CV, and grade each answer.\n"
                f"{self._strictness_instruction()} {self._language_instruction()}\n"
                "DIFFERENTIATION: Strong/matched -> concrete metrics (74-92); Missing skill/junior -> honest partial (42-62); "
                "Off-domain (Mismatch=True) -> candid struggle (18-36).\n"
                f"Categories: {cat_guide}. STRICT LENGTH BUDGET per item: question<=22 words, expected_good_signals<=10 words, "
                "candidate_answer<=35 words, strengths_vi<=12 words, improvements_vi<=12 words, feedback_vi<=16 words.\n"
                "Rubric per item: technical_accuracy_40(0-40), depth_and_metrics_30(0-30), architecture_clarity_30(0-30).\n"
                "Return MINIFIED single-line STRICT JSON ONLY (no newlines or spaces for indentation):\n"
                '{"qa_items":[{"q_id":"Q1","category":"...","target_competency":"...","question":"...",'
                '"expected_good_signals":"...","candidate_answer":"...","technical_accuracy_40":28,'
                '"depth_and_metrics_30":20,"architecture_clarity_30":22,"strengths_vi":"...","improvements_vi":"...","feedback_vi":"..."}]}'
            )
            u_user = (
                f"[JD] {analyzed_jd['title']} ({analyzed_jd['level']}) | Must: {', '.join(analyzed_jd['must_have_skills'])}\n"
                f"[CANDIDATE] Exp={exp_years}y | Domain={cv_domain} | CV_Score={scr_score}/100 | Mismatch={is_mismatch}\n"
                f"Matched: {', '.join(matched) or '-'} | Missing: {', '.join(missing) or '-'}\n"
                f"{self._custom_criteria_prompt_block()}"
                f"[CV]\n{redacted_cv[:1200]}"
            )
            parsed_uni, uni_err = self.llm.chat_structured(
                u_sys,
                u_user,
                UnifiedAutoInterviewLLMOutput,
                temperature=0.2,
                max_tokens=min(2800, 450 + n_q * 300),
                tag=f"UnifiedAutoIV:{cv['cv_id']}",
                cancel_event=cancel_event,
            )

        qa_transcript: List[Dict[str, Any]] = []
        q_scores: List[float] = []
        used_live = bool(parsed_uni and len(parsed_uni.qa_items) >= 1)

        if used_live and parsed_uni is not None:
            for i, item in enumerate(parsed_uni.qa_items[:n_q], start=1):
                sc = round(
                    min(100.0, max(0.0, item.technical_accuracy_40 + item.depth_and_metrics_30 + item.architecture_clarity_30)),
                    1,
                )
                q_scores.append(sc)
                qa_transcript.append(
                    {
                        "q_id": f"Q{i}",
                        "category": item.category,
                        "target_competency": item.target_competency,
                        "question": item.question,
                        "expected_good_signals": item.expected_good_signals,
                        "candidate_answer": item.candidate_answer,
                        "answer_score_100": sc,
                        "answer_rubric": {
                            "technical_accuracy_40": round(item.technical_accuracy_40, 1),
                            "depth_and_metrics_30": round(item.depth_and_metrics_30, 1),
                            "architecture_clarity_30": round(item.architecture_clarity_30, 1),
                        },
                        "strengths_vi": item.strengths_vi,
                        "improvements_vi": item.improvements_vi,
                        "feedback_vi": item.feedback_vi,
                        "evaluation_source": f"Auto-AI 1-Shot ({self.llm.model_name})",
                    }
                )
            # Pad any missing questions cleanly from offline fallback if LLM returned fewer than n_q
            while len(qa_transcript) < n_q:
                fb_q = dict(fallback_qs[len(qa_transcript) % len(fallback_qs)])
                fb_q["q_id"] = f"Q{len(qa_transcript) + 1}"
                sim_a = self._offline_simulated_answer(cv, screening_result, fb_q)
                ev = self._offline_evaluate_answer(sim_a)
                q_scores.append(ev["score_0_100"])
                qa_transcript.append(
                    {
                        **fb_q,
                        "candidate_answer": sim_a,
                        "answer_score_100": ev["score_0_100"],
                        "answer_rubric": ev["rubric"],
                        "strengths_vi": ev["strengths_vi"],
                        "improvements_vi": ev["improvements_vi"],
                        "feedback_vi": ev["feedback_vi"],
                        "evaluation_source": f"Auto-AI + {ev['evaluation_source']}",
                    }
                )
        else:
            for fb_q in fallback_qs[:n_q]:
                sim_a = self._offline_simulated_answer(cv, screening_result, fb_q)
                ev = self._offline_evaluate_answer(sim_a, llm_err=uni_err)
                q_scores.append(ev["score_0_100"])
                qa_transcript.append(
                    {
                        **fb_q,
                        "candidate_answer": sim_a,
                        "answer_score_100": ev["score_0_100"],
                        "answer_rubric": ev["rubric"],
                        "strengths_vi": ev["strengths_vi"],
                        "improvements_vi": ev["improvements_vi"],
                        "feedback_vi": ev["feedback_vi"],
                        "evaluation_source": f"Auto-AI + {ev['evaluation_source']}",
                    }
                )

        avg_iv_score = round(sum(q_scores) / max(len(q_scores), 1), 2)
        judge_evaluation = self.evaluate_interview_questions_quality(
            questions=qa_transcript,
            analyzed_jd=analyzed_jd,
            screening_result=screening_result,
        )
        cand_elapsed = round(time.perf_counter() - t0, 2)

        auto_iv_doc = {
            "jd_id": analyzed_jd["jd_id"],
            "cv_id": cv["cv_id"],
            "full_name": cv.get("full_name", cv["cv_id"]),
            "interviewer_agent": self.interviewer_agent.name,
            "judge_agent": self.judge_agent.name,
            "num_questions": len(qa_transcript),
            "question_generation_source": f"Live LLM 1-Shot ({self.llm.model_name})" if used_live else "Offline Auto-Simulated",
            "used_live_llm": used_live,
            "llm_error": uni_err if not used_live else None,
            "interactive_completed": False,
            "auto_interview_completed": True,
            "interview_mode_label": "Tự động AI (Auto-Simulated)",
            "interview_source_tag": "auto_ai",
            "interview_score": avg_iv_score,
            "question_quality_judge": judge_evaluation,
            "qa_transcript": qa_transcript,
            "pydantic_json": {
                "unified_output": parsed_uni.model_dump() if parsed_uni is not None else None,
                "judge_output": judge_evaluation.get("pydantic_json"),
            },
            "elapsed_sec": cand_elapsed,
        }
        self.mongo.insert_document("interviews", auto_iv_doc)
        return auto_iv_doc

    def _auto_interview_single_candidate(
        self,
        cv: Dict[str, Any],
        scr: Dict[str, Any],
        analyzed_jd: Dict[str, Any],
        existing_iv: Optional[Dict[str, Any]],
        n_q: int,
        overwrite_existing: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        1-SHOT batch worker for Auto-Interview:
        - If no questions exist yet (or count mismatches on overwrite), calls `conduct_unified_auto_interview` (1 LLM call total!).
        - If questions already exist, uses `BatchAutoAnswerLLMOutput` to simulate answers & grade ALL questions in 1 SINGLE LLM call!
        """
        need_fresh = (
            not existing_iv
            or not existing_iv.get("qa_transcript")
            or (overwrite_existing and len(existing_iv.get("qa_transcript", [])) != n_q)
        )
        if need_fresh:
            return self.conduct_unified_auto_interview(
                cv=cv,
                screening_result=scr,
                analyzed_jd=analyzed_jd,
                num_questions=n_q,
                cancel_event=cancel_event,
            )

        t_cand = time.perf_counter()
        base_iv = dict(existing_iv)
        existing_qs = list(base_iv.get("qa_transcript", []))
        n_qs = len(existing_qs)

        parsed_batch = None
        batch_err = None
        if self.llm.use_live_api:
            redacted_cv = scr.get("bias_redacted_text") or self._redact_cv_text(cv)[0]
            matched = scr.get("matched_must_have", [])
            missing = scr.get("missing_must_have", [])
            scr_score = float(scr.get("screening_score", 50.0))
            exp_years = int(cv.get("experience_years", scr.get("experience_years", 0)))
            cv_domain = cv.get("primary_domain", scr.get("primary_domain", "Unknown"))
            is_mismatch = bool(scr.get("is_domain_mismatch", False))

            q_block = "\n".join(
                f"{q['q_id']} ({q.get('target_competency', '')}): {q.get('question', '')}"
                for q in existing_qs
            )
            b_sys = (
                "You are Technical_Interviewer_Agent. For EACH interview question below, simulate the candidate's realistic answer "
                "strictly faithful to their CV and grade it on the 3-criterion rubric in ONE batch JSON response.\n"
                f"{self._strictness_instruction()} {self._language_instruction()}\n"
                "DIFFERENTIATION: Strong/matched -> concrete metrics (74-92); Missing skill -> honest partial (42-62); "
                "Off-domain (Mismatch=True) -> candid struggle (18-36).\n"
                "STRICT LENGTH BUDGET per item: candidate_answer<=35 words, strengths_vi<=12 words, improvements_vi<=12 words, feedback_vi<=16 words.\n"
                "Return MINIFIED single-line STRICT JSON ONLY (no pretty indentation):\n"
                '{"answers":[{"q_id":"Q1","candidate_answer":"...","technical_accuracy_40":28,'
                '"depth_and_metrics_30":20,"architecture_clarity_30":22,"strengths_vi":"...","improvements_vi":"...","feedback_vi":"..."}]}'
            )
            b_user = (
                f"[JD] {analyzed_jd['title']} ({analyzed_jd['level']})\n"
                f"[CANDIDATE] Exp={exp_years}y | Domain={cv_domain} | CV_Score={scr_score}/100 | Mismatch={is_mismatch}\n"
                f"Matched: {', '.join(matched) or '-'} | Missing: {', '.join(missing) or '-'}\n"
                f"[CV]\n{redacted_cv[:1100]}\n\n[QUESTIONS ({n_qs})]:\n{q_block}"
            )
            parsed_batch, batch_err = self.llm.chat_structured(
                b_sys,
                b_user,
                BatchAutoAnswerLLMOutput,
                temperature=0.2,
                max_tokens=min(2600, 350 + n_qs * 260),
                tag=f"BatchAutoAns:{cv['cv_id']}",
                cancel_event=cancel_event,
            )

        ans_by_qid = {}
        if parsed_batch is not None:
            for idx_a, a_item in enumerate(parsed_batch.answers):
                ans_by_qid[a_item.q_id] = a_item
                ans_by_qid[f"__idx_{idx_a}"] = a_item

        updated_qa: List[Dict[str, Any]] = []
        q_scores: List[float] = []

        for idx_q, q_item in enumerate(existing_qs):
            matched_a = ans_by_qid.get(q_item.get("q_id")) or ans_by_qid.get(f"__idx_{idx_q}")
            if matched_a is not None:
                sc = round(
                    min(
                        100.0,
                        max(
                            0.0,
                            matched_a.technical_accuracy_40
                            + matched_a.depth_and_metrics_30
                            + matched_a.architecture_clarity_30,
                        ),
                    ),
                    1,
                )
                q_scores.append(sc)
                updated_qa.append(
                    {
                        **q_item,
                        "candidate_answer": matched_a.candidate_answer,
                        "answer_score_100": sc,
                        "answer_rubric": {
                            "technical_accuracy_40": round(matched_a.technical_accuracy_40, 1),
                            "depth_and_metrics_30": round(matched_a.depth_and_metrics_30, 1),
                            "architecture_clarity_30": round(matched_a.architecture_clarity_30, 1),
                        },
                        "strengths_vi": matched_a.strengths_vi,
                        "improvements_vi": matched_a.improvements_vi,
                        "feedback_vi": matched_a.feedback_vi,
                        "evaluation_source": f"Auto-AI Batch ({self.llm.model_name})",
                    }
                )
            else:
                sim_answer = self._offline_simulated_answer(cv, scr, q_item)
                ev = self._offline_evaluate_answer(sim_answer, llm_err=batch_err)
                q_scores.append(ev["score_0_100"])
                updated_qa.append(
                    {
                        **q_item,
                        "candidate_answer": sim_answer,
                        "answer_score_100": ev["score_0_100"],
                        "answer_rubric": ev["rubric"],
                        "strengths_vi": ev["strengths_vi"],
                        "improvements_vi": ev["improvements_vi"],
                        "feedback_vi": ev["feedback_vi"],
                        "evaluation_source": f"Auto-AI + {ev['evaluation_source']}",
                    }
                )

        avg_iv_score = round(sum(q_scores) / max(len(q_scores), 1), 2)
        cand_elapsed = round(time.perf_counter() - t_cand, 2)

        auto_iv_doc = {
            **base_iv,
            "num_questions": len(updated_qa),
            "interactive_completed": False,
            "auto_interview_completed": True,
            "interview_mode_label": "Tự động AI (Auto-Simulated)",
            "interview_source_tag": "auto_ai",
            "interview_score": avg_iv_score,
            "qa_transcript": updated_qa,
            "elapsed_sec": cand_elapsed,
        }
        self.mongo.insert_document("interviews", auto_iv_doc)
        return auto_iv_doc

    def auto_interview_all_candidates(
        self,
        existing_run: Dict[str, Any],
        target_cv_ids: Optional[List[str]] = None,
        overwrite_existing: bool = False,
        progress_callback: ProgressCallback = None,
        on_partial_result: PartialResultCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """
        Runs 1-shot parallel Auto-Simulated Interview & Grading across target candidates
        using `ThreadPoolExecutor(max_workers=self.num_workers)` with graceful cancellation.
        """
        t_start = time.perf_counter()
        analyzed_jd = existing_run["jd_analysis"]
        pool: List[Dict[str, Any]] = list(existing_run.get("candidate_pool", []))
        scr_list: List[Dict[str, Any]] = list(existing_run.get("parallel_screening", {}).get("results", []))
        scr_map = {r["cv_id"]: r for r in scr_list}
        iv_map: Dict[str, Dict[str, Any]] = dict(existing_run.get("interviews", {}))
        trace_log: List[Dict[str, Any]] = list(existing_run.get("pipeline_trace", []))
        n_q = _clamp_int(existing_run.get("num_questions", self.num_questions), 1, 10, self.num_questions)

        target_set = set(target_cv_ids) if target_cv_ids is not None else {c["cv_id"] for c in pool}
        targets = [c for c in pool if c["cv_id"] in target_set and c["cv_id"] in scr_map]
        total_targets = len(targets)

        processed = 0
        skipped = 0
        done_counter = 0
        to_run: List[Dict[str, Any]] = []

        def _notify(payload: Dict[str, Any]) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(payload)
                except Exception:
                    pass
            if on_partial_result is not None:
                try:
                    on_partial_result(payload)
                except Exception:
                    pass

        for cv in targets:
            cv_id = cv["cv_id"]
            existing_iv = iv_map.get(cv_id)
            already_graded = bool(
                existing_iv
                and (
                    existing_iv.get("interactive_completed")
                    or existing_iv.get("auto_interview_completed")
                    or existing_iv.get("interview_mode_label") == "Tự động AI (Auto-Simulated)"
                )
            )
            if already_graded and not overwrite_existing:
                skipped += 1
                done_counter += 1
                _notify(
                    {
                        "event": "interview_done",
                        "current": done_counter,
                        "done": done_counter,
                        "total": total_targets,
                        "cv_id": cv_id,
                        "full_name": cv.get("full_name", cv_id),
                        "status": "SKIPPED",
                        "interview_score": existing_iv.get("interview_score", 0),
                        "interview_source_tag": existing_iv.get("interview_source_tag", "auto_ai"),
                        "interview_doc": existing_iv,
                        "phase": "Auto-Interview",
                        "agent": self.interviewer_agent.name,
                        "engine_source": existing_iv.get("interview_mode_label", "Đã có điểm PV"),
                        "duration_sec": 0.0,
                        "details": f"Bỏ qua {cv.get('full_name', cv_id)} (đã có điểm PV: {existing_iv.get('interview_score')}/100).",
                    }
                )
            else:
                to_run.append(cv)

        if to_run and not (cancel_event is not None and cancel_event.is_set()):
            max_w = min(max(1, self.num_workers), len(to_run))

            def _worker_auto(cv_item: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                cid = cv_item["cv_id"]
                if on_partial_result is not None:
                    try:
                        on_partial_result(
                            {
                                "event": "log",
                                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                                "stage": "Auto-PV",
                                "agent": "Technical_Interviewer",
                                "cv_id": cid,
                                "message": f"Đang tự động PV & chấm {n_q} câu (1-shot) cho `{cid}` ({cv_item.get('full_name', '')})...",
                            }
                        )
                    except Exception:
                        pass
                doc = self._auto_interview_single_candidate(
                    cv=cv_item,
                    scr=scr_map[cid],
                    analyzed_jd=analyzed_jd,
                    existing_iv=iv_map.get(cid),
                    n_q=n_q,
                    overwrite_existing=overwrite_existing,
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    return None
                return cv_item, doc

            with ThreadPoolExecutor(max_workers=max_w) as executor:
                futs = [executor.submit(_worker_auto, cv) for cv in to_run]
                for fut in as_completed(futs):
                    res_pair = fut.result()
                    if res_pair is None:
                        continue
                    cv_item, auto_iv_doc = res_pair
                    cv_id = cv_item["cv_id"]
                    iv_map[cv_id] = auto_iv_doc
                    processed += 1
                    done_counter += 1
                    _notify(
                        {
                            "event": "interview_done",
                            "current": done_counter,
                            "done": done_counter,
                            "total": total_targets,
                            "cv_id": cv_id,
                            "full_name": cv_item.get("full_name", cv_id),
                            "status": "OK",
                            "interview_score": auto_iv_doc["interview_score"],
                            "interview_source_tag": "auto_ai",
                            "interview_doc": auto_iv_doc,
                            "phase": "Auto-Interview",
                            "agent": self.interviewer_agent.name,
                            "engine_source": f"Live LLM 1-Shot ({self.llm.model_name})" if self.llm.use_live_api else "Offline Auto-Simulated",
                            "duration_sec": auto_iv_doc["elapsed_sec"],
                            "details": f"Xong PV tự động ({auto_iv_doc['num_questions']} câu) cho {cv_item.get('full_name', cv_id)} -> **{auto_iv_doc['interview_score']}/100** ({auto_iv_doc['elapsed_sec']}s).",
                        }
                    )

        was_cancelled = bool(cancel_event is not None and cancel_event.is_set())
        updated_ranking = self.rank_and_audit_candidates(
            analyzed_jd=analyzed_jd,
            screening_results=scr_list,
            interview_map=iv_map,
            hr_overrides=existing_run.get("hr_overrides"),
            skip_llm_synthesis=was_cancelled,
        )

        total_elapsed = round(time.perf_counter() - t_start, 2)
        self._emit_trace(
            trace_log,
            None,
            phase=f"[Auto-PV] 1-Shot Song song ({min(max(1, self.num_workers), max(1, len(to_run)))}×)",
            agent=self.interviewer_agent.name,
            engine_source=f"Live LLM 1-Shot ({self.llm.model_name})" if self.llm.use_live_api else "Offline Auto-Simulated",
            duration_sec=total_elapsed,
            status="Stopped (Partial)" if was_cancelled else "OK",
            details=f"Đã chấm tự động {processed}/{total_targets} ứng viên (bỏ qua {skipped}) và xếp hạng lại.",
        )

        updated_run = dict(existing_run)
        updated_run["num_questions"] = n_q
        updated_run["interviews"] = iv_map
        updated_run["ranking_output"] = updated_ranking
        updated_run["pipeline_trace"] = trace_log
        if was_cancelled:
            updated_run["run_status"] = "stopped_partial"
        prev_m = dict(existing_run.get("execution_metrics", {}))
        updated_run["execution_metrics"] = {
            **prev_m,
            "last_auto_interview_sec": total_elapsed,
            "last_auto_interview_count": processed,
            "last_llm_error": self.llm.last_error,
        }
        return self.mongo.save_pipeline_run(updated_run)

    def evaluate_interview_questions_quality(
        self,
        questions: List[Dict[str, Any]],
        analyzed_jd: Dict[str, Any],
        screening_result: Dict[str, Any],
        use_llm: Optional[bool] = None,
    ) -> Dict[str, Any]:
        n_q = len(questions)
        should_call_llm = self.use_llm_quality_judge if use_llm is None else bool(use_llm)

        if should_call_llm and self.llm.use_live_api:
            j_sys = (
                "You are Interview_Quality_Judge_Agent. Grade the interview questions (1.0-5.0).\n"
                f"{self._language_instruction()}\n"
                "Return STRICT JSON ONLY:\n"
                '{"jd_relevance":4.8,"skill_gap_personalization":4.7,"technical_depth":4.6,'
                '"bias_free_fairness":5.0,"overall_score_5":4.8,"judge_comment_vi":"1 short sentence"}'
            )
            q_lines = "\n".join(f"{q['q_id']}: {q['question']}" for q in questions)
            j_user = (
                f"[JD] {analyzed_jd['title']} | Must: {', '.join(analyzed_jd['must_have_skills'])}\n"
                f"[QUESTIONS ({n_q})]:\n{q_lines}"
            )
            parsed_j, _ = self.llm.chat_structured(
                j_sys, j_user, InterviewQualityJudgeLLMOutput, temperature=0.1, max_tokens=260, tag="QualityJudge"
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

        # Default Fast Rule-Based Rubric Judge (0.00s) with strict word-boundary bias checks
        concat_q = " ".join(q.get("question", "").lower() for q in questions)
        biased_terms = [
            "tuổi", "giới tính", "kết hôn", "gia đình", "con cái", "tôn giáo",
            "gender", "age", "married", "pregnant", "religion",
        ]
        is_bias_free = not any(
            re.search(r"(?<![a-zA-ZÀ-ỹ])" + re.escape(bt) + r"(?![a-zA-ZÀ-ỹ])", concat_q)
            for bt in biased_terms
        )
        jd_skills = [s.lower() for s in analyzed_jd.get("must_have_skills", [])]
        jd_skill_hits = sum(1 for s in jd_skills if s and s in concat_q)
        rel = round(min(4.9, 4.3 + min(0.6, jd_skill_hits * 0.2)), 2)
        pers = 4.6 if (screening_result.get("matched_must_have") or screening_result.get("missing_must_have")) else 4.2
        depth = 4.6 if n_q >= 3 else 4.3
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
            "judge_comment_vi": (
                f"Bộ {n_q} câu hỏi đạt chuẩn HR Policy Section 4, bám sát kỹ năng JD và không chứa từ khóa thiên vị."
                if is_bias_free
                else "Phát hiện từ khóa nhạy cảm về nhân khẩu học trong câu hỏi — cần rà soát lại."
            ),
            "judge_source": "Rule-Based Rubric Judge (Fast)",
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
        hr_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        skip_llm_synthesis: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pass_threshold = float(analyzed_jd.get("pass_threshold", self.pass_threshold))
        cv_w = self.cv_weight
        iv_w = self.interview_weight
        hr_ov_map = hr_overrides or {}
        ranked_list: List[Dict[str, Any]] = []

        for scr in screening_results:
            cv_id = scr["cv_id"]
            sc_score = scr["screening_score"]
            if cv_id in interview_map:
                iv_doc = interview_map[cv_id]
                iv_score = iv_doc["interview_score"]
                q_judge = (iv_doc.get("question_quality_judge") or {}).get("overall_score_5")
                interactive_done = bool(iv_doc.get("interactive_completed", False))
                auto_done = bool(
                    iv_doc.get("auto_interview_completed", False)
                    or iv_doc.get("interview_mode_label") == "Tự động AI (Auto-Simulated)"
                )
                if interactive_done:
                    iv_source_tag = "live_human"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Phỏng vấn trực tiếp"
                elif auto_done:
                    iv_source_tag = "auto_ai"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Tự động AI (Auto-Simulated)"
                else:
                    iv_source_tag = "unanswered"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Chưa phỏng vấn"

                composite = round(cv_w * sc_score + iv_w * iv_score, 2)
                if interactive_done:
                    stage_status = "Đã PV trực tiếp — Đạt" if composite >= pass_threshold else "Đã PV trực tiếp — Cân nhắc"
                elif auto_done:
                    stage_status = "Đã PV tự động AI — Đạt" if composite >= pass_threshold else "Đã PV tự động AI — Cân nhắc"
                else:
                    stage_status = "Đạt vòng CV" if scr["passed_screening"] else "Trượt vòng CV"
            else:
                iv_score = round(0.88 * sc_score, 2)
                q_judge = None
                interactive_done = False
                auto_done = False
                iv_source_tag = "unanswered"
                iv_mode_label = "Chưa phỏng vấn"
                composite = round(cv_w * sc_score + iv_w * iv_score, 2)
                stage_status = "Đạt vòng CV" if scr["passed_screening"] else "Trượt vòng CV"

            hr_ov = hr_ov_map.get(cv_id, {})
            ranked_list.append(
                {
                    "jd_id": analyzed_jd["jd_id"],
                    "cv_id": cv_id,
                    "full_name": scr["full_name"],
                    "primary_domain": scr.get("primary_domain", ""),
                    "gender": scr.get("gender", "Unknown"),
                    "age": scr.get("age", 0),
                    "age_group": scr.get("age_group", "unknown"),
                    "experience_years": scr.get("experience_years", 0),
                    "screener_agent": scr.get("screener_agent", "CV_Screener_1"),
                    "must_have_match_ratio": scr.get("must_have_match_ratio", 0.0),
                    "passed_screening": scr["passed_screening"],
                    "is_domain_mismatch": bool(scr.get("is_domain_mismatch", False)),
                    "pass_fail_reason_vi": scr.get("pass_fail_reason_vi", ""),
                    "transfer_ml_score": scr.get("transfer_ml_score"),
                    "llm_score": scr.get("llm_score"),
                    "screening_score": sc_score,
                    "scoring_source": scr.get("scoring_source", ""),
                    "interview_score": iv_score,
                    "interactive_interview_done": interactive_done,
                    "auto_interview_done": auto_done,
                    "interview_source_tag": iv_source_tag,
                    "interview_mode_label": iv_mode_label,
                    "interview_question_quality_5": q_judge,
                    "final_composite_score": composite,
                    "cv_weight": cv_w,
                    "interview_weight": iv_w,
                    "stage_status": stage_status,
                    "hr_decision": hr_ov.get("decision", "Theo AI"),
                    "hr_note": hr_ov.get("note", ""),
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
                "name": r["full_name"],
                "pass": r["passed_screening"],
                "mismatch": r["is_domain_mismatch"],
                "cv": r["screening_score"],
                "iv": r["interview_score"],
                "total": r["final_composite_score"],
            }
            for r in ranked_list[:8]
        ]

        r_sys = (
            "You are Candidate_Ranker_Agent. Synthesize the shortlist & EEOC audit into a concise hiring report.\n"
            f"{self._language_instruction()}\n"
            "Keep every field SHORT (1-2 sentences; max 1 short line per candidate).\n"
            "Return MINIFIED single-line STRICT JSON ONLY:\n"
            '{"executive_summary_vi":"...","hiring_decision_notes_vi":"...",'
            '"candidate_recommendations":[{"cv_id":"CV-001","recommendation_tier":"Strong Hire|Interview Next|Hold|Reject","justification_vi":"..."}],'
            '"fairness_note_vi":"..."}'
        )
        r_user = (
            f"[JD] {analyzed_jd['title']} ({analyzed_jd['level']}) | CV/PV={int(round(cv_w*100))}/{int(round(iv_w*100))}\n"
            f"[STATS] Total={len(ranked_list)}, Passed={sum(1 for r in ranked_list if r['passed_screening'])}\n"
            f"[TOP]: {json.dumps(shortlist_brief, ensure_ascii=False)}\n"
            f"[EEOC]: PII={bias_audit['pii_redaction_enforced_pct']}%, GenderDI={bias_audit['gender_disparate_impact_ratio']}, AgeDI={bias_audit['age_disparate_impact_ratio']}"
        )

        if skip_llm_synthesis or not ranked_list:
            parsed_rank, r_err = None, None
        else:
            parsed_rank, r_err = self.llm.chat_structured(
                r_sys,
                r_user,
                RankingSynthesisLLMOutput,
                temperature=0.15,
                max_tokens=580,
                tag="Ranker",
                cancel_event=cancel_event,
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
            hiring_notes_vi = "Mời các ứng viên Đạt trả lời câu hỏi phỏng vấn kỹ thuật ngay tại mục Hồ sơ & Phỏng vấn bên dưới để đánh giá sâu thực chiến."
            fairness_note_vi = (
                f"Ẩn danh PII áp dụng cho {bias_audit['pii_redaction_enforced_pct']}% hồ sơ; "
                f"Gender DI={bias_audit['gender_disparate_impact_ratio']}, Age DI={bias_audit['age_disparate_impact_ratio']}."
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
                elif r["final_composite_score"] >= 55.0 and not r["is_domain_mismatch"]:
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
            "cv_weight": cv_w,
            "interview_weight": iv_w,
            "ranked_candidates": ranked_list,
            "bias_audit": bias_audit,
            "executive_summary_vi": executive_summary_vi,
            "hiring_decision_notes_vi": hiring_notes_vi,
            "fairness_note_vi": fairness_note_vi,
            "ranker_source": f"Live LLM ({self.llm.model_name})" if used_live_ranker else "Composite Rule Synthesis (Fast)",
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

    def update_ranking_scores_fast(
        self,
        existing_run: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Instant (0.00s) pure-math update of interview scores, composite scores, and ranks (ZERO LLM calls)."""
        analyzed_jd = existing_run.get("jd_analysis", {})
        pass_threshold = float(analyzed_jd.get("pass_threshold", self.pass_threshold))
        iv_map = existing_run.get("interviews", {})
        hr_ov_map = existing_run.get("hr_overrides", {})
        prev_rank_out = dict(existing_run.get("ranking_output", {}))
        prev_cands = [dict(c) for c in prev_rank_out.get("ranked_candidates", [])]

        cv_w = self.cv_weight
        iv_w = self.interview_weight

        if not prev_cands:
            return self.rank_and_audit_candidates(
                analyzed_jd=analyzed_jd,
                screening_results=existing_run.get("parallel_screening", {}).get("results", []),
                interview_map=iv_map,
                hr_overrides=hr_ov_map,
                skip_llm_synthesis=True,
            )

        for r in prev_cands:
            cv_id = r["cv_id"]
            sc_score = float(r.get("screening_score", 0.0))
            if cv_id in iv_map:
                iv_doc = iv_map[cv_id]
                iv_score = float(iv_doc.get("interview_score", 0.0))
                interactive_done = bool(iv_doc.get("interactive_completed", False))
                auto_done = bool(
                    iv_doc.get("auto_interview_completed", False)
                    or iv_doc.get("interview_mode_label") == "Tự động AI (Auto-Simulated)"
                )
                if interactive_done:
                    iv_source_tag = "live_human"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Phỏng vấn trực tiếp"
                elif auto_done:
                    iv_source_tag = "auto_ai"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Tự động AI (Auto-Simulated)"
                else:
                    iv_source_tag = "unanswered"
                    iv_mode_label = iv_doc.get("interview_mode_label") or "Chưa phỏng vấn"
                composite = round(cv_w * sc_score + iv_w * iv_score, 2)
                if interactive_done:
                    stage_status = "Đã PV trực tiếp — Đạt" if composite >= pass_threshold else "Đã PV trực tiếp — Cân nhắc"
                elif auto_done:
                    stage_status = "Đã PV tự động AI — Đạt" if composite >= pass_threshold else "Đã PV tự động AI — Cân nhắc"
                else:
                    stage_status = "Đạt vòng CV" if r.get("passed_screening") else "Trượt vòng CV"
                r["interview_score"] = iv_score
                r["interactive_interview_done"] = interactive_done
                r["auto_interview_done"] = auto_done
                r["interview_source_tag"] = iv_source_tag
                r["interview_mode_label"] = iv_mode_label
                r["final_composite_score"] = composite
                r["cv_weight"] = cv_w
                r["interview_weight"] = iv_w
                r["stage_status"] = stage_status
            else:
                r["final_composite_score"] = round(cv_w * sc_score + iv_w * float(r.get("interview_score", 0.0)), 2)
                r["cv_weight"] = cv_w
                r["interview_weight"] = iv_w

            hr_ov = hr_ov_map.get(cv_id, {})
            if hr_ov:
                r["hr_decision"] = hr_ov.get("decision", r.get("hr_decision", "Theo AI"))
                r["hr_note"] = hr_ov.get("note", r.get("hr_note", ""))

        prev_cands.sort(
            key=lambda x: (bool(x.get("passed_screening")), float(x.get("final_composite_score", 0.0)), float(x.get("screening_score", 0.0))),
            reverse=True,
        )
        for rank_idx, item in enumerate(prev_cands, start=1):
            item["ai_rank"] = rank_idx

        prev_rank_out["cv_weight"] = cv_w
        prev_rank_out["interview_weight"] = iv_w
        prev_rank_out["ranked_candidates"] = prev_cands
        return prev_rank_out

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
    # STEP 5: FULL PIPELINE, INCREMENTAL RUN & SINGLE RESCREEN ORCHESTRATOR
    # -------------------------------------------------------------------------
    def run_hierarchical_pipeline(
        self,
        jd: Dict[str, Any],
        cvs: List[Dict[str, Any]],
        interview_mode: str = "passed_only",
        auto_interview_mode: str = "questions_only",
        max_auto_interviews: int = 4,
        interview_all_candidates: Optional[bool] = None,
        num_questions: Optional[int] = None,
        parser_duration_sec: float = 0.0,
        progress_callback: ProgressCallback = None,
        on_partial_result: PartialResultCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        pipeline_start = time.perf_counter()
        jd_id = jd["jd_id"]
        n_q = _clamp_int(num_questions if num_questions is not None else self.num_questions, 1, 10, self.num_questions)
        run_id = f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{jd_id[:12]}"
        trace_log: List[Dict[str, Any]] = []

        if interview_all_candidates is True:
            interview_mode = "all"

        def _is_cancelled() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        def _notify_partial(payload: Dict[str, Any]) -> None:
            if on_partial_result is not None:
                try:
                    on_partial_result({**payload, "pipeline_elapsed_sec": round(time.perf_counter() - pipeline_start, 1)})
                except Exception:
                    pass

        def _log_live(stage: str, agent: str, msg: str, cv_id: str = "") -> None:
            _notify_partial(
                {
                    "event": "log",
                    "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    "stage": stage,
                    "agent": agent,
                    "cv_id": cv_id,
                    "message": msg,
                }
            )

        logger_pipe.info(
            "=== START PIPELINE run_id=%s | jd=%s | cvs=%d | num_q=%d | iv_mode=%s | auto_iv=%s | workers=%d | live_llm=%s (%s) ===",
            run_id,
            jd_id,
            len(cvs),
            n_q,
            interview_mode,
            auto_interview_mode,
            self.num_workers,
            self.llm.use_live_api,
            self.llm.model_name,
        )

        self.mongo.reset_run(jd_id=jd_id, preserve_saved_runs=True)

        # Stage 1: JD_Analyzer + RAG (Cached)
        _notify_partial({"event": "stage", "progress": 0.05, "message": "Bước 1/5: JD_Analyzer đang phân tích JD & HR Policy RAG..."})
        _log_live("1. JD_Analyzer", "JD_Analyzer", f"Đang phân tích JD '{jd.get('title', '')}' bằng {self.llm.model_name}...")
        t1 = time.perf_counter()
        analyzed_jd = self.analyze_jd(jd, cancel_event=cancel_event)
        _notify_partial({"event": "jd_analyzed", "jd_analysis": analyzed_jd, "progress": 0.12})
        _log_live(
            "1. JD_Analyzer",
            "JD_Analyzer",
            f"Hoàn tất phân tích JD ({analyzed_jd['elapsed_sec']}s): {len(analyzed_jd['must_have_skills'])} kỹ năng bắt buộc ({', '.join(analyzed_jd['must_have_skills'][:5])}).",
        )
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
        _notify_partial({"event": "stage", "progress": 0.14, "message": f"Bước 2/5: Đang chuẩn hóa & ẩn danh PII cho {len(cvs)} CV..."})
        t2 = time.perf_counter()
        total_pii_redacted = 0
        for cv in cvs:
            red_txt, pii_stats = self._redact_cv_text(cv)
            cv["bias_redacted_text"] = red_txt
            cv["pii_redaction_stats"] = pii_stats
            total_pii_redacted += pii_stats.get("total", 0)
        _log_live("2. PII Redaction", "CVDoclingParser", f"Đã ẩn danh {total_pii_redacted} mục PII cho {len(cvs)} hồ sơ.")
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="2. Multi-Tier Parser & Ẩn danh PII",
            agent="CVDoclingParser",
            engine_source=self.parser.engine_name,
            duration_sec=parser_duration_sec + (time.perf_counter() - t2),
            status="OK",
            details=(
                f"Đã trích xuất toàn văn cho {len(cvs)} hồ sơ; "
                + (
                    f"ẩn danh {total_pii_redacted} mục PII ({', '.join(self.pii_redact_fields)})."
                    if self.enable_pii_redaction
                    else "đang tắt ẩn danh PII."
                )
            ),
        )

        # Stage 3: N x Parallel CV_Screener
        screening_results: List[Dict[str, Any]] = []
        parallel_screening = {"results": [], "parallel_workers": self.num_workers, "elapsed_ms": 0.0, "elapsed_sec": 0.0, "shard_sizes": []}
        if not _is_cancelled():
            _notify_partial(
                {
                    "event": "stage",
                    "progress": 0.16,
                    "message": f"Bước 3/5: {self.num_workers}× CV_Screener đang chấm song song 0/{len(cvs)} ứng viên...",
                }
            )
            t3 = time.perf_counter()

            def _on_scr_partial(ev: Dict[str, Any]) -> None:
                if ev.get("event") == "cv_screened":
                    frac = ev["done"] / max(ev["total"], 1)
                    _notify_partial(
                        {
                            **ev,
                            "progress": round(0.16 + 0.44 * frac, 3),
                            "message": f"Bước 3/5: Đã chấm CV xong {ev['done']}/{ev['total']} ứng viên ({self.num_workers} workers song song)...",
                        }
                    )
                else:
                    _notify_partial(ev)

            parallel_screening = self.screen_cvs_parallel(
                cvs,
                analyzed_jd,
                is_incremental=False,
                on_partial_result=_on_scr_partial,
                cancel_event=cancel_event,
            )
            screening_results = parallel_screening["results"]
            live_cnt = sum(1 for r in screening_results if r.get("used_live_llm"))
            tm_cnt = sum(1 for r in screening_results if r.get("transfer_ml_score") is not None)
            llm_pct = int(round(self.llm_weight * 100))
            tm_pct = int(round(self.transfer_weight * 100))
            scr_engine_desc = (
                f"{llm_pct}% {self.llm.model_name} ({live_cnt}/{len(screening_results)}) + {tm_pct}% MiniLM CPU ({tm_cnt}/{len(screening_results)})"
                if live_cnt > 0
                else f"MiniLM CPU ({tm_cnt}/{len(screening_results)}) + Policy Rubric (Offline)"
            )
            self._emit_trace(
                trace_log,
                progress_callback,
                phase=f"3. CV_Screener ({parallel_screening['parallel_workers']}× Song song: MiniLM + Qwen2.5-72B)",
                agent=f"CV_Screener_1..{parallel_screening['parallel_workers']}",
                engine_source=scr_engine_desc,
                duration_sec=time.perf_counter() - t3,
                status="Stopped (Partial)" if _is_cancelled() else ("OK" if (not self.llm.use_live_api or live_cnt == len(cvs)) else "Fallback"),
                details=(
                    f"Phân tải {parallel_screening['shard_sizes']} CV; "
                    f"Đạt vòng CV: {sum(1 for r in screening_results if r['passed_screening'])}/{len(screening_results)}."
                ),
            )
        else:
            live_cnt = 0
            llm_pct = int(round(self.llm_weight * 100))
            tm_pct = int(round(self.transfer_weight * 100))

        # Stage 4: PARALLEL Technical_Interviewer (1-Shot Unified Auto-IV OR 1-Shot Questions)
        interview_map: Dict[str, Dict[str, Any]] = {}
        if not _is_cancelled() and screening_results:
            t4 = time.perf_counter()
            cv_lookup = {c["cv_id"]: c for c in cvs}
            sorted_scr = sorted(screening_results, key=lambda x: x["screening_score"], reverse=True)

            if auto_interview_mode == "auto_all" or interview_mode == "all":
                targets = sorted_scr
            elif interview_mode == "passed_only" or auto_interview_mode == "auto_passed":
                passed_targets = [s for s in sorted_scr if s["passed_screening"]]
                targets = passed_targets if passed_targets else sorted_scr[: min(len(sorted_scr), 2)]
            else:
                passed_targets = [s for s in sorted_scr if s["passed_screening"]]
                targets = (
                    passed_targets
                    if len(passed_targets) >= max_auto_interviews
                    else sorted_scr[: min(len(sorted_scr), max(max_auto_interviews, len(passed_targets)))]
                )

            auto_cv_ids = set()
            if auto_interview_mode == "auto_all":
                auto_cv_ids = {s["cv_id"] for s in sorted_scr}
            elif auto_interview_mode == "auto_passed":
                auto_cv_ids = {s["cv_id"] for s in sorted_scr if s["passed_screening"]}

            iv_workers = min(max(1, self.num_workers), max(1, len(targets)))
            mode_txt = "1-Shot Tự động PV & Chấm điểm" if auto_cv_ids else "Sinh bộ câu hỏi"
            _notify_partial(
                {
                    "event": "stage",
                    "progress": 0.62,
                    "message": f"Bước 4/5: {mode_txt} ({iv_workers}× Song song) cho 0/{len(targets)} ứng viên...",
                }
            )

            def _run_stage4_candidate(scr_item: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
                if _is_cancelled():
                    return None
                cid = scr_item["cv_id"]
                cv_item = cv_lookup[cid]
                if cid in auto_cv_ids:
                    _log_live("4. Tech_Interviewer", "Technical_Interviewer", f"Đang chạy 1-Shot PV (sinh {n_q} câu + trả lời + chấm) cho `{cid}` ({cv_item.get('full_name','')})...", cv_id=cid)
                    iv_doc = self.conduct_unified_auto_interview(
                        cv=cv_item,
                        screening_result=scr_item,
                        analyzed_jd=analyzed_jd,
                        num_questions=n_q,
                        cancel_event=cancel_event,
                    )
                else:
                    _log_live("4. Tech_Interviewer", "Technical_Interviewer", f"Đang sinh bộ {n_q} câu hỏi cá nhân hóa cho `{cid}` ({cv_item.get('full_name','')})...", cv_id=cid)
                    iv_doc = self.conduct_technical_interview(
                        cv=cv_item,
                        screening_result=scr_item,
                        analyzed_jd=analyzed_jd,
                        num_questions=n_q,
                        cancel_event=cancel_event,
                    )
                if _is_cancelled():
                    return None
                return cid, iv_doc

            if targets:
                with ThreadPoolExecutor(max_workers=iv_workers) as executor:
                    futs = [executor.submit(_run_stage4_candidate, scr) for scr in targets]
                    iv_done = 0
                    for fut in as_completed(futs):
                        res_pair = fut.result()
                        if res_pair is None:
                            continue
                        cid, iv_doc = res_pair
                        interview_map[cid] = iv_doc
                        iv_done += 1
                        frac_iv = iv_done / max(len(targets), 1)
                        _log_live(
                            "4. Tech_Interviewer",
                            "Technical_Interviewer",
                            f"Hoàn tất `{cid}` ({iv_doc.get('full_name','')}): {iv_doc['num_questions']} câu • Điểm PV **{iv_doc['interview_score']}/100** ({iv_doc['elapsed_sec']}s)",
                            cv_id=cid,
                        )
                        _notify_partial(
                            {
                                "event": "interview_done",
                                "done": iv_done,
                                "total": len(targets),
                                "cv_id": cid,
                                "interview_score": iv_doc["interview_score"],
                                "interview_source_tag": iv_doc.get("interview_source_tag", "unanswered"),
                                "interview_doc": iv_doc,
                                "progress": round(0.62 + 0.30 * frac_iv, 3),
                                "message": f"Bước 4/5: Hoàn tất PV {iv_done}/{len(targets)} ứng viên ({iv_workers} workers song song)...",
                            }
                        )

            live_iv_cnt = sum(1 for v in interview_map.values() if v.get("used_live_llm"))
            auto_done_cnt = sum(1 for v in interview_map.values() if v.get("auto_interview_completed"))
            avg_judge = (
                round(
                    sum(v["question_quality_judge"]["overall_score_5"] for v in interview_map.values())
                    / max(len(interview_map), 1),
                    2,
                )
                if interview_map
                else 0.0
            )
            judge_mode_lbl = "LLM Judge" if self.use_llm_quality_judge else "Fast Rule Judge"
            self._emit_trace(
                trace_log,
                progress_callback,
                phase=f"4. Tech_Interviewer ({iv_workers}× Song song) & {judge_mode_lbl}",
                agent="Technical_Interviewer + Judge",
                engine_source=(
                    f"Live LLM 1-Shot ({self.llm.model_name}) ({live_iv_cnt}/{len(interview_map)})"
                    if live_iv_cnt > 0
                    else "Template Fallback"
                ),
                duration_sec=time.perf_counter() - t4,
                status="Stopped (Partial)" if _is_cancelled() else ("OK" if (not self.llm.use_live_api or live_iv_cnt == len(interview_map)) else "Fallback"),
                details=(
                    f"Xử lý song song {len(interview_map)} ứng viên ({n_q} câu/người"
                    + (f", 1-Shot Auto-PV: {auto_done_cnt}" if auto_done_cnt > 0 else "")
                    + f"); Judge TB: {avg_judge}/5.0."
                ),
            )

        # Stage 5: Ranker & EEOC Bias Audit (always runs fast math fallback if cancelled so partial run is valid!)
        was_cancelled = _is_cancelled()
        _notify_partial(
            {
                "event": "stage",
                "progress": 0.94,
                "message": "Đang lưu kết quả phần đã xử lý xong..." if was_cancelled else "Bước 5/5: Ranker_Agent đang tổng hợp xếp hạng & EEOC Audit...",
            }
        )
        t5 = time.perf_counter()
        completed_pool_ids = {r["cv_id"] for r in screening_results}
        effective_pool = [c for c in cvs if c["cv_id"] in completed_pool_ids] if was_cancelled and screening_results else cvs
        ranking_output = self.rank_and_audit_candidates(
            analyzed_jd,
            screening_results,
            interview_map,
            skip_llm_synthesis=was_cancelled,
            cancel_event=cancel_event,
        )
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="5. Ranker_Agent & EEOC Bias Audit",
            agent=self.ranker_agent.name,
            engine_source=ranking_output["ranker_source"],
            duration_sec=time.perf_counter() - t5,
            status="Stopped (Partial)" if was_cancelled else ("OK" if ranking_output.get("used_live_llm") or not self.llm.use_live_api else "Fallback"),
            details=f"Xếp hạng {ranking_output['total_candidates']} ứng viên (Đạt: {ranking_output['shortlisted_count']}).",
        )

        total_sec = round(time.perf_counter() - pipeline_start, 2)
        used_any_live = bool(live_cnt > 0 or analyzed_jd.get("used_live_llm"))
        run_snapshot: Dict[str, Any] = {
            "run_id": run_id,
            "jd_id": jd_id,
            "jd_title": analyzed_jd["title"],
            "run_status": "stopped_partial" if was_cancelled else "completed",
            "num_questions": n_q,
            "auto_interview_mode": auto_interview_mode,
            "config_snapshot": {
                "llm_weight": self.llm_weight,
                "transfer_weight": self.transfer_weight,
                "cv_weight": self.cv_weight,
                "interview_weight": self.interview_weight,
                "num_workers": self.num_workers,
                "strictness_mode": self.strictness_mode,
                "output_language": self.output_language,
                "enable_pii_redaction": self.enable_pii_redaction,
                "pii_redact_fields": self.pii_redact_fields,
                "use_llm_quality_judge": self.use_llm_quality_judge,
                "pass_threshold": self.pass_threshold,
                "num_questions": n_q,
                "hr_custom_criteria": self.hr_custom_criteria,
            },
            "llm_model": self.llm.model_name if used_any_live else "Offline Fallback",
            "llm_mode": (
                f"Live {self.llm.model_name} ({llm_pct}%) + MiniLM CPU ({tm_pct}%)"
                if used_any_live
                else "Offline Fallback (MiniLM CPU + Rubric)"
            ),
            "used_live_llm": used_any_live,
            "transfer_model": (
                self.transfer_matcher.get_status_info()["weights_file"]
                if (self.transfer_matcher and self.transfer_matcher.available)
                else "Unavailable"
            ),
            "jd_raw": jd,
            "jd_analysis": analyzed_jd,
            "candidate_pool": effective_pool,
            "parallel_screening": parallel_screening,
            "interviews": interview_map,
            "ranking_output": ranking_output,
            "hr_overrides": {},
            "pipeline_trace": trace_log,
            "execution_metrics": {
                "total_pipeline_ms": round(total_sec * 1000.0, 2),
                "total_pipeline_sec": total_sec,
                "parallel_screening_ms": parallel_screening["elapsed_ms"],
                "parallel_screening_sec": parallel_screening["elapsed_sec"],
                "candidates_processed": len(screening_results),
                "candidates_requested": len(cvs),
                "parallel_workers": parallel_screening["parallel_workers"],
                "num_questions": n_q,
                "live_llm_calls": self.llm.live_success_count,
                "fallback_count": self.llm.fallback_count,
                "last_llm_error": self.llm.last_error,
            },
        }
        logger_pipe.info(
            "=== DONE PIPELINE run_id=%s status=%s in %.2fs | live_calls=%d | fallbacks=%d ===",
            run_id,
            run_snapshot["run_status"],
            total_sec,
            self.llm.live_success_count,
            self.llm.fallback_count,
        )
        return self.mongo.save_pipeline_run(run_snapshot)

    def add_candidates_incremental(
        self,
        existing_run: Dict[str, Any],
        new_cvs: List[Dict[str, Any]],
        interview_new_candidates: bool = True,
        num_questions: Optional[int] = None,
        parser_duration_sec: float = 0.0,
        progress_callback: ProgressCallback = None,
        on_partial_result: PartialResultCallback = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        inc_start = time.perf_counter()
        analyzed_jd = existing_run["jd_analysis"]
        n_q = _clamp_int(
            num_questions if num_questions is not None else existing_run.get("num_questions", self.num_questions),
            1,
            10,
            4,
        )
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

        t2 = time.perf_counter()
        for cv in new_cvs:
            red_txt, pii_stats = self._redact_cv_text(cv)
            cv["bias_redacted_text"] = red_txt
            cv["pii_redaction_stats"] = pii_stats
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
        new_scr_out = self.screen_cvs_parallel(
            new_cvs,
            analyzed_jd,
            is_incremental=True,
            on_partial_result=on_partial_result,
            cancel_event=cancel_event,
        )
        new_scr_results = new_scr_out["results"]
        live_cnt = sum(1 for r in new_scr_results if r.get("used_live_llm"))
        llm_pct = int(round(self.llm_weight * 100))
        tm_pct = int(round(self.transfer_weight * 100))
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="[Bổ sung] CV_Screener (MiniLM + Qwen2.5-72B)",
            agent=f"CV_Screener_1..{new_scr_out['parallel_workers']}",
            engine_source=f"{llm_pct}% {self.llm.model_name} ({live_cnt}/{len(new_cvs)}) + {tm_pct}% MiniLM CPU" if live_cnt > 0 else "Offline Fallback",
            duration_sec=time.perf_counter() - t3,
            status="OK" if (not self.llm.use_live_api or live_cnt == len(new_cvs)) else "Fallback",
            details=f"Chấm xong {len(new_scr_results)} CV mới (Đạt: {sum(1 for r in new_scr_results if r['passed_screening'])}/{len(new_scr_results)}).",
        )

        if interview_new_candidates and new_scr_results and not (cancel_event is not None and cancel_event.is_set()):
            t4 = time.perf_counter()
            new_cv_lookup = {c["cv_id"]: c for c in new_cvs}
            inc_w = min(max(1, self.num_workers), len(new_scr_results))
            with ThreadPoolExecutor(max_workers=inc_w) as executor:
                fut_map = {
                    executor.submit(
                        self.conduct_technical_interview,
                        new_cv_lookup[scr["cv_id"]],
                        scr,
                        analyzed_jd,
                        None,
                        n_q,
                        cancel_event,
                    ): scr["cv_id"]
                    for scr in new_scr_results
                }
                iv_done = 0
                for fut in as_completed(fut_map):
                    cid = fut_map[fut]
                    iv_doc = fut.result()
                    existing_interviews[cid] = iv_doc
                    iv_done += 1
                    if on_partial_result is not None:
                        try:
                            on_partial_result(
                                {
                                    "event": "interview_done",
                                    "done": iv_done,
                                    "total": len(new_scr_results),
                                    "cv_id": cid,
                                    "interview_score": iv_doc["interview_score"],
                                    "interview_source_tag": iv_doc.get("interview_source_tag", "unanswered"),
                                    "interview_doc": iv_doc,
                                }
                            )
                        except Exception:
                            pass
            self._emit_trace(
                trace_log,
                progress_callback,
                phase=f"[Bổ sung] Tech_Interviewer ({inc_w}× Song song)",
                agent="Technical_Interviewer",
                engine_source=f"Live LLM ({self.llm.model_name})" if self.llm.use_live_api else "Template Fallback",
                duration_sec=time.perf_counter() - t4,
                status="OK",
                details=f"Sinh bộ {n_q} câu hỏi song song cho {len(new_scr_results)} CV mới.",
            )

        added_ids = {r["cv_id"] for r in new_scr_results}
        merged_pool = existing_pool + [c for c in new_cvs if c["cv_id"] in added_ids]
        merged_screenings = sorted(existing_screenings + new_scr_results, key=lambda r: r["cv_id"])

        t5 = time.perf_counter()
        updated_ranking = self.rank_and_audit_candidates(
            analyzed_jd,
            merged_screenings,
            existing_interviews,
            hr_overrides=existing_run.get("hr_overrides"),
            skip_llm_synthesis=bool(cancel_event is not None and cancel_event.is_set()),
        )
        self._emit_trace(
            trace_log,
            progress_callback,
            phase="[Bổ sung] Ranker_Agent Xếp hạng lại & EEOC Audit",
            agent=self.ranker_agent.name,
            engine_source=updated_ranking["ranker_source"],
            duration_sec=time.perf_counter() - t5,
            status="OK",
            details=f"Tổng {len(merged_pool)} ứng viên (+{len(new_scr_results)} mới); Đạt: {updated_ranking['shortlisted_count']}.",
        )

        inc_sec = round(time.perf_counter() - inc_start, 2)
        prev_metrics = dict(existing_run.get("execution_metrics", {}))
        prev_shards = list(existing_run.get("parallel_screening", {}).get("shard_sizes", []))
        new_shards = list(new_scr_out["shard_sizes"])
        max_len = max(len(prev_shards), len(new_shards), 1)
        merged_shards = [
            (prev_shards[i] if i < len(prev_shards) else 0) + (new_shards[i] if i < len(new_shards) else 0)
            for i in range(max_len)
        ]

        updated_run = dict(existing_run)
        updated_run["num_questions"] = n_q
        updated_run["candidate_pool"] = merged_pool
        updated_run["parallel_screening"] = {
            "results": merged_screenings,
            "parallel_workers": max(
                existing_run.get("parallel_screening", {}).get("parallel_workers", self.num_workers),
                new_scr_out["parallel_workers"],
            ),
            "elapsed_ms": round(existing_run.get("parallel_screening", {}).get("elapsed_ms", 0.0) + new_scr_out["elapsed_ms"], 2),
            "elapsed_sec": round(existing_run.get("parallel_screening", {}).get("elapsed_sec", 0.0) + new_scr_out["elapsed_sec"], 2),
            "shard_sizes": merged_shards,
        }
        updated_run["interviews"] = existing_interviews
        updated_run["ranking_output"] = updated_ranking
        updated_run["pipeline_trace"] = trace_log
        updated_run["execution_metrics"] = {
            **prev_metrics,
            "total_pipeline_sec": round(prev_metrics.get("total_pipeline_sec", 0.0) + inc_sec, 2),
            "total_pipeline_ms": round((prev_metrics.get("total_pipeline_sec", 0.0) + inc_sec) * 1000.0, 2),
            "last_incremental_sec": inc_sec,
            "last_incremental_added": len(new_scr_results),
            "candidates_processed": len(merged_pool),
            "last_llm_error": self.llm.last_error,
        }
        return self.mongo.save_pipeline_run(updated_run)

    def rescreen_single_candidate(
        self,
        existing_run: Dict[str, Any],
        cv_id: str,
    ) -> Dict[str, Any]:
        """Re-screens a single candidate without re-running the entire pool, then re-ranks & persists."""
        t0 = time.perf_counter()
        analyzed_jd = dict(existing_run["jd_analysis"])
        analyzed_jd["pass_threshold"] = self.pass_threshold
        pool = list(existing_run.get("candidate_pool", []))
        cv = next((c for c in pool if c["cv_id"] == cv_id), None)
        if cv is None:
            raise ValueError(f"CV {cv_id} not found in pipeline run")

        bias_chunks = self.rag.retrieve("Chính sách chống thiên vị ẩn danh giới tính tuổi tác PII", top_k=1)
        bias_citation = bias_chunks[0]["title"] if bias_chunks else "SECTION 3: BIAS-AWARE POLICY"

        new_scr = self._screen_single_cv(
            cv=cv,
            analyzed_jd=analyzed_jd,
            worker_agent=self.cv_screener_agents[0],
            bias_policy_citation=bias_citation,
            is_incremental=False,
        )
        self.mongo.insert_document("cv_screenings", new_scr)

        scr_results = [
            new_scr if r["cv_id"] == cv_id else r
            for r in existing_run.get("parallel_screening", {}).get("results", [])
        ]
        if not any(r["cv_id"] == cv_id for r in scr_results):
            scr_results.append(new_scr)
        scr_results.sort(key=lambda r: r["cv_id"])

        iv_map = dict(existing_run.get("interviews", {}))
        updated_ranking = self.rank_and_audit_candidates(
            analyzed_jd=analyzed_jd,
            screening_results=scr_results,
            interview_map=iv_map,
            hr_overrides=existing_run.get("hr_overrides"),
            skip_llm_synthesis=True,
        )

        trace_log = list(existing_run.get("pipeline_trace", []))
        self._emit_trace(
            trace_log,
            None,
            phase=f"[Chấm lại 1 CV] {cv_id}",
            agent=self.cv_screener_agents[0].name,
            engine_source=new_scr["scoring_source"],
            duration_sec=time.perf_counter() - t0,
            status="OK",
            details=f"Chấm lại {cv.get('full_name', cv_id)} -> Điểm CV: {new_scr['screening_score']}/100 ({'ĐẠT' if new_scr['passed_screening'] else 'TRƯỢT'}).",
        )

        updated_run = dict(existing_run)
        updated_run["jd_analysis"] = analyzed_jd
        updated_run["parallel_screening"] = {
            **existing_run.get("parallel_screening", {}),
            "results": scr_results,
        }
        updated_run["ranking_output"] = updated_ranking
        updated_run["pipeline_trace"] = trace_log
        return self.mongo.save_pipeline_run(updated_run)


# =============================================================================
# BACKGROUND LIVE JOB RUNNER (ENABLES NON-BLOCKING LIVE INSPECTION & CANCEL)
# =============================================================================
class BackgroundPipelineJob:
    """
    Runs a pipeline, incremental batch, or auto-interview job in a background daemon thread
    so the Streamlit UI remains 100% interactive while loading:
    - Users can inspect already-completed candidates' CV rubric & Interview Q&A LIVE
    - Users can watch granular per-agent step logs in real time
    - Users can click Stop -> Confirm to gracefully abort & save all completed candidates
    """

    def __init__(
        self,
        job_type: str,
        title: str,
        total_cvs: int,
        candidate_pool: List[Dict[str, Any]],
        initial_screenings: Optional[Dict[str, Dict[str, Any]]] = None,
        initial_interviews: Optional[Dict[str, Dict[str, Any]]] = None,
        initial_jd_analysis: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.job_id = f"JOB-{int(time.time() * 1000) % 1000000}"
        self.job_type = job_type
        self.title = title
        self.started_at = time.perf_counter()
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()

        self._status: str = "running"  # running | cancelling | completed | stopped_partial | error
        self._progress: float = 0.02
        self._stage_message: str = "Đang khởi tạo tác tử..."
        self._total_cvs: int = max(1, total_cvs)
        self._scr_done: int = len(initial_screenings or {})
        self._iv_done: int = 0
        self._iv_total: int = 0
        self._jd_analysis: Optional[Dict[str, Any]] = initial_jd_analysis
        self._pool_map: Dict[str, Dict[str, Any]] = {c["cv_id"]: c for c in candidate_pool}
        self._screenings: Dict[str, Dict[str, Any]] = dict(initial_screenings or {})
        self._interviews: Dict[str, Dict[str, Any]] = dict(initial_interviews or {})
        self._live_logs: List[Dict[str, Any]] = []
        self._trace_steps: List[Dict[str, Any]] = []
        self._final_result: Optional[Dict[str, Any]] = None
        self._error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    def _on_trace(self, step: Dict[str, Any]) -> None:
        with self._lock:
            self._trace_steps.append(dict(step))

    def _on_partial(self, ev: Dict[str, Any]) -> None:
        evt = ev.get("event")
        with self._lock:
            if "progress" in ev:
                self._progress = max(self._progress, min(0.99, float(ev["progress"])))
            if ev.get("message") and evt in ("stage", "cv_screened", "interview_done"):
                self._stage_message = str(ev["message"])
            if evt == "jd_analyzed":
                self._jd_analysis = ev.get("jd_analysis")
            elif evt == "cv_screened":
                res = ev.get("result")
                if res:
                    self._screenings[res["cv_id"]] = res
                self._scr_done = int(ev.get("done", len(self._screenings)))
                self._total_cvs = max(self._total_cvs, int(ev.get("total", self._total_cvs)))
            elif evt == "interview_done":
                cid = ev.get("cv_id")
                iv_doc = ev.get("interview_doc")
                if cid and iv_doc:
                    self._interviews[cid] = iv_doc
                self._iv_done = int(ev.get("done", self._iv_done + 1))
                self._iv_total = max(self._iv_total, int(ev.get("total", self._iv_done)))
                if self.job_type == "auto_interview":
                    self._progress = max(self._progress, min(0.98, self._iv_done / max(self._iv_total, 1)))
                    self._stage_message = f"Tự động PV: Hoàn tất {self._iv_done}/{self._iv_total} ứng viên..."
                if ev.get("details"):
                    self._live_logs.append(
                        {
                            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                            "stage": ev.get("phase", "Auto-PV"),
                            "agent": ev.get("agent", "Technical_Interviewer"),
                            "cv_id": cid or "",
                            "message": ev["details"],
                        }
                    )
            elif evt == "log":
                self._live_logs.append(
                    {
                        "time": ev.get("time", datetime.now(timezone.utc).strftime("%H:%M:%S")),
                        "stage": ev.get("stage", ""),
                        "agent": ev.get("agent", ""),
                        "cv_id": ev.get("cv_id", ""),
                        "message": ev.get("message", ""),
                    }
                )
                if len(self._live_logs) > 200:
                    self._live_logs = self._live_logs[-200:]

    def start(self, target_fn: Callable[..., Dict[str, Any]], **kwargs: Any) -> None:
        def _runner() -> None:
            try:
                res = target_fn(
                    progress_callback=self._on_trace,
                    on_partial_result=self._on_partial,
                    cancel_event=self.cancel_event,
                    **kwargs,
                )
                with self._lock:
                    self._final_result = res
                    self._progress = 1.0
                    self._status = "stopped_partial" if self.cancel_event.is_set() else "completed"
                    self._stage_message = (
                        "⏹️ Đã dừng theo yêu cầu & lưu toàn bộ ứng viên đã hoàn tất!"
                        if self._status == "stopped_partial"
                        else "✅ Hoàn tất toàn bộ quy trình!"
                    )
            except Exception as exc:
                logger_pipe.exception("[BackgroundPipelineJob] Exception: %s", exc)
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._status = "error"
                    self._stage_message = f"❌ Lỗi xử lý: {self._error}"

        self._thread = threading.Thread(target=_runner, daemon=True, name=self.job_id)
        self._thread.start()

    def request_cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            if self._status == "running":
                self._status = "cancelling"
                self._stage_message = "⏹️ Đang dừng an toàn (chờ tác vụ hiện tại kết thúc & lưu phần đã xong)..."
                self._live_logs.append(
                    {
                        "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                        "stage": "Control",
                        "agent": "HR_Pipeline_Manager",
                        "cv_id": "",
                        "message": "Người dùng xác nhận DỪNG — đang hủy tác vụ chưa chạy và lưu kết quả các ứng viên đã hoàn tất...",
                    }
                )

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id,
                "job_type": self.job_type,
                "title": self.title,
                "status": self._status,
                "progress": self._progress,
                "stage_message": self._stage_message,
                "elapsed_sec": round(time.perf_counter() - self.started_at, 1),
                "total_cvs": self._total_cvs,
                "scr_done": self._scr_done,
                "iv_done": self._iv_done,
                "iv_total": self._iv_total,
                "jd_analysis": self._jd_analysis,
                "pool_map": dict(self._pool_map),
                "screenings": dict(self._screenings),
                "interviews": dict(self._interviews),
                "live_logs": list(self._live_logs),
                "trace_steps": list(self._trace_steps),
                "final_result": self._final_result,
                "error": self._error,
            }
