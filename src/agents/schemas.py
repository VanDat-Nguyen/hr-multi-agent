"""
Strict Pydantic v2 Structured Output Schemas for the Hierarchical Multi-Agent HR Pipeline.
Enforces deterministic, schema-validated JSON responses from Qwen2.5-7B across all agents:
1. JD_Analyzer_Agent      -> JDAnalysisLLMOutput
2. CV_Screener_Agent (x3) -> CVScreeningLLMOutput (Rubric 40/30/20/10)
3. Interviewer_Agent      -> InterviewQuestionsLLMOutput & AnswerEvaluationLLMOutput
4. Quality_Judge_Agent    -> InterviewQualityJudgeLLMOutput
5. Ranker_Agent           -> RankingSynthesisLLMOutput
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class JDAnalysisLLMOutput(BaseModel):
    title: str = Field(default="Software Engineer", description="Normalized job title")
    level: str = Field(default="Mid-Level", description="Junior / Mid-Level / Senior / Lead")
    min_experience_years: int = Field(default=2, ge=0, le=20)
    must_have_skills: List[str] = Field(default_factory=list, description="Core mandatory technical skills")
    nice_to_have_skills: List[str] = Field(default_factory=list, description="Preferred bonus technical skills")
    interview_focus_topics: List[str] = Field(
        default_factory=list,
        description="3 key technical interview focus themes",
    )
    analysis_summary_vi: str = Field(
        default="",
        description="Concise Vietnamese summary of JD requirements aligned with HR Policy RAG",
    )


class ScreeningRubricBreakdown(BaseModel):
    hard_skills_40: float = Field(ge=0.0, le=40.0, description="Hard technical skills match (0-40)")
    experience_30: float = Field(ge=0.0, le=30.0, description="Relevant experience depth (0-30)")
    projects_20: float = Field(ge=0.0, le=20.0, description="Project scale & measurable impact (0-20)")
    policy_culture_fit_10: float = Field(ge=0.0, le=10.0, description="Engineering rigor & HR Policy fit (0-10)")

    @property
    def total_score_100(self) -> float:
        return round(
            min(
                100.0,
                max(
                    0.0,
                    self.hard_skills_40
                    + self.experience_30
                    + self.projects_20
                    + self.policy_culture_fit_10,
                ),
            ),
            2,
        )


class CVScreeningLLMOutput(BaseModel):
    rubric: ScreeningRubricBreakdown
    llm_score_100: float = Field(ge=0.0, le=100.0, description="Total LLM score 0-100 matching rubric sum")
    matched_must_have: List[str] = Field(default_factory=list)
    missing_must_have: List[str] = Field(default_factory=list)
    matched_nice_to_have: List[str] = Field(default_factory=list)
    passed_screening: bool = Field(default=False)
    is_domain_mismatch: bool = Field(
        default=False,
        description="True if candidate background is fundamentally outside the JD domain",
    )
    strengths_vi: List[str] = Field(default_factory=list)
    risks_or_gaps_vi: List[str] = Field(default_factory=list)
    rationale_vi: str = Field(
        default="",
        description="Explainable Vietnamese technical screening rationale strictly without PII bias",
    )

    @field_validator("llm_score_100", mode="before")
    @classmethod
    def clamp_score(cls, v):
        try:
            return round(min(100.0, max(0.0, float(v))), 2)
        except Exception:
            return 50.0


class GeneratedInterviewQuestion(BaseModel):
    q_id: str = Field(default="Q1")
    category: str = Field(default="Core Skill Verification")
    target_competency: str = Field(default="Core Technical Skill")
    question: str = Field(..., min_length=10)
    expected_good_signals: str = Field(
        default="",
        description="Key technical signals a strong candidate should mention",
    )


class InterviewQuestionsLLMOutput(BaseModel):
    questions: List[GeneratedInterviewQuestion] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Between 1 and 10 tailored technical interview questions",
    )


class AnswerEvaluationLLMOutput(BaseModel):
    score_0_100: float = Field(ge=0.0, le=100.0)
    technical_accuracy_40: float = Field(default=25.0, ge=0.0, le=40.0)
    depth_and_metrics_30: float = Field(default=18.0, ge=0.0, le=30.0)
    architecture_clarity_30: float = Field(default=18.0, ge=0.0, le=30.0)
    strengths_vi: str = Field(default="")
    improvements_vi: str = Field(default="")
    feedback_vi: str = Field(default="")


class UnifiedAutoQAItem(BaseModel):
    q_id: str = Field(default="Q1")
    category: str = Field(default="Core Skill Verification")
    target_competency: str = Field(default="Core Technical Skill")
    question: str = Field(..., min_length=8)
    expected_good_signals: str = Field(default="")
    candidate_answer: str = Field(..., min_length=5)
    technical_accuracy_40: float = Field(default=22.0, ge=0.0, le=40.0)
    depth_and_metrics_30: float = Field(default=16.0, ge=0.0, le=30.0)
    architecture_clarity_30: float = Field(default=16.0, ge=0.0, le=30.0)
    strengths_vi: str = Field(default="")
    improvements_vi: str = Field(default="")
    feedback_vi: str = Field(default="")


class UnifiedAutoInterviewLLMOutput(BaseModel):
    """Single-shot schema generating tailored questions + CV-faithful simulated answers + rubric grades in 1 call."""
    qa_items: List[UnifiedAutoQAItem] = Field(..., min_length=1, max_length=10)


class BatchAutoAnswerItem(BaseModel):
    q_id: str = Field(default="Q1")
    candidate_answer: str = Field(..., min_length=5)
    technical_accuracy_40: float = Field(default=22.0, ge=0.0, le=40.0)
    depth_and_metrics_30: float = Field(default=16.0, ge=0.0, le=30.0)
    architecture_clarity_30: float = Field(default=16.0, ge=0.0, le=30.0)
    strengths_vi: str = Field(default="")
    improvements_vi: str = Field(default="")
    feedback_vi: str = Field(default="")


class BatchAutoAnswerLLMOutput(BaseModel):
    """Single-shot batch schema simulating candidate answers & grading all existing questions in 1 call."""
    answers: List[BatchAutoAnswerItem] = Field(..., min_length=1, max_length=10)


class InterviewQualityJudgeLLMOutput(BaseModel):
    jd_relevance: float = Field(ge=1.0, le=5.0)
    skill_gap_personalization: float = Field(ge=1.0, le=5.0)
    technical_depth: float = Field(ge=1.0, le=5.0)
    bias_free_fairness: float = Field(ge=1.0, le=5.0)
    overall_score_5: float = Field(ge=1.0, le=5.0)
    judge_comment_vi: str = Field(default="")


class CandidateRecommendationItem(BaseModel):
    cv_id: str
    recommendation_tier: str = Field(
        default="Hold",
        description="Strong Hire / Interview Next / Hold / Reject",
    )
    justification_vi: str = Field(default="")


class RankingSynthesisLLMOutput(BaseModel):
    executive_summary_vi: str = Field(default="")
    hiring_decision_notes_vi: str = Field(default="")
    candidate_recommendations: List[CandidateRecommendationItem] = Field(default_factory=list)
    fairness_note_vi: str = Field(default="")
