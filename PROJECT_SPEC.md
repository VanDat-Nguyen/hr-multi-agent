# PROJECT SPECIFICATION: Hierarchical Multi-Agent HR Automation

## 1. Project Overview
An end-to-end automated recruitment pipeline for a Deep Learning & Applications project.
- **Goal:** Automate JD analysis, parallel CV screening, technical text interviewing, and candidate ranking to reduce HR screening time by 80%.
- **Core Stack:** CrewAI (Hierarchical Process), Qwen2.5-7B (via OpenAI-compatible API), Docling (CV PDF parsing), RAG (FAISS/ChromaDB on HR Policy), MongoDB (Shared State), Streamlit/FastAPI (Web Demo).

## 2. Hardware & Environment Constraints (CRITICAL)
- **Local Machine:** HP 15bs-0xx, Intel Core i5-8250U, Intel UHD Graphics 620 (No dedicated GPU).
- **Execution Rules:**
  - **NEVER** run Qwen2.5-7B locally on CPU. Always call via OpenAI-compatible API (`base_url` + `api_key` from `.env`, e.g., OpenRouter, Together, HF, or Colab/Kaggle tunnel).
  - **NEVER** run batch Docling PDF parsing on 500 CVs locally at runtime. Pre-parse CVs into a structured JSON file (`data/parsed_cvs.json`) offline/on cloud; only use Docling live for single-file demo uploads (with lightweight PDF fallback like `pymupdf` if memory exceeds limit).
  - **MongoDB:** Use MongoDB Atlas (Free Tier URI in `.env`), not a local MongoDB server.

## 3. System Architecture
- **Process:** CrewAI `Process.hierarchical` with a `Manager` agent coordinating execution.
- **Agents:**
  1. `JD_Analyzer`: Extracts required skills, experience, weighting criteria, and policy constraints from a JD.
  2. `CV_Screener` (x3 parallel workers): Screens batches of anonymized CVs concurrently against JD criteria + HR Policy RAG.
  3. `Interviewer`: Generates structured, role-specific technical interview questions and evaluates text responses.
  4. `Ranker`: Aggregates screening scores, interview results, and policy compliance to produce a final ranked shortlist and report.
- **Shared State:** Persist job runs, parsed CVs, intermediate agent outputs, and final rankings in MongoDB (`runs`, `candidates`, `evaluations` collections).

## 4. Data & Strict Output Schemas
- **Dataset:** 500 public technical CVs (Kaggle), 50 real software JDs, plus synthetic candidates for testing.
- **Structured Outputs (MANDATORY):** Use `output_pydantic` in CrewAI tasks. Do NOT rely on free-text parsing for scores.
  - Screening rubric breakdown: Hard Skills (0–40), Experience (0–30), Projects (0–20), Policy/Culture Fit (0–10).
- **Blind Screening:** Strip PII (name, gender, age, photo) via a deterministic Python preprocessor before passing CVs to `CV_Screener`. Keep original metadata in MongoDB only for the Bias Audit module.

## 5. Evaluation Metrics & Targets
- **CV Screening Precision:** >= 0.88 (against human HR ground truth).
- **Interview Question Quality:** >= 4.0 / 5.0 (LLM-as-a-Judge / expert rubric).
- **Ranking Correlation:** Spearman rho >= 0.75 (vs. human ranking).
- **Bias Audit:** Paired testing (identical CVs with swapped gender/age attributes) measuring score variance and pass-rate disparity.

## 6. Target Directory Structure
```text
project_root/
├── PROJECT_SPEC.md
├── HANDOFF.md
├── .env                  # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, MONGO_URI
├── data/
│   ├── hr_policy/        # Company policy docs for RAG
│   ├── parsed_cvs.json   # Pre-parsed CV dataset
│   └── jds/              # Job descriptions
├── src/
│   ├── config.py         # Env loading & LLM client factory
│   ├── db.py             # MongoDB Atlas state manager
│   ├── rag.py            # HR Policy vector store & retriever
│   ├── anonymizer.py     # PII stripping for blind screening
│   ├── schemas.py        # Pydantic models for CrewAI outputs
│   ├── agents.py         # CrewAI agent definitions
│   ├── tasks.py          # CrewAI task definitions
│   └── crew.py           # Hierarchical crew & parallel execution runner
├── eval/
│   ├── eval_screening.py # Precision / Recall
│   ├── eval_ranking.py   # Spearman correlation
│   ├── eval_interview.py # Question quality judge
│   └── bias_audit.py     # Gender/Age fairness test
└── app.py                # Web Demo (Streamlit / FastAPI)
