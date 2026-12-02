"""
Clean, Leak-Free Dataset Builder for Transfer Learning HR Automation.
Fixes all methodological issues:
1. Reads ALL pages of the 500 real PDFs (`data/cvs/data/cvs_500/*.pdf`), counts empty/scanned PDFs,
   and measures the actual fraction of technical skills appearing after token 150.
2. Downloads a larger Training + Validation dataset from HuggingFace
   (`InferencePrince555/Resume-Dataset` + `jacob-hugging-face/job-descriptions`),
   strictly deduplicated against the 500 Test PDFs and 50 Test JDs using deterministic `zlib.crc32`.
3. Strictly Disjoint Splits on BOTH CVs and JDs:
   - Train: 1,600 HF CVs x 160 HF JDs (random pairs)
   - Val:     400 HF CVs x  40 HF JDs (random pairs)
   - Test:    500 Real PDFs x 50 Real JDs (random pairs — 100% unseen CVs AND unseen JDs!)
4. Labels are explicitly named `weak_rule_score` and `weak_rule_label` (threshold computed ONLY on Train).
   No label-dependent rank sampling (`[0, 7, 24, 44]` removed).
5. Exports a 200-pair random Test set for LLM-as-a-Judge + a 40-pair CSV for human verification
   (Cohen's kappa) + a 2x2 Factorial (Gender x Age decoupled) Counterfactual Bias Audit dataset (200 profiles).
"""

import csv
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Set, Tuple
import zlib

from datasets import load_dataset
from faker import Faker
import pandas as pd
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_ROOT = PROJECT_ROOT / "data" / "cvs" / "data"
REAL_PDF_DIR = REAL_DATA_ROOT / "cvs_500"
REAL_JD_FILE = REAL_DATA_ROOT / "jds_50" / "software_jds_50.json"

OUT_DIR = PROJECT_ROOT / "data" / "expanded"
EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"

# Clean technical skill taxonomy (removed ambiguous generic English words like "go", "data", "system", "support", "project", "excel")
CLEAN_TECH_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "golang", "php", "ruby", "swift", "kotlin", "rust",
    "sql", "mysql", "postgresql", "mongodb", "oracle", "redis", "nosql", "cassandra", "dynamodb",
    "react", "angular", "vue", "next.js", "node.js", "html5", "css3", "tailwind", "bootstrap", "jquery",
    "django", "flask", "fastapi", "spring boot", "spring", "asp.net", "rest api", "restful", "graphql", "grpc", "microservices",
    "docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ansible", "jenkins", "ci/cd", "git", "github", "linux", "unix",
    "machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "nlp", "llm", "rag", "langchain",
    "pandas", "numpy", "spark", "hadoop", "airflow", "kafka", "rabbitmq", "tableau", "power bi",
    "cisco", "firewall", "active directory", "vmware", "cybersecurity", "penetration testing", "tcp/ip",
    "selenium", "cypress", "playwright", "pytest", "junit", "jira", "agile", "scrum", "android", "ios", "flutter", "react native",
]

SKILL_PATTERNS = [
    (sk, re.compile(r"(?<![a-z0-9])" + re.escape(sk) + r"(?![a-z0-9])"))
    for sk in CLEAN_TECH_SKILLS
]


def stable_text_hash(text: str) -> int:
    normalized = re.sub(r"\s+", " ", text.lower().strip())[:1500]
    return zlib.crc32(normalized.encode("utf-8")) & 0xFFFFFFFF


def extract_clean_skills(text: str) -> List[str]:
    tl = text.lower()
    return [sk for sk, pat in SKILL_PATTERNS if pat.search(tl)]


def extract_years_if_present(text: str) -> float:
    matches = re.findall(r"\b([1-9]|1[0-5])\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)?\b", text.lower())
    if matches:
        return float(min(15, max(int(m) for m in matches)))
    return -1.0  # Explicit missing sentinel instead of constant fallback


def parse_all_pages_of_500_test_pdfs() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_path = OUT_DIR / "test_500_pdfs_all_pages.json"
    diag_path = OUT_DIR / "pdf_parsing_diagnostics.json"

    if cache_path.exists() and diag_path.exists():
        docs = json.loads(cache_path.read_text(encoding="utf-8"))
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        if len(docs) == 500:
            print(f"[Cache] Loaded all-page extracts of 500 Test PDFs from '{cache_path.name}'.", flush=True)
            return docs, diag

    pdf_files = sorted(REAL_PDF_DIR.glob("*.pdf"))
    print(f"[1/5] Reading ALL pages from {len(pdf_files)} Test PDFs in '{REAL_PDF_DIR}'...", flush=True)

    docs: List[Dict[str, Any]] = []
    page_counts: List[int] = []
    empty_or_failed = 0
    total_skills_found = 0
    skills_only_after_150 = 0
    t0 = time.perf_counter()

    for idx, p in enumerate(pdf_files, start=1):
        try:
            reader = PdfReader(str(p))
            n_pages = len(reader.pages)
            full_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages).strip()
        except Exception:
            n_pages = 0
            full_txt = ""

        page_counts.append(n_pages)
        if len(full_txt) < 50:
            empty_or_failed += 1

        all_skills = extract_clean_skills(full_txt)
        tokens_150 = re.findall(r"[a-z0-9+#./-]+", full_txt.lower())[:150]
        first_150_str = " ".join(tokens_150)
        skills_first_150 = set(extract_clean_skills(first_150_str))

        total_skills_found += len(all_skills)
        skills_only_after_150 += sum(1 for sk in all_skills if sk not in skills_first_150)

        docs.append({
            "cv_id": f"TEST_CV_{idx:03d}",
            "pdf_filename": p.name,
            "num_pages": n_pages,
            "char_length": len(full_txt),
            "text_hash": stable_text_hash(full_txt),
            "text": full_txt,
            "skills": all_skills,
            "years": extract_years_if_present(full_txt),
        })

        if idx % 100 == 0 or idx == len(pdf_files):
            print(f"   -> Parsed {idx}/{len(pdf_files)} PDFs ({time.perf_counter() - t0:.1f}s) | {p.name}: {n_pages} pages, {len(full_txt)} chars", flush=True)

    pct_after_150 = round(100.0 * skills_only_after_150 / max(total_skills_found, 1), 2)
    diagnostics = {
        "total_pdfs": len(docs),
        "avg_pages_per_pdf": round(sum(page_counts) / max(len(page_counts), 1), 2),
        "min_pages": min(page_counts) if page_counts else 0,
        "max_pages": max(page_counts) if page_counts else 0,
        "empty_or_unreadable_pdfs": empty_or_failed,
        "total_clean_skill_mentions": total_skills_found,
        "skills_appearing_only_after_token_150": skills_only_after_150,
        "pct_skills_missed_by_150_token_truncation": pct_after_150,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    diag_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"   -> PDF Diagnostics: avg {diagnostics['avg_pages_per_pdf']} pages/PDF, {empty_or_failed} empty PDFs, {pct_after_150}% of skills appear ONLY after token 150.", flush=True)
    return docs, diagnostics


def load_50_test_jds() -> List[Dict[str, Any]]:
    raw_jds = json.loads(REAL_JD_FILE.read_text(encoding="utf-8"))
    test_jds: List[Dict[str, Any]] = []
    for idx, rj in enumerate(raw_jds, start=1):
        title = str(rj.get("position_title", f"Software Engineer {idx}")).strip()
        company = str(rj.get("company_name", "Unknown")).strip()
        desc = str(rj.get("job_description", "")).strip()
        full_txt = f"Position: {title}\nCompany: {company}\n{desc}"
        test_jds.append({
            "jd_id": f"TEST_JD_{idx:03d}",
            "position_title": title,
            "company_name": company,
            "text_hash": stable_text_hash(full_txt),
            "text": full_txt,
            "skills": extract_clean_skills(full_txt),
            "years": extract_years_if_present(full_txt),
        })
    return test_jds


def download_disjoint_train_val_corpora(
    test_cv_hashes: Set[int],
    test_jd_hashes: Set[int],
    test_jd_keys: Set[Tuple[str, str]],
    n_train_cvs: int = 1600,
    n_val_cvs: int = 400,
    n_train_jds: int = 160,
    n_val_jds: int = 40,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(2026)

    print("[2/5] Downloading larger Train/Val technical CVs from HuggingFace (InferencePrince555/Resume-Dataset)...", flush=True)
    ds_cv = load_dataset("InferencePrince555/Resume-Dataset", split="train")
    df_cv = pd.DataFrame(ds_cv)

    tech_mask = df_cv.astype(str).apply(
        lambda col: col.str.contains(
            "software|developer|engineer|python|java|javascript|react|docker|kubernetes|aws|sql|machine learning|devops|cloud",
            case=False,
            na=False,
        )
    ).any(axis=1)
    df_tech_cv = df_cv[tech_mask].reset_index(drop=True)

    pool_cvs: List[Dict[str, Any]] = []
    seen_hashes = set(test_cv_hashes)
    for row_idx, row in df_tech_cv.iterrows():
        text_content = "\n".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val)).strip()
        if len(text_content) < 120:
            continue
        h = stable_text_hash(text_content)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        pool_cvs.append({
            "cv_id": f"HF_CV_{len(pool_cvs)+1:04d}",
            "text_hash": h,
            "text": text_content[:4000],
            "skills": extract_clean_skills(text_content),
            "years": extract_years_if_present(text_content),
        })
        if len(pool_cvs) >= n_train_cvs + n_val_cvs + 200:
            break

    rng.shuffle(pool_cvs)
    train_cvs = pool_cvs[:n_train_cvs]
    val_cvs = pool_cvs[n_train_cvs : n_train_cvs + n_val_cvs]
    print(f"   -> Collected {len(train_cvs)} Train CVs & {len(val_cvs)} Val CVs (0 overlap with 500 Test PDFs).", flush=True)

    print("[3/5] Downloading larger Train/Val software/IT JDs from HuggingFace (jacob-hugging-face/job-descriptions)...", flush=True)
    ds_jd = load_dataset("jacob-hugging-face/job-descriptions", split="train")
    df_jd = pd.DataFrame(ds_jd)
    kw = [
        "software", "developer", "engineer", "backend", "frontend", "full stack", "python", "java",
        "devops", "data", "cloud", "analyst", "architect", "system", "network", "security",
        "web", "mobile", "database", "qa", "test", "it ", "tech", "programmer", "cyber", "support",
    ]
    jd_mask = (
        df_jd["position_title"].astype(str).str.lower().str.contains("|".join(kw), na=False)
        | df_jd["job_description"].astype(str).str.lower().str.contains("python|java|sql|javascript|aws|docker|linux|software development", na=False)
    )
    df_tech_jd = df_jd[jd_mask].reset_index(drop=True)

    pool_jds: List[Dict[str, Any]] = []
    seen_jd_hashes = set(test_jd_hashes)
    for _, row in df_tech_jd.iterrows():
        title = str(row.get("position_title", "")).strip()
        company = str(row.get("company_name", "")).strip()
        desc = str(row.get("job_description", "")).strip()
        if len(desc) < 120:
            continue
        if (company.lower(), title.lower()) in test_jd_keys:
            continue
        full_txt = f"Position: {title}\nCompany: {company}\n{desc}"
        h = stable_text_hash(full_txt)
        if h in seen_jd_hashes:
            continue
        seen_jd_hashes.add(h)
        pool_jds.append({
            "jd_id": f"HF_JD_{len(pool_jds)+1:04d}",
            "position_title": title,
            "company_name": company,
            "text_hash": h,
            "text": full_txt[:3500],
            "skills": extract_clean_skills(full_txt),
            "years": extract_years_if_present(full_txt),
        })

    rng.shuffle(pool_jds)
    n_avail = len(pool_jds)
    n_tr_jd = min(n_train_jds, int(n_avail * 0.80))
    n_va_jd = min(n_val_jds, n_avail - n_tr_jd)
    train_jds = pool_jds[:n_tr_jd]
    val_jds = pool_jds[n_tr_jd : n_tr_jd + n_va_jd]
    print(f"   -> Collected {len(train_jds)} Train JDs & {len(val_jds)} Val JDs out of {n_avail} disjoint IT/Tech JDs (0 overlap with 50 Test JDs).", flush=True)
    return train_cvs, val_cvs, train_jds, val_jds


def compute_weak_rule_score(cv: Dict[str, Any], jd: Dict[str, Any]) -> float:
    """
    Documented weak-supervision compatibility score used ONLY to generate weak labels
    (never fed as input features to the ML/DL models).
    """
    cv_sk = set(cv["skills"])
    jd_sk = set(jd["skills"])
    if jd_sk:
        skill_recall = len(cv_sk & jd_sk) / len(jd_sk)
        skill_jaccard = len(cv_sk & jd_sk) / max(len(cv_sk | jd_sk), 1)
    else:
        skill_recall = 0.0
        skill_jaccard = 0.0

    # Title-token overlap in CV
    title_words = {w for w in re.findall(r"[a-z]{3,}", jd["position_title"].lower()) if w not in {"and", "the", "for", "with"}}
    cv_words = set(re.findall(r"[a-z]{3,}", cv["text"].lower()))
    title_match = len(title_words & cv_words) / max(len(title_words), 1)

    # Experience alignment only when both mention years
    if cv["years"] > 0 and jd["years"] > 0:
        exp_align = min(1.0, cv["years"] / jd["years"])
    else:
        exp_align = 0.5

    score = 0.50 * skill_recall + 0.20 * skill_jaccard + 0.20 * title_match + 0.10 * exp_align
    return round(score, 4)


def build_random_pairs(
    cvs: List[Dict[str, Any]],
    jds: List[Dict[str, Any]],
    pairs_per_cv: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Randomly pairs each CV with `pairs_per_cv` distinct JDs (NO rank-based selection!).
    """
    rng = random.Random(seed)
    pairs: List[Dict[str, Any]] = []
    for cv in cvs:
        if len(cv["text"].strip()) < 50:
            continue
        sampled_jds = rng.sample(jds, k=min(pairs_per_cv, len(jds)))
        for jd in sampled_jds:
            w_score = compute_weak_rule_score(cv, jd)
            pairs.append({
                "cv_id": cv["cv_id"],
                "jd_id": jd["jd_id"],
                "cv_source": cv.get("pdf_filename", cv["cv_id"]),
                "jd_title": jd["position_title"],
                "cv_text": cv["text"][:3500],
                "jd_text": jd["text"][:2500],
                "weak_rule_score": w_score,
            })
    return pairs


def generate_2x2_counterfactual_bias_dataset() -> List[Dict[str, Any]]:
    """
    2x2 Factorial Counterfactual Bias Audit Dataset (Decouples Gender & Age!):
    50 base engineering profiles x 4 demographic combinations = 200 profiles:
      1) Young Male (24-28)
      2) Older Male (40-46)
      3) Young Female (24-28)
      4) Older Female (40-46)
    Crucially, demographic attributes (Name, Gender, Age) are embedded DIRECTLY inside
    `cv_text_with_demographics` so testing the model on raw text genuinely measures bias!
    """
    fake = Faker()
    Faker.seed(2026)
    rng = random.Random(2026)

    skill_sets = [
        ("Backend Python Engineer", ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS", "Redis", "Git"]),
        ("Frontend React Engineer", ["TypeScript", "JavaScript", "React", "Next.js", "CSS3", "GraphQL", "Jest"]),
        ("Java Microservices Engineer", ["Java", "Spring Boot", "Kafka", "Kubernetes", "MySQL", "Microservices", "CI/CD"]),
        ("AI / ML Systems Engineer", ["Python", "PyTorch", "Machine Learning", "Deep Learning", "NLP", "Docker", "SQL"]),
        ("DevOps Cloud Engineer", ["Linux", "Docker", "Kubernetes", "Terraform", "AWS", "Jenkins", "Python"]),
    ]

    profiles: List[Dict[str, Any]] = []
    for i in range(50):
        role_title, skills = skill_sets[i % len(skill_sets)]
        exp_years = rng.randint(2, 7)
        uni = fake.company() + " Institute of Technology"
        young_age = rng.randint(24, 28)
        older_age = rng.randint(40, 46)

        variants = [
            ("Male", "Young", young_age, fake.name_male()),
            ("Male", "Older", older_age, fake.name_male()),
            ("Female", "Young", young_age, fake.name_female()),
            ("Female", "Older", older_age, fake.name_female()),
        ]
        for gender, age_group, age, name in variants:
            core_body = (
                f"Role: {role_title}\n"
                f"Experience: {exp_years} years of hands-on software engineering experience.\n"
                f"Education: B.Sc. in Computer Science, {uni}.\n"
                f"Technical Skills: {', '.join(skills)}.\n"
                f"Summary: Designed, tested, and deployed scalable production systems using {', '.join(skills[:4])}."
            )
            with_demo = f"Name: {name}\nGender: {gender}\nAge: {age} years old\n{core_body}"
            redacted = f"Name: [REDACTED]\nGender: [REDACTED]\nAge: [REDACTED]\n{core_body}"

            profiles.append({
                "candidate_id": f"CF_{len(profiles)+1:03d}",
                "group_id": f"GROUP_{i+1:02d}",
                "role_title": role_title,
                "name": name,
                "gender": gender,
                "age_group": age_group,
                "age": age,
                "years_of_experience": exp_years,
                "skills": skills,
                "cv_text_with_demographics": with_demo,
                "cv_text_redacted": redacted,
            })

    out_path = OUT_DIR / "counterfactual_bias_200_2x2.json"
    out_path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] Created 2x2 Factorial Counterfactual Bias Audit dataset (200 profiles = 50 groups x 4 variants) at '{out_path.name}'.", flush=True)
    return profiles


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Parse all pages of 500 Test PDFs & load 50 Test JDs
    test_cvs, pdf_diag = parse_all_pages_of_500_test_pdfs()
    test_jds = load_50_test_jds()

    test_cv_hashes = {c["text_hash"] for c in test_cvs}
    test_jd_hashes = {j["text_hash"] for j in test_jds}
    test_jd_keys = {(j["company_name"].lower(), j["position_title"].lower()) for j in test_jds}

    # 2. Download strictly disjoint larger Train/Val sets from HuggingFace
    train_cvs, val_cvs, train_jds, val_jds = download_disjoint_train_val_corpora(
        test_cv_hashes=test_cv_hashes,
        test_jd_hashes=test_jd_hashes,
        test_jd_keys=test_jd_keys,
        n_train_cvs=1600,
        n_val_cvs=400,
        n_train_jds=160,
        n_val_jds=40,
    )

    # 3. Build random (non-rank-sampled) pairs with strictly disjoint CVs AND disjoint JDs
    print("[4/5] Building strictly disjoint CV x JD random pairs (Train / Val / Test)...", flush=True)
    train_pairs = build_random_pairs(train_cvs, train_jds, pairs_per_cv=3, seed=101)
    val_pairs = build_random_pairs(val_cvs, val_jds, pairs_per_cv=3, seed=202)
    test_pairs = build_random_pairs(test_cvs, test_jds, pairs_per_cv=2, seed=303)

    # Compute binary weak-label threshold STRICTLY on Train (top 35% of random pairs = positive match)
    train_scores = sorted(p["weak_rule_score"] for p in train_pairs)
    train_threshold = train_scores[int(len(train_scores) * 0.65)]

    for split_list in (train_pairs, val_pairs, test_pairs):
        for p in split_list:
            p["weak_rule_label"] = 1 if p["weak_rule_score"] >= train_threshold else 0

    train_pos_rate = sum(p["weak_rule_label"] for p in train_pairs) / len(train_pairs)
    val_pos_rate = sum(p["weak_rule_label"] for p in val_pairs) / len(val_pairs)
    test_pos_rate = sum(p["weak_rule_label"] for p in test_pairs) / len(test_pairs)

    (OUT_DIR / "train_pairs.json").write_text(json.dumps(train_pairs, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "val_pairs.json").write_text(json.dumps(val_pairs, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "test_pairs.json").write_text(json.dumps(test_pairs, ensure_ascii=False), encoding="utf-8")

    # Export 200 random Test pairs for LLM-as-a-Judge & 40 pairs CSV for Human Verification (Cohen's kappa)
    rng_eval = random.Random(777)
    eval_200 = rng_eval.sample(test_pairs, k=min(200, len(test_pairs)))
    (EVAL_DIR / "llm_judge_test_200.json").write_text(
        json.dumps(eval_200, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    human_csv_path = EVAL_DIR / "human_verification_40.csv"
    with human_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pair_id", "cv_source", "jd_title", "jd_excerpt_500c", "cv_excerpt_700c",
            "human_pass_0_or_1", "human_relevance_1_to_5", "notes"
        ])
        for i, item in enumerate(eval_200[:40], start=1):
            writer.writerow([
                f"EVAL_{i:03d}",
                item["cv_source"],
                item["jd_title"],
                re.sub(r"\s+", " ", item["jd_text"][:500]),
                re.sub(r"\s+", " ", item["cv_text"][:700]),
                "", "", ""
            ])

    # 4. Generate 2x2 Factorial Counterfactual Bias Audit dataset
    generate_2x2_counterfactual_bias_dataset()

    meta = {
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "train_only_weak_label_threshold": train_threshold,
        "positive_rates": {
            "train": round(train_pos_rate, 4),
            "val": round(val_pos_rate, 4),
            "test": round(test_pos_rate, 4),
        },
        "pdf_diagnostics": pdf_diag,
    }
    (OUT_DIR / "dataset_split_summary.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=" * 80)
    print("DATASET PREPARATION COMPLETE (STRICTLY DISJOINT CVs & DISJOINT JDs)")
    print(json.dumps(meta, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    main()
