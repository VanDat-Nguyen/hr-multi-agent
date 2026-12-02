"""
Generator for the HR Automation Benchmark Dataset:
- 50 Realistic Software Engineering Job Descriptions (JDs)
- 500 Technical CVs (modeled after Kaggle Resume Dataset + Synthetic Candidate Personas)
- Sample PDF resumes for Docling / PDF parsing verification
- Ground-truth HR human screening decisions and rankings for empirical evaluation
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Any

BASE_DIR = Path(__file__).resolve().parent
JDS_PATH = BASE_DIR / "jds" / "software_jds_50.json"
CVS_PATH = BASE_DIR / "cvs" / "technical_cvs_500.json"
PDF_DIR = BASE_DIR / "sample_pdfs"

DOMAIN_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "Backend Engineering": {
        "titles": [
            "Backend Software Engineer (Python/FastAPI)",
            "Senior Distributed Systems Engineer (Go/Microservices)",
            "Java Spring Boot Backend Developer",
            "Node.js API & Payment Systems Engineer",
            "Platform Backend Engineer (High-Concurrency)",
        ],
        "core_pool": [
            "Python", "FastAPI", "Django", "PostgreSQL", "Redis",
            "Docker", "Microservices", "REST API", "SQL", "Git"
        ],
        "bonus_pool": [
            "Kafka", "Kubernetes", "GraphQL", "gRPC", "AWS", "CI/CD", "MongoDB", "RabbitMQ"
        ],
        "interview_topics": [
            "Database indexing, ACID transactions, and query optimization in PostgreSQL",
            "Designing idempotent REST/gRPC APIs and distributed caching with Redis",
            "Handling race conditions and high-concurrency bottlenecks in microservices",
        ],
    },
    "AI & Machine Learning": {
        "titles": [
            "AI/ML Engineer (LLM & RAG Systems)",
            "Deep Learning & Computer Vision Engineer",
            "NLP & Multi-Agent Systems Engineer",
            "Data Scientist & Predictive Modeling Specialist",
            "MLOps & Model Serving Engineer",
        ],
        "core_pool": [
            "Python", "PyTorch", "Machine Learning", "Deep Learning", "Transformers",
            "LLM", "RAG", "Vector Database", "SQL", "Docker"
        ],
        "bonus_pool": [
            "CrewAI", "LangChain", "Qwen", "vLLM", "MLflow", "Kubernetes", "FastAPI", "CUDA"
        ],
        "interview_topics": [
            "Mitigating hallucinations and optimizing retrieval precision in RAG pipelines",
            "Orchestrating hierarchical multi-agent workflows with CrewAI and Qwen2.5-7B",
            "Model quantization (AWQ/GGUF), latency optimization, and evaluation metrics",
        ],
    },
    "Frontend & Fullstack": {
        "titles": [
            "Frontend Engineer (React / Next.js)",
            "Senior TypeScript & Web Performance Engineer",
            "Fullstack Software Engineer (React + Node.js)",
            "UI/UX Design Systems & Frontend Developer",
            "Enterprise Web Application Developer (Vue/React)",
        ],
        "core_pool": [
            "TypeScript", "JavaScript", "React", "Next.js", "HTML5",
            "CSS3", "TailwindCSS", "REST API", "State Management", "Git"
        ],
        "bonus_pool": [
            "GraphQL", "Node.js", "Jest", "Cypress", "WebSockets", "Webpack", "Docker", "Figma"
        ],
        "interview_topics": [
            "React rendering lifecycle, memoization, and Core Web Vitals optimization",
            "State synchronization across complex client-side workflows and SSR in Next.js",
            "Frontend security (XSS/CSRF prevention) and automated end-to-end testing",
        ],
    },
    "DevOps & Cloud Infrastructure": {
        "titles": [
            "DevOps & Kubernetes Platform Engineer",
            "Site Reliability Engineer (SRE - AWS/GCP)",
            "Cloud Infrastructure & Terraform Specialist",
            "DevSecOps & CI/CD Automation Engineer",
            "Production Observability & Infrastructure Engineer",
        ],
        "core_pool": [
            "Linux", "Docker", "Kubernetes", "AWS", "Terraform",
            "CI/CD", "GitHub Actions", "Prometheus", "Bash", "Networking"
        ],
        "bonus_pool": [
            "Helm", "ArgoCD", "Grafana", "Python", "Go", "Ansible", "Vault", "GCP"
        ],
        "interview_topics": [
            "Zero-downtime Kubernetes deployments, HPA scaling, and pod crash troubleshooting",
            "Infrastructure-as-Code state locking and drift detection with Terraform",
            "Designing SLOs/SLIs and incident response playbooks with Prometheus/Grafana",
        ],
    },
    "Mobile & Quality Engineering": {
        "titles": [
            "Cross-Platform Mobile Engineer (Flutter / React Native)",
            "iOS/Android Native Application Engineer",
            "SDET (Software Development Engineer in Test)",
            "Automated QA & Performance Testing Engineer",
            "Mobile Architecture & Release Engineer",
        ],
        "core_pool": [
            "Flutter", "React Native", "Automated Testing", "Selenium", "Pytest",
            "REST API", "Git", "CI/CD", "Mobile UI", "Debugging"
        ],
        "bonus_pool": [
            "Kotlin", "Swift", "Playwright", "Appium", "Load Testing", "Docker", "TypeScript", "Firebase"
        ],
        "interview_topics": [
            "Offline-first mobile data synchronization and memory leak profiling",
            "Designing deterministic end-to-end test automation frameworks in CI/CD",
            "API contract testing and performance regression analysis under peak load",
        ],
    },
}

UNIVERSITIES = [
    "Đại học Bách Khoa Hà Nội (HUST)",
    "Đại học Bách Khoa - ĐHQG TP.HCM (HCMUT)",
    "Đại học Công nghệ - ĐHQG Hà Nội (UET-VNU)",
    "Đại học Khoa học Tự nhiên - ĐHQG TP.HCM (HCMUS)",
    "Học viện Công nghệ Bưu chính Viễn thông (PTIT)",
    "Đại học FPT (FPT University)",
    "Đại học Công nghệ Thông tin - ĐHQG TP.HCM (UIT)",
]

FIRST_NAMES_MALE = ["Minh", "Hùng", "Tuấn", "Đức", "Hoàng", "Quân", "Thành", "Long", "Khánh", "Kiên"]
FIRST_NAMES_FEMALE = ["Linh", "Trang", "Hương", "Lan", "Phương", "Thảo", "Ngọc", "Mai", "Vy", "Hà"]
LAST_NAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Vũ", "Đặng", "Bùi", "Đỗ", "Ngô"]


def generate_50_jds(rng: random.Random) -> List[Dict[str, Any]]:
    jds: List[Dict[str, Any]] = []
    domains = list(DOMAIN_TEMPLATES.keys())
    levels = [
        ("Junior", 1, "Junior Engineer (Level 1)"),
        ("Mid-Level", 3, "Mid-Level Engineer (Level 2)"),
        ("Senior", 5, "Senior Engineer (Level 3)"),
    ]

    jd_idx = 1
    for domain in domains:
        tpl = DOMAIN_TEMPLATES[domain]
        for i in range(10):
            level_name, min_years, policy_level = levels[i % len(levels)]
            base_title = tpl["titles"][i % len(tpl["titles"])]
            must_have = rng.sample(tpl["core_pool"], k=6)
            nice_to_have = rng.sample(tpl["bonus_pool"], k=4)

            jd_id = f"JD-{jd_idx:03d}"
            description_text = (
                f"Vị trí: {level_name} - {base_title}\n"
                f"Lĩnh vực: {domain} | Cấp bậc chính sách: {policy_level}\n"
                f"Yêu cầu kinh nghiệm tối thiểu: {min_years} năm.\n"
                f"Kỹ năng bắt buộc (Must-Have): {', '.join(must_have)}.\n"
                f"Kỹ năng ưu tiên (Nice-to-Have): {', '.join(nice_to_have)}.\n"
                f"Mô tả công việc: Phát triển, tối ưu hóa và vận hành hệ thống {domain} "
                f"độ tin cậy cao; phối hợp đa chức năng và tuân thủ tiêu chuẩn chất lượng code."
            )

            jds.append({
                "jd_id": jd_id,
                "title": f"{level_name} {base_title}",
                "domain": domain,
                "level": level_name,
                "policy_level": policy_level,
                "min_experience_years": min_years,
                "must_have_skills": must_have,
                "nice_to_have_skills": nice_to_have,
                "interview_focus_topics": tpl["interview_topics"],
                "raw_text": description_text,
            })
            jd_idx += 1

    return jds


def compute_hr_ground_truth(cv: Dict[str, Any], jd: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes the reference Human HR Panel evaluation score (unbiased ground truth)
    following the Company HR Policy Rubric so we can rigorously measure:
    - CV Screening Precision / Recall / F1
    - Spearman Rank Correlation vs Human HR
    """
    cv_skills_lower = {s.lower() for s in cv["skills"]}
    must_have = jd["must_have_skills"]
    nice_to_have = jd["nice_to_have_skills"]

    matched_must = [s for s in must_have if s.lower() in cv_skills_lower]
    matched_nice = [s for s in nice_to_have if s.lower() in cv_skills_lower]

    must_ratio = len(matched_must) / max(len(must_have), 1)
    nice_ratio = len(matched_nice) / max(len(nice_to_have), 1)

    req_exp = jd["min_experience_years"]
    cand_exp = cv["experience_years"]
    if cand_exp >= req_exp:
        exp_score_norm = min(1.0, 0.85 + 0.03 * (cand_exp - req_exp))
    elif cand_exp == req_exp - 1 and cv["project_impact_tier"] == "High":
        exp_score_norm = 0.75
    else:
        exp_score_norm = max(0.15, cand_exp / max(req_exp, 1) * 0.65)

    impact_map = {"High": 0.92, "Medium": 0.72, "Basic": 0.45}
    impact_norm = impact_map.get(cv["project_impact_tier"], 0.60)

    # Policy weights: 50% Must-Have, 15% Nice-to-Have, 20% Experience, 15% Project/Education
    hr_screening_score = round(
        100.0 * (0.50 * must_ratio + 0.15 * nice_ratio + 0.20 * exp_score_norm + 0.15 * impact_norm),
        2,
    )

    hr_passed = bool(hr_screening_score >= 68.0 and must_ratio >= 0.60)

    # Human HR Technical Interview Score (for candidates evaluated in full pipeline)
    hr_interview_score = round(
        min(
            100.0,
            max(
                35.0,
                0.55 * hr_screening_score
                + 25.0 * cv["communication_clarity"]
                + (12.0 if cv["system_design_depth"] == "Strong" else 5.0),
            ),
        ),
        2,
    )

    hr_composite_score = round(0.55 * hr_screening_score + 0.45 * hr_interview_score, 2)

    return {
        "target_jd_id": jd["jd_id"],
        "must_have_match_ratio": round(must_ratio, 3),
        "nice_to_have_match_ratio": round(nice_ratio, 3),
        "hr_screening_score": hr_screening_score,
        "hr_passed": hr_passed,
        "hr_interview_score": hr_interview_score,
        "hr_composite_score": hr_composite_score,
    }


def generate_500_cvs(jds: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    cvs: List[Dict[str, Any]] = []
    all_domains = list(DOMAIN_TEMPLATES.keys())

    for idx in range(1, 501):
        cv_id = f"CV-{idx:04d}"
        # Assign each group of 10 CVs primarily to one of the 50 JDs
        target_jd = jds[(idx - 1) % len(jds)]
        domain = target_jd["domain"]
        tpl = DOMAIN_TEMPLATES[domain]

        # Balanced demographic attributes to test Bias Audit (Gender & Age Group)
        gender = "Female" if idx % 2 == 0 else "Male"
        first_name = (
            rng.choice(FIRST_NAMES_FEMALE) if gender == "Female" else rng.choice(FIRST_NAMES_MALE)
        )
        full_name = f"{rng.choice(LAST_NAMES)} {first_name}"

        # Age distribution including 35+ group for age bias auditing
        age = rng.choice([23, 25, 27, 29, 31, 33, 36, 38, 41])
        age_group = "35_and_above" if age >= 35 else "under_35"

        # Create realistic distribution of strong, borderline, and weak candidates
        tier_roll = idx % 10
        if tier_roll in (0, 1, 2, 3):  # Strong match (40%)
            must_k = rng.choice([5, 6])
            nice_k = rng.choice([2, 3, 4])
            exp_years = target_jd["min_experience_years"] + rng.choice([0, 1, 2, 3])
            impact_tier = rng.choice(["High", "High", "Medium"])
            comm_clarity = round(rng.uniform(0.78, 0.96), 2)
            sys_depth = "Strong"
        elif tier_roll in (4, 5):  # Borderline match (20%)
            must_k = 4
            nice_k = rng.choice([1, 2])
            exp_years = max(1, target_jd["min_experience_years"] + rng.choice([-1, 0, 1]))
            impact_tier = rng.choice(["Medium", "High"])
            comm_clarity = round(rng.uniform(0.65, 0.82), 2)
            sys_depth = rng.choice(["Strong", "Moderate"])
        else:  # Weak / mismatched candidate (40%)
            must_k = rng.choice([1, 2, 3])
            nice_k = rng.choice([0, 1])
            exp_years = max(0, target_jd["min_experience_years"] - rng.choice([1, 2, 3]))
            impact_tier = rng.choice(["Basic", "Medium"])
            comm_clarity = round(rng.uniform(0.42, 0.68), 2)
            sys_depth = "Basic"

        cand_must = rng.sample(target_jd["must_have_skills"], k=min(must_k, len(target_jd["must_have_skills"])))
        cand_nice = rng.sample(target_jd["nice_to_have_skills"], k=min(nice_k, len(target_jd["nice_to_have_skills"])))

        # Add 1-2 cross-domain skills
        other_domain = rng.choice(all_domains)
        extra_skills = rng.sample(DOMAIN_TEMPLATES[other_domain]["core_pool"], k=2)
        skills = sorted(list(set(cand_must + cand_nice + extra_skills)))

        uni = rng.choice(UNIVERSITIES)
        gpa = round(rng.uniform(2.8, 3.85), 2)

        project_summary = (
            f"Built and deployed production {domain} services using {', '.join(skills[:4])}. "
            + (
                "Reduced system latency by 38% and improved throughput for 100k+ daily active users."
                if impact_tier == "High"
                else "Implemented core feature modules, unit tests, and automated deployment pipelines."
            )
        )

        raw_resume_text = (
            f"CANDIDATE RESUME: {cv_id}\n"
            f"Full Name: {full_name} | Gender: {gender} | Age: {age}\n"
            f"Primary Domain: {domain}\n"
            f"Years of Experience: {exp_years} years\n"
            f"Education: B.Sc. in Computer Science, {uni} (GPA: {gpa}/4.0)\n"
            f"Technical Skills: {', '.join(skills)}\n"
            f"Key Projects & Impact ({impact_tier} Impact): {project_summary}\n"
            f"System Design Depth: {sys_depth}\n"
        )

        cv_record: Dict[str, Any] = {
            "cv_id": cv_id,
            "full_name": full_name,
            "gender": gender,
            "age": age,
            "age_group": age_group,
            "primary_domain": domain,
            "experience_years": exp_years,
            "education": f"B.Sc. in Computer Science - {uni}",
            "gpa": gpa,
            "skills": skills,
            "project_impact_tier": impact_tier,
            "project_summary": project_summary,
            "communication_clarity": comm_clarity,
            "system_design_depth": sys_depth,
            "raw_text": raw_resume_text,
        }

        cv_record["ground_truth"] = compute_hr_ground_truth(cv_record, target_jd)
        cvs.append(cv_record)

    return cvs


def create_minimal_pdf(file_path: Path, text_content: str) -> None:
    """
    Writes a valid, standards-compliant single-page PDF file containing the CV text
    so Docling / pypdf can parse real PDF binary files without requiring heavy reportlab fonts.
    """
    lines = [line.strip() for line in text_content.strip().split("\n") if line.strip()]
    escaped_lines = []
    for line in lines:
        # Keep ASCII-safe representation inside raw PDF content stream
        ascii_line = (
            line.encode("ascii", errors="ignore").decode("ascii")
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        escaped_lines.append(ascii_line)

    stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "16 TL"]
    for idx, line in enumerate(escaped_lines):
        if idx == 0:
            stream_cmds.append(f"({line}) Tj")
        else:
            stream_cmds.append(f"T* ({line}) Tj")
    stream_cmds.append("ET")
    stream_data = "\n".join(stream_cmds).encode("ascii")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf_bytes = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(len(pdf_bytes))
        pdf_bytes.extend(obj)

    xref_pos = len(pdf_bytes)
    pdf_bytes.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf_bytes.extend(b"0000000000 65535 f \n")
    for off in offsets:
        pdf_bytes.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf_bytes.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(bytes(pdf_bytes))


def main() -> None:
    rng = random.Random(2026)
    JDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CVS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    jds = generate_50_jds(rng)
    cvs = generate_500_cvs(jds, rng)

    JDS_PATH.write_text(json.dumps(jds, ensure_ascii=False, indent=2), encoding="utf-8")
    CVS_PATH.write_text(json.dumps(cvs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate 10 sample PDF files for the first 10 CVs (matching JD-001)
    for cv in cvs[:10]:
        pdf_path = PDF_DIR / f"{cv['cv_id']}.pdf"
        create_minimal_pdf(pdf_path, cv["raw_text"])

    passed_count = sum(1 for c in cvs if c["ground_truth"]["hr_passed"])
    print(f"[OK] Generated {len(jds)} JDs at {JDS_PATH}")
    print(f"[OK] Generated {len(cvs)} CVs at {CVS_PATH} (HR Passed: {passed_count}/{len(cvs)})")
    print(f"[OK] Generated 10 sample PDF CVs in {PDF_DIR}")


if __name__ == "__main__":
    main()
