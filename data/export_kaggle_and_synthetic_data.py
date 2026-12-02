"""
Upgraded Dataset Generator & Exporter for Deep Learning HR Automation:
1. 500 Public Technical CVs modeled on the Kaggle Resume Dataset (exported to both CSV for Excel and JSON, with English + Vietnamese bilingual fields)
2. 50 Realistic Software Engineering JDs (exported to both CSV and JSON)
3. 500 Synthetic Candidate Personas with Multi-turn Technical Interview Q&A responses (exported to CSV and JSON)
4. 10 Real PDF Resumes in `data/sample_pdfs/`
"""

import csv
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import (
    CVS_PATH,
    DOMAIN_TEMPLATES,
    JDS_PATH,
    PDF_DIR,
    create_minimal_pdf,
    generate_50_jds,
    generate_500_cvs,
)


def export_all_datasets() -> None:
    rng = random.Random(2026)
    JDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CVS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    jds = generate_50_jds(rng)
    cvs = generate_500_cvs(jds, rng)

    jd_lookup = {j["jd_id"]: j for j in jds}

    # Enrich CVs with Kaggle-standard fields (Category, Resume_str_EN, Resume_str_VI) and Synthetic Candidate Persona fields
    synthetic_candidates: List[Dict[str, Any]] = []

    for cv in cvs:
        t_jd = jd_lookup[cv["ground_truth"]["target_jd_id"]]
        cv["kaggle_category"] = cv["primary_domain"]
        cv["resume_str_en"] = (
            f"[{cv['cv_id']}] {cv['primary_domain']} Specialist with {cv['experience_years']} years of experience. "
            f"Education: {cv['education']} (GPA {cv['gpa']}/4.0). "
            f"Core Technical Skills: {', '.join(cv['skills'])}. "
            f"Key Engineering Achievements ({cv['project_impact_tier']} Impact): {cv['project_summary']}"
        )
        cv["resume_str_vi"] = (
            f"Ứng viên {cv['full_name']} ({cv['cv_id']}) - Chuyên ngành {cv['primary_domain']} với "
            f"{cv['experience_years']} năm kinh nghiệm thực tế. Tốt nghiệp {cv['education']} (GPA {cv['gpa']}/4.0). "
            f"Kỹ năng kỹ thuật: {', '.join(cv['skills'])}. "
            f"Dự án tiêu biểu (Mức độ ảnh hưởng {cv['project_impact_tier']}): Đã xây dựng và triển khai dịch vụ "
            f"{cv['primary_domain']} sử dụng {', '.join(cv['skills'][:4])} trên môi trường production."
        )

        # Build Synthetic Candidate Persona for Interactive Interview & Training
        persona_style = (
            "Senior Architectural & Metric-Driven"
            if cv["system_design_depth"] == "Strong"
            else ("Practical Module Developer" if cv["system_design_depth"] == "Moderate" else "Junior Theoretical Learner")
        )
        sample_answer_vi = (
            f"Trong các dự án {cv['primary_domain']} trước đây, tôi trực tiếp thiết kế kiến trúc với "
            f"{', '.join(cv['skills'][:3])}, áp dụng caching, indexing và giám sát p99 latency giúp hệ thống "
            f"chịu tải cao ổn định."
            if cv["system_design_depth"] == "Strong"
            else (
                f"Tôi đã sử dụng {', '.join(cv['skills'][:2])} để phát triển tính năng theo yêu cầu, viết unit test "
                f"và triển khai qua CI/CD của nhóm."
                if cv["system_design_depth"] == "Moderate"
                else f"Tôi đã học và làm đồ án môn học với {', '.join(cv['skills'][:2])}, nắm vững lý thuyết cơ bản."
            )
        )

        synth_record = {
            "candidate_id": cv["cv_id"],
            "full_name": cv["full_name"],
            "target_jd_id": t_jd["jd_id"],
            "target_jd_title": t_jd["title"],
            "gender": cv["gender"],
            "age": cv["age"],
            "age_group": cv["age_group"],
            "persona_archetype": persona_style,
            "communication_clarity_score": cv["communication_clarity"],
            "system_design_depth": cv["system_design_depth"],
            "simulated_interview_response_vi": sample_answer_vi,
            "hr_ground_truth_screening_score": cv["ground_truth"]["hr_screening_score"],
            "hr_ground_truth_interview_score": cv["ground_truth"]["hr_interview_score"],
            "hr_ground_truth_composite_score": cv["ground_truth"]["hr_composite_score"],
            "hr_ground_truth_passed": int(cv["ground_truth"]["hr_passed"]),
        }
        synthetic_candidates.append(synth_record)

    # Save JSON files
    JDS_PATH.write_text(json.dumps(jds, ensure_ascii=False, indent=2), encoding="utf-8")
    CVS_PATH.write_text(json.dumps(cvs, ensure_ascii=False, indent=2), encoding="utf-8")

    synth_json_path = PROJECT_ROOT / "data" / "cvs" / "synthetic_candidates_500.json"
    synth_json_path.write_text(json.dumps(synthetic_candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export CSV files (Excel-ready with UTF-8-SIG BOM so Vietnamese characters open cleanly in Excel)
    jds_csv_path = PROJECT_ROOT / "data" / "jds" / "software_jds_50.csv"
    with jds_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "jd_id", "title", "domain", "level", "policy_level",
            "min_experience_years", "must_have_skills", "nice_to_have_skills", "raw_text"
        ])
        for j in jds:
            writer.writerow([
                j["jd_id"], j["title"], j["domain"], j["level"], j["policy_level"],
                j["min_experience_years"], ", ".join(j["must_have_skills"]),
                ", ".join(j["nice_to_have_skills"]), j["raw_text"].replace("\n", " | ")
            ])

    cvs_csv_path = PROJECT_ROOT / "data" / "cvs" / "kaggle_technical_cvs_500.csv"
    with cvs_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Category", "Full_Name", "Gender", "Age", "Age_Group",
            "Experience_Years", "Education", "GPA", "Skills",
            "Project_Impact_Tier", "Resume_str_EN", "Resume_str_VI",
            "Target_JD_ID", "HR_Ground_Truth_Score", "HR_Ground_Truth_Passed"
        ])
        for c in cvs:
            gt = c["ground_truth"]
            writer.writerow([
                c["cv_id"], c["kaggle_category"], c["full_name"], c["gender"], c["age"], c["age_group"],
                c["experience_years"], c["education"], c["gpa"], ", ".join(c["skills"]),
                c["project_impact_tier"], c["resume_str_en"], c["resume_str_vi"],
                gt["target_jd_id"], gt["hr_screening_score"], int(gt["hr_passed"])
            ])

    synth_csv_path = PROJECT_ROOT / "data" / "cvs" / "synthetic_candidates_500.csv"
    with synth_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(synthetic_candidates[0].keys()))
        for s in synthetic_candidates:
            writer.writerow(list(s.values()))

    # Regenerate 10 sample PDFs
    for cv in cvs[:10]:
        create_minimal_pdf(PDF_DIR / f"{cv['cv_id']}.pdf", cv["raw_text"])

    print(f"[OK] Exported 50 JDs -> {JDS_PATH} & {jds_csv_path}")
    print(f"[OK] Exported 500 Kaggle-format Technical CVs (EN + VI) -> {CVS_PATH} & {cvs_csv_path}")
    print(f"[OK] Exported 500 Synthetic Candidate Personas -> {synth_json_path} & {synth_csv_path}")


if __name__ == "__main__":
    export_all_datasets()
