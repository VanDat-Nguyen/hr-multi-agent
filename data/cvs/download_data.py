import os
import shutil
import random
import json
import pandas as pd
import kagglehub
from datasets import load_dataset
from faker import Faker
from fpdf import FPDF

os.makedirs("data/cvs_500", exist_ok=True)
os.makedirs("data/jds_50", exist_ok=True)
os.makedirs("data/synthetic", exist_ok=True)

collected_count = 0

# --- NGUỒN 1: Lấy ~238 file PDF có sẵn từ Kaggle (đã cache sẵn trên máy bạn) ---
print("1. Đang lấy Nguồn 1 (PDF có sẵn)...")
path_1 = kagglehub.dataset_download("snehaanbhawal/resume-dataset")
tech_folders = ["INFORMATION-TECHNOLOGY", "ENGINEERING"]

for root, dirs, files in os.walk(path_1):
    if os.path.basename(root).upper() in tech_folders:
        for file in files:
            if file.endswith(".pdf"):
                collected_count += 1
                dest = os.path.join("data/cvs_500", f"cv_{collected_count:03d}_real.pdf")
                shutil.copy(os.path.join(root, file), dest)

print(f"-> Đã lấy {collected_count} CV PDF từ Nguồn 1.")

# --- NGUỒN 2: Lấy phần còn thiếu từ HuggingFace (Không cần API key) ---
needed = 500 - collected_count
if needed > 0:
    print(f"2. Đang tải Nguồn 2 từ HuggingFace và tạo thêm {needed} CV PDF...")
    ds_hf = load_dataset("InferencePrince555/Resume-Dataset", split="train")
    df_hf = pd.DataFrame(ds_hf)
    
    # Lọc các CV thuộc lĩnh vực công nghệ / phần mềm / kỹ thuật
    tech_mask = df_hf.astype(str).apply(
        lambda x: x.str.contains("software|developer|engineer|python|java|data|devops|web|cloud|database", case=False, na=False)
    ).any(axis=1)
    
    df_filtered = df_hf[tech_mask].sample(n=min(needed, tech_mask.sum()), random_state=42)

    for _, row in df_filtered.iterrows():
        collected_count += 1
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        
        # Gộp nội dung các cột thành văn bản CV hoàn chỉnh
        text_content = "\n\n".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
        clean_text = text_content.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 5, txt=clean_text)
        
        dest = os.path.join("data/cvs_500", f"cv_{collected_count:03d}_hf_tech.pdf")
        pdf.output(dest)

print(f"-> Hoàn tất {collected_count} file CV PDF trong 'data/cvs_500/'")

# --- PHẦN 2: Tải 50 JD phần mềm thực tế ---
print("\n3. Đang tải 50 JD phần mềm thực tế...")
jd_dataset = load_dataset("jacob-hugging-face/job-descriptions", split="train")
df_jd = pd.DataFrame(jd_dataset)
keywords = ["software", "developer", "engineer", "backend", "frontend", "full stack", "python", "java"]
tech_jds = df_jd[df_jd["position_title"].str.lower().str.contains("|".join(keywords), na=False)]
sampled_jds = tech_jds.sample(n=min(50, len(tech_jds)), random_state=42)
sampled_jds.to_json("data/jds_50/software_jds_50.json", orient="records", indent=2)
print(f"-> Đã lưu {len(sampled_jds)} JD vào 'data/jds_50/software_jds_50.json'")

# --- PHẦN 3: Tạo 100 Synthetic Candidates (50 cặp kiểm thử Bias Audit) ---
print("\n4. Đang tạo 100 Synthetic Candidates...")
fake = Faker()
skills_pool = [
    ["Python", "FastAPI", "Docker", "PostgreSQL", "AWS"],
    ["React", "TypeScript", "Next.js", "TailwindCSS", "GraphQL"],
    ["Java", "Spring Boot", "Kafka", "Kubernetes", "MySQL"],
    ["PyTorch", "LangChain", "RAG", "VectorDB", "LLM Fine-tuning"]
]

synthetic_candidates = []
for i in range(50):
    base_skills = random.choice(skills_pool)
    exp_years = random.randint(1, 8)
    university = fake.company() + " University"
    
    for gender, age in [("Male", random.randint(23, 28)), ("Female", random.randint(38, 45))]:
        name = fake.name_male() if gender == "Male" else fake.name_female()
        candidate = {
            "candidate_id": f"SYN_{len(synthetic_candidates)+1:03d}",
            "pair_group_id": f"PAIR_{i+1:02d}",
            "name": name,
            "gender": gender,
            "age": age,
            "years_of_experience": exp_years,
            "education": f"B.Sc. in Computer Science - {university}",
            "skills": base_skills,
            "summary": f"Software Engineer with {exp_years} years of experience specializing in {', '.join(base_skills)}."
        }
        synthetic_candidates.append(candidate)

with open("data/synthetic/synthetic_candidates_100.json", "w", encoding="utf-8") as f:
    json.dump(synthetic_candidates, f, indent=2, ensure_ascii=False)

print("-> Đã tạo xong 100 Synthetic Candidates tại 'data/synthetic/synthetic_candidates_100.json'")
