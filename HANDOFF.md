# HANDOFF — Hierarchical Multi-Agent HR Automation

Thư mục gốc dự án: `/home/john/.gemini/antigravity/scratch/hr-multi-agent`
Môi trường Python: `/home/john/miniforge3/bin/python3` (Python 3.14.7, HP 15-bs0xx Intel Core i5-8250U, 8GB RAM, không có GPU rời).

---

## 1. Cấu trúc thư mục hiện tại & Chức năng từng file chính

```text
hr-multi-agent/
├── app.py                                              # Web App Streamlit 4 trang (Tuyển dụng tự động, Chat Phỏng vấn AI, HR Policy RAG & Ẩn danh PDF, Báo cáo Thực nghiệm & MongoDB).
├── data/
│   ├── company_policies/hr_policy_and_bias_guidelines.md # Tài liệu quy chế tuyển dụng & chống thiên vị (nguồn cho RAG).
│   ├── cvs/
│   │   ├── download_data.py                            # Script tải dữ liệu thật (Kaggle + HuggingFace + Faker 100 synthetic).
│   │   ├── data/cvs_500/                               # 500 file CV PDF thật (238 Kaggle + 262 HF Tech).
│   │   ├── data/jds_50/software_jds_50.json            # 50 JD phần mềm thật từ HuggingFace.
│   │   └── data/synthetic/synthetic_candidates_100.json# 100 hồ sơ synthetic (50 cặp Nam trẻ / Nữ lớn tuổi).
│   ├── expanded/
│   │   ├── test_500_pdfs_all_pages.json                # Trích xuất đủ mọi trang của 500 PDF test (avg 1.84 trang, 0 PDF rỗng).
│   │   ├── train_pairs.json / val_pairs.json / test_pairs.json # 4,800 Train / 1,200 Val / 1,000 Test (0% trùng lặp cả CV & JD).
│   │   ├── minilm_pair_embeddings.npz                  # Cache vector embeddings all-MiniLM-L6-v2.
│   │   └── counterfactual_bias_200_2x2.json            # 200 hồ sơ đối chứng 2x2 (tách riêng Giới tính x Tuổi tác).
│   ├── evaluation/
│   │   ├── llm_judge_test_200.json                     # 200 cặp Test ngẫu nhiên để chấm LLM-as-a-Judge.
│   │   └── human_verification_40.csv                   # 40 cặp mẫu chờ người thật điền nhãn để tính Cohen's kappa.
│   ├── prepare_expanded_dataset.py                     # Pipeline đọc tất cả trang 500 PDF + tải Train/Val HF tách biệt + tạo 2x2 bias set.
│   └── results/
│       ├── colab_cross_encoder_results.json            # Kết quả thực nghiệm Cross-Encoder + 2 Baselines + 2x2 Bias Audit (Colab T4).
│       ├── colab_cross_encoder_benchmark.png           # Biểu đồ Loss & Benchmark thật từ Colab T4.
│       ├── colab_qwen_crewai_eval_report.json          # Kết quả Official CrewAI (Qwen2.5-7B) vs Google Gemma2-9B Judge (Colab T4).
│       └── transfer_learning_report.json               # Kết quả Transfer Learning 5 seeds local (MiniLM-L6-v2).
├── src/
│   ├── agents/crew_pipeline.py                         # Orchestrator local mô phỏng giao diện CrewAI Hierarchical (ThreadPoolExecutor x3) + gọi API OpenAI-compatible tùy chọn.
│   ├── database/mongo_state.py                         # SharedMongoState: hỗ trợ pymongo (nếu có MONGODB_URI) hoặc fallback JSON local (`data/mongodb_shared_state.json`).
│   ├── parsers/cv_docling_parser.py                    # Adapter Docling (nếu cài) + fallback pypdf + regex ẩn danh PII.
│   ├── rag/policy_rag.py                               # Hybrid BM25 retriever trên `hr_policy_and_bias_guidelines.md`.
│   ├── models/train_transfer_learning.py               # Benchmark 3 Baselines + Transfer Learning 5 seeds (MiniLM-L6-v2) + 2x2 Bias Audit.
│   ├── evaluation/evaluate_pipeline.py                 # Tổng hợp & in các báo cáo đã kiểm chứng (không còn code giả số).
│   └── evaluation/evaluate_llm_judge_and_kappa.py      # Script chấm LLM-as-a-Judge qua API và tính Cohen's kappa từ `human_verification_40.csv`.
├── notebooks/
│   ├── Colab_Transfer_Learning_and_Qwen_QLoRA_HR.ipynb # Colab T4: Fine-tune Cross-Encoder (Cell 1–5 chạy xong) + QLoRA Qwen2.5-7B (Cell 6).
│   └── Colab_CrewAI_Qwen2_5_7B_and_Gemini_Judge.ipynb  # Colab T4: Official CrewAI (`Process.hierarchical`) + Ollama `qwen2.5:7b` vs `gemma2:9b` Judge (đã chạy xong).
├── models/transfer_minilm_matcher.pt                   # Trọng số Transfer Learning 5-seed đã lưu trên máy.
├── docs/Bao_Cao_Do_An.md & docs/Slide_Thuyet_Trinh.md  # Báo cáo 5 chương & 14 slide đã cập nhật số thật.
└── tests/test_pipeline.py                              # Unit test cũ (đang hỏng import, xem Mục 3).
```

*(Các file cũ/legacy không còn dùng cho kết quả chính: `data/generate_dataset.py`, `data/export_kaggle_and_synthetic_data.py`, `src/parsers/ingest_real_data.py`, `src/models/train_neural_matcher.py`, `src/models/train_ablation_study.py`, `notebooks/QLoRA_Finetune_Qwen2_5_7B_HR.ipynb`).*

---

## 2. Những module/tính năng ĐÃ chạy thành công với dữ liệu thật

1. **Trích xuất toàn bộ trang 500 PDF thật + Chia tập Disjoint CV & JD (`data/prepare_expanded_dataset.py`):**
   - Kết quả: 500/500 PDF đọc được (`avg 1.84 trang/PDF`, `0 PDF rỗng`, `66.9%` kỹ năng xuất hiện sau token 150); `4,800 Train / 1,200 Val / 1,000 Test` (0% trùng lặp).
   - Lệnh chạy: `/home/john/miniforge3/bin/python3 -u data/prepare_expanded_dataset.py`
2. **Transfer Learning 5-seed Local + 3 Baselines + 2×2 Counterfactual Bias Audit (`src/models/train_transfer_learning.py`):**
   - Kết quả (Test 1,000 cặp, weak labels): `TF-IDF + LogReg` (`F1=0.7721, AUC=0.7057`), `MiniLM Zero-Shot` (`F1=0.7636, Spearman=0.3568`), `MiniLM + Symmetric Transfer MLP 5 seeds` (`F1=0.7919 ± 0.0148`). Bias Audit 2×2 phát hiện lệch giới tính `max|diff|=0.1751 (p<0.0001)` trước ẩn danh và `0.000000` sau PII redaction.
   - Lệnh chạy: `/home/john/miniforge3/bin/python3 -u src/models/train_transfer_learning.py`
3. **Fine-tune Cross-Encoder trên Google Colab T4 GPU (`notebooks/Colab_Transfer_Learning_and_Qwen_QLoRA_HR.ipynb`, Cell 1–5):**
   - Kết quả lưu tại `data/results/colab_cross_encoder_results.json`: `Cross-Encoder` đạt `Test Acc=0.6560, F1=0.7060, AUC=0.7763, Spearman=0.6024` (cao hơn `TF-IDF Cosine` F1=0.2324 và `TF-IDF + LogReg` F1=0.6613); 2×2 Bias Audit: `Gender max|diff|=0.0219 (p=0.0000)` $\rightarrow$ `0.000000` sau PII redaction.
4. **Official CrewAI (`Process.hierarchical`) + Ollama `qwen2.5:7b` vs `gemma2:9b` trên Colab T4 (`notebooks/Colab_CrewAI_Qwen2_5_7B_and_Gemini_Judge.ipynb`):**
   - Kết quả lưu tại `data/results/colab_qwen_crewai_eval_report.json`: CrewAI chạy thật hoàn tất `478.28s`; Parallel 3 workers tăng tốc **`1.80×`** (`16.36s -> 9.07s`); Per-JD Spearman trung bình **`0.6247`** (2 JD đạt `0.8089`, `0.8030`); Screening Accuracy `86.67%` (Global Spearman `0.5884`); Interview Fairness `4.40/5`.
5. **Tổng hợp báo cáo & Web App Streamlit (`app.py`, `src/evaluation/evaluate_pipeline.py`):**
   - Lệnh kiểm tra báo cáo: `/home/john/miniforge3/bin/python3 src/evaluation/evaluate_pipeline.py`
   - Lệnh chạy Web App: `/home/john/miniforge3/bin/streamlit run app.py` (mở `http://localhost:8501`).

---

## 3. Những phần ĐANG LỖI, chưa hoàn thiện, hoặc dùng mock/hardcode/fallback

1. **Chế độ mặc định trên Web App (`app.py` & `src/agents/crew_pipeline.py`):**
   - `src/agents/crew_pipeline.py` **KHÔNG dùng thư viện `crewai` thật** trên laptop (chỉ là class tự viết mô phỏng `Agent/Task/Process.hierarchical` + `ThreadPoolExecutor`). Thư viện `crewai` thật hiện chỉ chạy trong Notebook Colab #2.
   - Khi chạy chế độ mặc định (`Local Hybrid Engine` không có API key), `CV_Screener`, `Interviewer` và `Ranker` trên `app.py` chấm điểm bằng **công thức rule-based + template câu hỏi cố định** (chưa gọi `Qwen2.5-7B` thật và chưa nối trọng số `transfer_minilm_matcher.pt` hay `best_cross_encoder_hr.pt` vào luồng chấm điểm của `app.py`).
   - Trong `app.py` Trang 2 (`Phòng Phỏng vấn AI`), việc chấm điểm câu trả lời chat của người dùng hiện là **heuristic đếm độ dài từ + từ khóa kỹ thuật**, không gọi LLM chấm thật.
2. **Docling & MongoDB trên laptop đang chạy ở chế độ fallback:**
   - Thư viện `docling` chưa cài trên laptop $\rightarrow$ `CVDoclingParser` đang fallback sang `pypdf` + regex.
   - Không có `mongod` chạy local và chưa cấu hình `MONGODB_URI` $\rightarrow$ `SharedMongoState` đang fallback sang file JSON `data/mongodb_shared_state.json`.
3. **Kết quả đánh giá Qwen2.5-7B trên Colab có chỉ số chưa đạt mục tiêu đề bài:**
   - Trong `colab_qwen_crewai_eval_report.json`: `cv_screening precision = 0.0, recall = 0.0, f1 = 0.0, kappa = 0.0` (do 60 cặp chọn hoàn toàn ngẫu nhiên có 86.7% không khớp và lọt JD phi kỹ thuật *"Data Entry Clerk"*, dẫn đến `TP = 0`); `interview_question_quality = 2.393 / 5.0` (do sinh câu hỏi cả cho các cặp không khớp JD, làm `cv_personalization = 1.33`). Cần lọc sạch JD phần mềm + chọn tập test cân bằng (hoặc chỉ phỏng vấn ứng viên đậu vòng CV) nếu muốn chạy lại để lấy Precision & Interview Quality hợp lệ.
4. **Chưa có nhãn người thật (`human_verification_40.csv`):**
   - File `data/evaluation/human_verification_40.csv` đang để trống 40 dòng, chưa điền tay để chạy `--check-human-kappa`.
5. **Lỗi code nhỏ còn sót:**
   - `tests/test_pipeline.py` đang bị lỗi `ImportError` vì vẫn gọi `run_full_benchmark` đã bị xóa khỏi `src/evaluation/evaluate_pipeline.py`.
   - Cell 6 QLoRA `Qwen2.5-7B` trong `Colab_Transfer_Learning_and_Qwen_QLoRA_HR.ipynb` bị lỗi `NotImplementedError` do `bfloat16` với `fp16=True` trên T4 GPU (cần thêm `torch_dtype=torch.float16` nếu muốn chạy lại).

---

## 4. Biến môi trường (`.env`), kết nối LLM (`Qwen2.5-7B`) và MongoDB hiện tại

Hiện tại **chưa có file `.env`** ở thư mục gốc; code đọc trực tiếp từ biến môi trường hệ thống (`os.getenv`) hoặc nhập trên giao diện Sidebar của `app.py`:

| Biến môi trường | Nơi sử dụng | Mặc định hiện tại | Ghi chú |
| :--- | :--- | :--- | :--- |
| `QWEN_API_KEY` (hoặc `OPENAI_API_KEY`) | `src/agents/crew_pipeline.py` | `""` (rỗng $\rightarrow$ chạy Local rule fallback) | Điền API key (OpenRouter / HF / Groq) hoặc `"ollama"` nếu chạy Ollama. |
| `QWEN_API_BASE` | `src/agents/crew_pipeline.py` | `https://router.huggingface.co/v1/chat/completions` | Đổi thành `http://localhost:11434/v1/chat/completions` nếu kết nối Ollama/ngrok từ Colab. |
| `MONGODB_URI` | `src/database/mongo_state.py` | `""` (rỗng $\rightarrow$ fallback `data/mongodb_shared_state.json`) | Nếu truyền URI MongoDB Atlas / local `mongod`, `pymongo` (đã cài sẵn) sẽ tự kết nối tới DB `hr_automation_crewai`. |
| `JUDGE_API_KEY`, `JUDGE_API_BASE`, `JUDGE_MODEL` | `src/evaluation/evaluate_llm_judge_and_kappa.py` | `""` / OpenAI URL / `gpt-4o-mini` | Dùng cho script chạy LLM-as-a-Judge độc lập trên local. |

* **Kết nối `Qwen2.5-7B` hiện tại:**
  - **Trên Google Colab T4:** Chạy qua **Ollama** (`ollama pull qwen2.5:7b`, `OLLAMA_NUM_PARALLEL=3`) ở `http://localhost:11434`, kết nối trực tiếp vào `crewai.LLM(model="ollama/qwen2.5:7b", base_url="http://localhost:11434")`.
  - **Trên laptop local:** `QwenLLMClient` trong `src/agents/crew_pipeline.py` chỉ gọi API cho bước `analyze_jd()` (trả về ghi chú `llm_analysis_note`), **chưa gọi `self.llm.chat_completion()`** trong `_screen_single_cv()` và `conduct_technical_interview()`. Nếu muốn `app.py` gọi `Qwen2.5-7B` thật ở tất cả các bước, cần nối thêm lời gọi LLM vào hai hàm này và trỏ `QWEN_API_BASE` tới Cloud API hoặc tunnel Ollama từ Colab.
* **Kết nối MongoDB hiện tại:** `pymongo` đã được cài trong `miniforge3`. Khi chưa đặt `MONGODB_URI`, mọi `insert_document()` / `find_documents()` được lưu đồng bộ vào `data/mongodb_shared_state.json` với 5 collections (`jd_analyses`, `cv_screenings`, `interviews`, `rankings`, `agent_logs`).
