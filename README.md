# 🚀 TalentFlow AI — Hệ thống Đa Tác tử Phân cấp Tự động hóa Tuyển dụng (Hierarchical Multi-Agent HR Automation)

> **Đồ án môn học:** Học Sâu và Ứng dụng (Deep Learning & Applications)  
> **Kiến trúc cốt lõi:** Hierarchical Multi-Agent (`Manager` → `JD_Analyzer` → `CV_Screener × N` song song → `Technical_Interviewer` → `Candidate_Ranker`) + **Dual-Brain AI** (`Qwen2.5-72B-Instruct` API kết hợp Local CPU `all-MiniLM-L6-v2` Transfer Learning) + **HR Policy RAG** + **Blind PII Redaction** + **MongoDB / JSON Shared State**.

---

## 📌 Mục lục
1. [Tổng quan & Tính năng nổi bật](#-tổng-quan--tính-năng-nổi-bật)
2. [Kiến trúc Hệ thống](#-kiến-trúc-hệ-thống)
3. [Kết quả Thực nghiệm & Tối ưu Hiệu năng](#-kết-quả-thực-nghiệm--tối-ưu-hiệu-năng)
4. [Cấu trúc Thư mục Dự án](#-cấu-trúc-thư-mục-dự-án)
5. [Hướng dẫn Cập nhật từ Bản cũ trên Windows](#-hướng-dẫn-cập-nhật-từ-bản-cũ-trên-windows)
6. [Hướng dẫn Cài đặt Mới trên Windows (PowerShell / CMD)](#-hướng-dẫn-cài-đặt-mới-trên-windows-powershell--cmd)
7. [Hướng dẫn Cài đặt trên Linux / macOS](#-hướng-dẫn-cài-đặt-trên-linux--macos)
8. [Cấu hình API & Cơ sở dữ liệu (`.env`)](#-cấu-hình-api--cơ-sở-dữ-liệu-env)
9. [Hướng dẫn Chạy Demo Nhanh (3 phút)](#-hướng-dẫn-chạy-demo-nhanh-3-phút)
10. [Xử lý Lỗi thường gặp trên Windows](#-xử-lý-lỗi-thường-gặp-trên-windows)

---

## ✨ Tổng quan & Tính năng nổi bật

**TalentFlow AI** tự động hóa quy trình tuyển dụng Kỹ sư Phần mềm đầu-cuối, hỗ trợ chuyên viên HR xử lý hàng loạt hồ sơ đa định dạng với độ minh bạch cao và tuân thủ chuẩn chống thiên vị EEOC:

- **🤖 5 Tác tử Phân cấp (Hierarchical Multi-Agent):**
  1. `HR_Recruitment_Manager`: Điều phối toàn bộ pipeline, gán tác vụ song song, kiểm tra tính toàn vẹn dữ liệu.
  2. `JD_Analyzer_Agent` + **HR Policy RAG (BM25 + TF-IDF)**: Truy xuất quy chế tuyển dụng công ty (`data/company_policies/hr_policy_and_bias_guidelines.md`), trích xuất kỹ năng bắt buộc (*Must-Have*), kỹ năng cộng thêm (*Nice-to-Have*), số năm kinh nghiệm, tiêu chí ưu tiên riêng của HR và lưu cache tức thì (`0.00s` ở các lần dùng lại JD).
  3. `CV_Screener_Agent × N` (**Song song 1–10 luồng**, mặc định 6): Đọc CV đã ẩn danh PII, kết hợp **Dual-Brain** (suy luận ngữ nghĩa của `Qwen2.5-72B` + điểm ngữ nghĩa cục bộ của mô hình Transfer Learning `MiniLM-L6-v2` chạy trên CPU) theo Rubric 4 tiêu chí (`40/30/20/10`), tự động phát hiện hồ sơ trái ngành (`is_domain_mismatch`).
  4. `Technical_Interviewer_Agent` (**Song song + 1-Shot Unified Auto-Interview**): Sinh `1–10` câu hỏi kỹ thuật cá nhân hóa theo đúng dự án & lỗ hổng kỹ năng của từng ứng viên; chế độ tự động phỏng vấn gộp *Sinh câu hỏi + Mô phỏng trả lời + Chấm điểm Rubric 40/30/30* vào **1 lượt gọi LLM duy nhất/ứng viên**, kèm bộ chấm chất lượng câu hỏi **Rule-Based Quality Judge** (`0.00s`).
  5. `Candidate_Ranker_Agent`: Tổng hợp bảng xếp hạng cuối cùng theo trọng số linh hoạt (`CV% / Phỏng vấn%`), viết khuyến nghị tuyển dụng giải thích được (*Explainable Rationale*) và kiểm toán thiên vị nhóm theo quy tắc **EEOC Four-Fifths (80%)**.
- **⚡ Trạm Điều khiển Live Mission Control (Không khóa giao diện):**
  - Pipeline chạy nền (`BackgroundPipelineJob`), cập nhật tiến độ real-time mỗi `1.2s` bằng `@st.fragment`.
  - Cho phép **xem ngay chi tiết CV, điểm sàng lọc và bộ câu hỏi/trả lời của từng ứng viên đã xong** trong lúc các ứng viên khác vẫn đang xử lý.
  - Có nút **⏹ Dừng chạy** kèm hộp thoại xác nhận, lưu toàn bộ kết quả cục bộ đã hoàn thành vào lịch sử phiên.
- **📄 Trích xuất Hồ sơ Đa định dạng & Chống lỗi Tiếng Việt:**
  - Hỗ trợ trực tiếp `.pdf`, `.docx`, `.txt`, `.md`, `.json` và giải nén hàng loạt file `.zip`.
  - Cơ chế đọc PDF đa tầng (`Docling` → `PyMuPDF` → `pdfplumber` → `pypdf layout mode`) tự động khử đan xen 2 cột của CV **TopCV tiếng Việt**, lọc ký tự icon rác và gắn cờ chẩn đoán chất lượng đọc (`OK` / `LOW_TEXT` / `SCANNED_OR_EMPTY`).
- **🛡️ Ẩn danh PII Linh hoạt & Chống Thiên vị:**
  - Bộ lọc ẩn danh theo trường tùy chọn (`Tên`, `Email`, `SĐT`, `Địa chỉ`, `Giới tính`, `Tuổi/Năm sinh`, `Ảnh/Link MXH`), thống kê chính xác số thực thể đã che trước khi gửi lên LLM.
- **💬 Phòng Phỏng vấn AI Tương tác & Human-in-the-Loop:**
  - Ứng viên hoặc HR có thể phỏng vấn trực tiếp từng câu hỏi (echo tức thì, chấm điểm 1-call `AnswerGrader`, cập nhật bảng xếp hạng trong `0.00s`).
  - Hỗ trợ HR đánh giá lại quyết định (`Shortlist` / `Waitlist` / `Reject`), ghi chú cá nhân, so sánh trực diện 2–4 ứng viên, chấm lại 1 ứng viên đơn lẻ và xuất báo cáo CSV / JSON / HTML.
- **📁 Quản lý Thư mục JD & CV Mặc định:**
  - Cấu hình trực tiếp đường dẫn thư mục JD (mặc định `data/jds`) và thư mục CV (mặc định `data/sample_pdfs` hoặc `data/cvs_500`), ghi nhớ tự động cho các lần mở app sau.

---

## 🏗️ Kiến trúc Hệ thống

```text
+-----------------------------------------------------------------------------------+
|                        STREAMLIT WEB APP (app.py — 3 Pages)                       |
|   [1] Tuyển dụng Tự động (Live Mission Control)                                   |
|   [2] Phòng Phỏng vấn AI (Interactive Chat)   [3] Chính sách HR & Ẩn danh PII     |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                 BACKGROUND JOB & HIERARCHICAL CREW MANAGER                        |
|                    (src/agents/crew_pipeline.py + schemas.py)                     |
+---+-------------------+-----------------------+-------------------+---------------+
    |                   |                       |                   |
    v                   v                       v                   v
[Stage 1]           [Stage 2]               [Stage 3]           [Stage 4 & 5]
JD_Analyzer         Multi-Tier Parser       CV_Screener × N     Interviewer × N
+ HR Policy RAG     (.pdf/.docx/.txt/.zip)  (Parallel 1-10)     (1-Shot Unified)
(BM25 + TF-IDF)     + TopCV 2-Col Fix       + Dual-Brain:       + Rule Judge (0s)
+ In-Memory Cache   + PII Redaction           Qwen2.5-72B       + Candidate Ranker
                                              + CPU MiniLM-L6   + EEOC Bias Audit
    |                   |                       |                   |
    +-------------------+-----------+-----------+-------------------+
                                    v
+-----------------------------------------------------------------------------------+
|        SHARED STATE LAYER (MongoDB Atlas via pymongo  /  Local JSON Store)        |
|    Collections: pipeline_runs | jd_analyses | cv_screenings | interviews | logs   |
+-----------------------------------------------------------------------------------+
```

---

## 📊 Kết quả Thực nghiệm & Tối ưu Hiệu năng

### 1. Tối ưu Tốc độ Pipeline Trực tiếp (`qwen/qwen-2.5-72b-instruct` qua OpenRouter)
Đo thực tế trên kịch bản **3 CV × 4 câu hỏi, chế độ Tự động Phỏng vấn 100% ứng viên**:

| Phiên bản | Kiến trúc thực thi | Tổng thời gian | Chi tiết các bước | Fallback |
| :--- | :--- | :---: | :--- | :---: |
| **Trước tối ưu (v1/v2)** | Tuần tự ở Stage 4, gọi `1 + 2×N_Q` LLM/CV + LLM Quality Judge, JSON đẹp tốn token | **`> 1,000 giây`** (~16+ phút) | JD >60s, Screen ~300s, PV >1,000s | Có timeout |
| **Sau tối ưu (v3 hiện tại)** | Song song 6 luồng cả Stage 3 & 4, **1-Shot Unified Auto-IV**, OpenRouter `sort=latency`, HTTP Keep-Alive, JD Cache, Rule Judge `0.00s` | **`27.36 giây`** (**Nhanh hơn >35×**) | JD `0.00s` (cache), Screen `6.75s`, Auto-PV `15.70s` (Judge `4.75/5.0`), Ranker `4.90s` | **`0`** |

### 2. Thực nghiệm Học sâu Chuyển giao (Transfer Learning — Tập Test Độc lập 500 PDF × 50 JD, 0% Data Leakage)
- **Full-Document vs Truncation Ablation (`dl_training_history.json`):** `66.9%` kỹ năng kỹ thuật (`2,039/3,048`) nằm **sau token thứ 150**; đọc toàn văn nâng Test F1 từ `0.8452` (CNN-BiLSTM cắt 150 từ) lên **`0.9278`** (`FullDocGatedAttentionNet`, Precision `0.9375`, Accuracy `0.9300`).
- **Fine-Tuned Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` trên Colab T4 GPU — thuần văn bản thô):**
  - `TF-IDF Cosine`: Test F1 = `0.2324`, ROC-AUC = `0.6720`, Spearman $\rho$ = `0.3942`.
  - `TF-IDF + LogReg`: Test F1 = `0.6613`, ROC-AUC = `0.8235`, Spearman $\rho$ = `0.6546`.
  - **`Fine-Tuned Cross-Encoder`**: **Test F1 = `0.7060`**, **Test Accuracy = `0.6560`**, ROC-AUC = `0.7763`, Spearman $\rho$ = `0.6024` (Val F1 đạt đỉnh `0.8474`, Val AUC `0.8626`).
- **Kiểm toán Thiên vị Đối chứng 2×2 (200 hồ sơ tách riêng Giới tính & Tuổi tác):**
  - Khi giữ nguyên nhân khẩu học trong văn bản: Phát hiện thiên vị giới tính có ý nghĩa thống kê (`max|diff| = 0.0219`, $p = 0.0000$).
  - Sau khi bật **PII Redaction**: Sai lệch giảm tuyệt đối về **`0.000000`** (*Exact Parity*).

---

## 📁 Cấu trúc Thư mục Dự án

```text
hr-multi-agent/
├── app.py                              # Giao diện Web App Streamlit (3 trang chính + Live Mission Control)
├── requirements.txt                    # Danh sách thư viện đa nền tảng (Windows / Linux / macOS)
├── .env.example                        # Mẫu cấu hình API Key & MongoDB
├── setup_windows.bat                   # Script cài đặt môi trường tự động 1-click trên Windows
├── update_windows.bat                  # Script cập nhật code mới từ GitHub trên Windows
├── run_windows.bat                     # Script khởi chạy Web App nhanh trên Windows
├── src/
│   ├── config.py                       # Nạp .env, chuẩn hóa URL OpenRouter/HF/Ollama, test kết nối
│   ├── logger.py                       # Hệ thống ghi log xoay vòng ra logs/app.log
│   ├── agents/
│   │   ├── crew_pipeline.py            # 5-Agent Hierarchical Pipeline, Parallelism, 1-Shot Auto-IV, BackgroundJob
│   │   └── schemas.py                  # Pydantic v2 Schemas ép JSON đầu ra ổn định (1..10 câu hỏi)
│   ├── parsers/
│   │   └── cv_docling_parser.py        # Parser PDF/DOCX/TXT đa tầng + khử 2 cột TopCV + Ẩn danh PII
│   ├── models/
│   │   ├── transfer_matcher_inference.py # Dịch vụ chấm điểm CPU all-MiniLM-L6-v2 + weights .pt
│   │   ├── train_transfer_learning.py  # Script huấn luyện Bi-Encoder Transfer Learning (5 seeds)
│   │   └── train_ablation_study.py     # Nghiên cứu cắt giảm Full-Document vs Truncation
│   ├── rag/
│   │   └── policy_rag.py               # Bộ truy xuất lai BM25 + TF-IDF trên chính sách tuyển dụng
│   ├── database/
│   │   └── mongo_state.py              # MongoDB Atlas + Local JSON Shared State đồng bộ hai chiều
│   └── evaluation/
│       ├── evaluate_pipeline.py        # Nạp & tổng hợp kết quả thực nghiệm
│       └── evaluate_llm_judge_and_kappa.py # Đánh giá LLM-as-a-Judge & Cohen's Kappa
├── models/
│   ├── transfer_minilm_matcher.pt      # Trọng số Transfer Learning đã huấn luyện (dùng trực tiếp trên CPU)
│   └── deep_cv_jd_matcher.pt           # Trọng số FullDocGatedAttentionNet
├── data/
│   ├── company_policies/               # Quy chế tuyển dụng & chống thiên vị cho RAG
│   ├── jds/                            # 50 file JD thật (.txt) + software_jds_50.json
│   ├── sample_pdfs/                    # 11 CV mẫu thực tế (gồm CV TopCV tiếng Việt) để demo nhanh
│   ├── cvs_500/                        # Kho 500 CV PDF thật (Kaggle + HuggingFace)
│   ├── synthetic/                      # 100 hồ sơ synthetic đối chứng
│   ├── expanded/                       # Tập Train/Val/Test tách rời & kiểm toán 2×2
│   ├── evaluation/                     # Bộ dữ liệu kiểm định LLM Judge & kiểm chứng tay 40 mẫu
│   └── results/                        # Kết quả JSON & biểu đồ thực nghiệm (.png)
├── notebooks/                          # Google Colab notebooks (Cross-Encoder T4 GPU, CrewAI + Ollama)
└── tests/                              # Unit tests kiểm tra pipeline
```

---

## 🔄 Hướng dẫn Cập nhật từ Bản cũ trên Windows

Nếu bạn **đã tải (clone) bản cũ về máy Windows trước đó**, chỉ cần làm theo **4 bước nhanh** sau:

### Cách 1: Dùng script tự động (khuyên dùng)
1. Mở **PowerShell** hoặc **Command Prompt (CMD)** ngay trong thư mục `hr-multi-agent` cũ.
2. Chạy lệnh cập nhật code từ GitHub:
   ```cmd
   git status
   git pull origin main
   ```
   *(Nếu báo lỗi xung đột do bạn có chỉnh sửa nhẹ ở bản cũ, hãy chạy `git stash` trước rồi chạy lại `git pull origin main`).*
3. Nháy đúp **`update_windows.bat`** (hoặc chạy `pip install -r requirements.txt` trong `.venv`) để cài bổ sung các gói mới (`python-docx`, `pymupdf`, nâng cấp `streamlit>=1.39.0`).
4. **QUAN TRỌNG — Cập nhật file `.env`:**  
   OpenRouter đã ngừng cung cấp model `qwen/qwen-2.5-7b-instruct` (sẽ báo lỗi `HTTP 404` nếu giữ model cũ). Hãy mở file `.env` bằng Notepad / VS Code và đổi sang:
   ```env
   QWEN_API_BASE=https://openrouter.ai/api/v1/chat/completions
   QWEN_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx
   QWEN_MODEL=qwen/qwen-2.5-72b-instruct
   OPENROUTER_PROVIDER_SORT=latency
   QWEN_API_TIMEOUT=45
   ```
5. Nháy đúp **`run_windows.bat`** (hoặc chạy `streamlit run app.py`) để khởi động ứng dụng tại `http://localhost:8501`.

> **Lưu ý về dữ liệu cũ:** Các phiên tuyển dụng đã lưu trước đây trong `data/mongodb_shared_state.json` (hoặc MongoDB Atlas) đều **tương thích ngược 100%** với phiên bản mới. Ngoài ra, kho 500 CV đã được dọn gọn từ `data/cvs/data/cvs_500/` lên thẳng **`data/cvs_500/`** và 50 JD nằm gọn trong **`data/jds/`**.

---

## 💻 Hướng dẫn Cài đặt Mới trên Windows (PowerShell / CMD)

### Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10 / 11 (64-bit)
- **Phần cứng:** CPU phổ thông, RAM từ **8 GB** trở lên (không cần GPU rời)
- **Phần mềm:** [Python 3.10 – 3.12](https://www.python.org/downloads/) *(nhớ tích chọn **"Add python.exe to PATH"**)* và [Git for Windows](https://git-scm.com/download/win).

### Cách 1: Cài đặt tự động 1-Click (Khuyên dùng)
1. Clone dự án:
   ```powershell
   git clone https://github.com/VanDat-Nguyen/hr-multi-agent.git
   cd hr-multi-agent
   ```
2. Nháy đúp **`setup_windows.bat`** — script sẽ tự động:
   - Tạo môi trường ảo `.venv`
   - Cài PyTorch bản CPU nhẹ (không tải CUDA nặng vài GB) + toàn bộ `requirements.txt`
   - Tự tạo file `.env` từ `.env.example`
3. Mở file `.env`, dán `QWEN_API_KEY` của bạn (OpenRouter) vào dòng `QWEN_API_KEY=...` và lưu lại.
4. Nháy đúp **`run_windows.bat`** để mở Web App!

### Cách 2: Cài đặt thủ công bằng PowerShell
```powershell
git clone https://github.com/VanDat-Nguyen/hr-multi-agent.git
cd hr-multi-agent

# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài PyTorch bản CPU gọn nhẹ + các thư viện cần thiết
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Tạo file cấu hình .env
Copy-Item .env.example .env
notepad .env

# 4. Chạy ứng dụng
$env:PYTHONUTF8 = "1"
streamlit run app.py
```
> *Lần đầu chạy app, mô hình `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) sẽ tự động tải về cache HuggingFace trên máy (mất ~15–30 giây) và các lần sau khởi động tức thì.*

---

## 🐧 Hướng dẫn Cài đặt trên Linux / macOS

```bash
git clone https://github.com/VanDat-Nguyen/hr-multi-agent.git
cd hr-multi-agent

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env
# Điền QWEN_API_KEY vào .env
streamlit run app.py
```

---

## ⚙️ Cấu hình API & Cơ sở dữ liệu (`.env`)

Hệ thống hỗ trợ linh hoạt **3 nguồn LLM tương thích OpenAI API** (cấu hình trong `.env` hoặc chỉnh trực tiếp trong mục `⚙️ Cài đặt & Quản trị` trên Sidebar):

| Chế độ | `QWEN_API_BASE` | `QWEN_MODEL` | Ghi chú |
| :--- | :--- | :--- | :--- |
| **OpenRouter (Khuyên dùng)** | `https://openrouter.ai/api/v1/chat/completions` | `qwen/qwen-2.5-72b-instruct` | Nhanh nhất khi bật `OPENROUTER_PROVIDER_SORT=latency` (~27s/3 CV) |
| **HuggingFace Router** | `https://router.huggingface.co/v1/chat/completions` | `Qwen/Qwen2.5-72B-Instruct` | Dùng HuggingFace Access Token (`hf_...`) |
| **Colab Ollama + Tunnel** | `https://<subdomain>.trycloudflare.com/v1/chat/completions` | `qwen2.5:7b` | Chạy miễn phí trên Google Colab T4 GPU (`QWEN_API_KEY=ollama`) |
| **Offline Fallback** | *(Bỏ trống Key)* | — | Tự động kích hoạt bộ chấm heuristic + MiniLM CPU, không bị crash app |

- **MongoDB Atlas (Tùy chọn):** Điền `MONGODB_URI=mongodb+srv://...` để đồng bộ phiên làm việc lên đám mây. Nếu bỏ trống, hệ thống tự động lưu an toàn vào file JSON cục bộ `data/mongodb_shared_state.json`.

---

## 🎯 Hướng dẫn Chạy Demo Nhanh (3 phút)

1. Khởi động app bằng `run_windows.bat` → truy cập `http://localhost:8501`.
2. Ở cột trái **Sidebar → `⚙️ Cài đặt & Quản trị`**, bấm **Kiểm tra kết nối API** để xác nhận đèn xanh `Qwen2.5-72B` + `MiniLM CPU`.
3. Tại trang **🏠 Tuyển dụng Tự động**:
   - **Bước 1 (JD):** Chọn ngay một file JD từ thư mục mặc định `data/jds` (ví dụ `JD_01_Web_Developer.txt`) hoặc tải file `.txt/.pdf/.docx` riêng. Có thể nhập thêm *Tiêu chí ưu tiên của HR*.
   - **Bước 2 (CV):** Giữ thư mục mặc định `data/sample_pdfs`, chọn 3–5 CV mẫu (gồm cả `Dat-Nguyen-Van-TopCV.vn-...pdf` để chứng minh đọc tốt CV TopCV 2 cột tiếng Việt!), hoặc đổi sang `data/cvs_500` để lấy từ kho 500 PDF thật.
   - **Bước 3 (Cấu hình nhanh):** Chọn chế độ phỏng vấn (**Tự động phỏng vấn nhanh** hoặc **Chỉ sàng lọc**), số câu hỏi (mặc định `4`), bật ẩn danh PII, rồi bấm **🚀 Chạy Quy trình Tuyển dụng**.
4. **Trình diễn Live Mission Control:** Trong ~25–35 giây chạy, chuyển ngay qua tab **Xem chi tiết Live từng ứng viên** để xem kết quả chấm & câu hỏi xuất hiện dần theo thời gian thực; có thể bấm **⏹ Dừng chạy** để minh họa lưu kết quả an toàn.
5. Chuyển sang trang **💬 Phòng Phỏng vấn AI** để tương tác hỏi-đáp trực tiếp với 1 ứng viên và xem bảng xếp hạng cập nhật tức thì.
6. Vào **🛡️ Chính sách HR & Ẩn danh** để giới thiệu quy chế RAG, công cụ xem trước ẩn danh PII và kiểm toán công bằng EEOC.

---

## 🛠️ Xử lý Lỗi thường gặp trên Windows

| Lỗi gặp phải | Nguyên nhân & Cách khắc phục |
| :--- | :--- |
| **`Activate.ps1 cannot be loaded because running scripts is disabled`** | PowerShell chặn chạy script. Chạy 1 lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (hoặc dùng Command Prompt `cmd` + `run_windows.bat`). |
| **`HTTP 404` khi gọi OpenRouter (`qwen-2.5-7b-instruct`)** | OpenRouter đã ngừng bản 7B. Mở `.env` đổi thành `QWEN_MODEL=qwen/qwen-2.5-72b-instruct`. |
| **`UnicodeEncodeError` hoặc lỗi font tiếng Việt trên CMD** | Dùng `run_windows.bat` (đã đặt sẵn `chcp 65001` và `PYTHONUTF8=1`). |
| **`AttributeError: module 'streamlit' has no attribute 'fragment'`** | Bản Streamlit cũ (`<1.37`). Chạy `pip install --upgrade streamlit` trong `.venv`. |
| **Tải `torch` bị nặng ~2.5 GB trên Windows** | Dùng lệnh cài bản CPU gọn nhẹ: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. |
| **Cổng `8501` đang bị chiếm dụng** | Chạy trên cổng khác: `python -m streamlit run app.py --server.port 8502`. |
| **Lỗi kết nối MongoDB Atlas trên mạng Wi-Fi trường học** | Firewall chặn cổng `27017`. Chỉ cần xóa trống `MONGODB_URI` trong `.env` — app tự động dùng Local JSON mượt mà 100%. |

---

## 📚 Tài liệu Tham khảo Chính
1. Moura, J. (2024). *CrewAI: Role-Playing Autonomous AI Agents*. [github.com/crewAIInc/crewAI](https://github.com/crewAIInc/crewAI)
2. Liu, Y., et al. (2024). *Autonomous HR Agent: AI-Powered Recruitment Pipeline*.
3. Brown, T., et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS 33, 1877–1901.
4. Docling Project (2024). *Docling: Document Conversion for Generative AI*. [github.com/docling-project/docling](https://github.com/docling-project/docling)
5. Wang, W., et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. NeurIPS 33.
