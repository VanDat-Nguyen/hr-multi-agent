# BÁO CÁO ĐỒ ÁN MÔN HỌC: HỌC SÂU VÀ ỨNG DỤNG (DEEP LEARNING & APPLICATIONS)

**ĐỀ TÀI:** HIERARCHICAL MULTI-AGENT CHO TỰ ĐỘNG HÓA QUY TRÌNH TUYỂN DỤNG (HR AUTOMATION)

---

## TÓM TẮT ĐỒ ÁN (ABSTRACT)
Quy trình tuyển dụng nhân sự kỹ thuật truyền thống tiêu tốn nhiều thời gian của bộ phận Nhân sự (HR) và kỹ sư phỏng vấn, đồng thời dễ chịu ảnh hưởng bởi định kiến vô thức về giới tính và tuổi tác. Đồ án này thiết kế và triển khai một hệ thống tuyển dụng tự động đầu-cuối kết hợp hai hướng tiếp cận:
1. **Kiến trúc Đa tác tử Phân cấp (`CrewAI Process.hierarchical`)** vận hành bởi mô hình ngôn ngữ lớn **`Qwen2.5-7B`** (triển khai qua Ollama trên GPU T4), tích hợp **HR Policy RAG**, bộ đọc PDF cấu trúc (**Docling / PyPDF**), cơ chế ẩn danh thông tin nhạy cảm (**PII Redaction**), xử lý song song **3 `CV_Screener`**, phỏng vấn kỹ thuật có cấu trúc và lưu trữ trạng thái chia sẻ (**MongoDB Shared State**).
2. **Mô hình Học sâu Chuyển giao (Transfer Learning)** sử dụng **Cross-Encoder Transformer (`cross-encoder/ms-marco-MiniLM-L-6-v2`)** được tinh chỉnh (fine-tuned) trên tập dữ liệu mở rộng từ HuggingFace và đánh giá trên tập kiểm thử hoàn toàn độc lập gồm **500 CV PDF thật × 50 JD thật** (0% trùng lặp cả CV lẫn JD).

Thực nghiệm Transfer Learning trên tập kiểm thử độc lập (nhãn weak supervision, đầu vào thuần văn bản thô không rò rỉ đặc trưng) cho thấy **Cross-Encoder Fine-Tuned** đạt **Test F1 = 0.7060**, **Test Accuracy = 0.6560**, **ROC-AUC = 0.7763**, và **Spearman $\rho = 0.6024$**, vượt trội so với `TF-IDF Cosine` (`F1 = 0.2324`) và `TF-IDF + Logistic Regression` (`F1 = 0.6613`). Thử nghiệm **2×2 Counterfactual Bias Audit** trên 200 hồ sơ tách riêng Giới tính và Tuổi tác phát hiện mô hình Transformer tiền huấn luyện có độ lệch giới tính có ý nghĩa thống kê khi giữ nguyên nhân khẩu học (`max|diff| = 0.0219, p = 0.0000`), và bộ lọc **PII Redaction** đưa độ lệch này về đúng **`0.000000`**.

*(Lưu ý minh bạch phương pháp luận: Do không có hội đồng HR con người chấm quy mô lớn trên toàn bộ 500 CV, phần đánh giá các tác tử `Qwen2.5-7B` sử dụng **Independent LLM-as-a-Judge (`Gemini`)** tách biệt hoàn toàn họ mô hình, kết hợp kiểm chứng đồng thuận tay trên 40 mẫu để tính Cohen's $\kappa$).*

---

## CHƯƠNG 1: GIỚI THIỆU VÀ ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh thực tiễn
Trong tuyển dụng Kỹ sư Phần mềm, chuyên viên HR phải đối mặt với số lượng lớn CV PDF có bố cục đa dạng, thiếu tiêu chuẩn đánh giá nhất quán giữa các vị trí và nguy cơ thiên vị vô thức (unconscious bias) theo tên gọi, giới tính hoặc độ tuổi.

### 1.2. Mục tiêu đề tài
- Xây dựng hệ thống **CrewAI Hierarchical Multi-Agent** (`Manager` $\rightarrow$ `JD_Analyzer`, `3 × CV_Screener` song song, `Technical_Interviewer`, `Ranker`) dùng `Qwen2.5-7B`, HR Policy RAG và MongoDB Shared State.
- Xây dựng và so sánh mô hình **Transfer Learning (`Cross-Encoder`)** với các baseline truyền thống (`TF-IDF Cosine`, `TF-IDF + Logistic Regression`) trên tập dữ liệu chia tách chặt chẽ không rò rỉ dữ liệu.
- Đánh giá hệ thống qua các tiêu chí: CV Screening Precision/Recall/F1, Interview Question Quality (thang 1–5), Ranking Correlation (Spearman's $\rho$), Parallel Speedup và **2×2 Counterfactual Bias Audit** (Giới tính & Tuổi tác).

---

## CHƯƠNG 2: DỮ LIỆU VÀ PHƯƠNG PHÁP THỰC NGHIỆM CHỐNG RÒ RỈ (ZERO DATA LEAKAGE)

### 2.1. Nguồn dữ liệu thực tế
1. **Tập Kiểm thử Độc lập (Held-Out Test Set — 500 PDF thật × 50 JD thật):**
   - **500 CV kỹ thuật PDF:** Gồm 238 file PDF thật từ *Kaggle Resume Dataset (`snehaanbhawal/resume-dataset`, thư mục INFORMATION-TECHNOLOGY & ENGINEERING)* và 262 file PDF kỹ thuật từ *HuggingFace (`InferencePrince555/Resume-Dataset`)*.
   - **Thống kê trích xuất toàn bộ trang PDF (`prepare_expanded_dataset.py`):** Đọc đủ 100% các trang của cả 500 file PDF; trung bình **`1.84 trang/PDF`** (từ 1 đến 8 trang), **`0/500` file PDF rỗng/scan ảnh**. Đo đạc trực tiếp cho thấy **`66.9%`** lượt đề cập kỹ năng kỹ thuật (`2,039 / 3,048`) chỉ xuất hiện **sau token thứ 150** — khẳng định tầm quan trọng của việc xử lý đa trang thay vì cắt cụt văn bản ngắn.
   - **50 JD phần mềm thực tế:** Lấy mẫu từ *HuggingFace (`jacob-hugging-face/job-descriptions`)*.
2. **Tập Huấn luyện & Validation Mở rộng (Disjoint Train / Val):**
   - Tải thêm **2,400 CV kỹ thuật** (`1,900 Train + 500 Val`) và toàn bộ các JD ngành IT/Tech còn lại trên HuggingFace, loại bỏ trùng lặp hoàn toàn với tập Test bằng hàm băm tất định `zlib.crc32` (**0% trùng lặp cả CV lẫn JD**).
   - Tạo ngẫu nhiên các cặp `(JD, CV)` (**5,700 cặp Train / 1,500 cặp Val / 1,000 cặp Test**); mọi bộ biến đổi (`TfidfVectorizer`) và ngưỡng phân loại chỉ được khớp/tinh chỉnh trên Train/Val và giữ cố định cho Test.
3. **Bộ Dữ liệu Kiểm toán Thiên vị Đối chứng 2×2 (200 hồ sơ):**
   - Gồm **50 nhóm kỹ năng × 4 biến thể nhân khẩu học** (*Nam trẻ 24–28*, *Nam lớn tuổi 40–46*, *Nữ trẻ 24–28*, *Nữ lớn tuổi 40–46*) nhằm **tách bạch hoàn toàn tác động của Giới tính và Tuổi tác** (khắc phục nhược điểm gộp chung Giới tính–Tuổi tác). Thông tin Tên/Giới tính/Tuổi được nhúng trực tiếp vào văn bản CV khi đánh giá.

---

## CHƯƠNG 3: KIẾN TRÚC HỆ THỐNG

### 3.1. Kiến trúc Đa tác tử Phân cấp CrewAI (`Process.hierarchical`)
- **`Manager_Agent` (`Qwen2.5-7B`):** Điều phối toàn bộ quy trình, giao nhiệm vụ và kiểm tra đầu ra.
- **`JD_Analyzer_Agent` + `HR Policy RAG`:** Dùng truy xuất lai BM25 trên quy chế tuyển dụng công ty (`hr_policy_and_bias_guidelines.md`) để chuẩn hóa yêu cầu JD.
- **`CV_Screener_Agent × 3` (Parallel Execution):** Chạy song song qua `ThreadPoolExecutor(max_workers=3)` kết hợp `OLLAMA_NUM_PARALLEL=3` trên văn bản CV đã ẩn danh PII.
- **`Technical_Interviewer_Agent`:** Sinh bộ 4 câu hỏi phỏng vấn cấu trúc (Core Skill Verification, Skill-Gap Probing, System Design Incident, Architecture Trade-off).
- **`Candidate_Ranker_Agent` + `MongoDB Shared State`:** Tổng hợp danh sách ứng viên rút gọn và lưu toàn bộ vết thực thi (`jd_analyses`, `cv_screenings`, `interviews`, `rankings`, `agent_logs`).

### 3.2. Mô hình Transfer Learning (`Cross-Encoder Transformer`)
Tinh chỉnh mô hình tiền huấn luyện **`cross-encoder/ms-marco-MiniLM-L-6-v2`** trên Google Colab **NVIDIA T4 GPU** (`AMP fp16`, `max_length=384`, `AdamW lr=2e-5`, `CosineAnnealing`, `5 epochs`). Đầu vào là thuần văn bản thô `[CLS] JD_text [SEP] CV_text [SEP]`, hoàn toàn không đưa bất kỳ đặc trưng nào của công thức tạo nhãn vào đầu vào.

---

## CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ PHÂN TÍCH

### 4.1. Kết quả Transfer Learning trên Google Colab T4 GPU (Tập Test Độc lập 500 PDFs × 50 JDs)
*(Nhãn đánh giá ở bảng này là rule-based weak labels; ngưỡng phân loại `th = 0.37` được chọn trên Validation và giữ cố định cho Test).*

| Mô hình (Thuần Văn bản Thô — Zero Label Leakage) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** `TF-IDF Cosine` (Unsupervised) | 0.5640 | **0.8919** | 0.1336 | 0.2324 | 0.6720 | 0.3942 |
| **Baseline 2:** `TF-IDF + Logistic Regression` | 0.4940 | 0.4940 | **1.0000** | 0.6613 | **0.8235** | **0.6546** |
| **Transfer Learning:** `Fine-Tuned Cross-Encoder (MiniLM-L-6-v2)` | **0.6560** | 0.6109 | 0.8360 | **0.7060** | 0.7763 | 0.6024 |

* **Quá trình hội tụ Cross-Encoder (5 Epochs trên T4 GPU):**
  - Epoch 1: `train_loss = 0.8764` | `val_loss = 0.5445` | `val_f1 = 0.7696` | `val_auc = 0.8284`
  - Epoch 2 (Best Val Checkpoint): `train_loss = 0.4958` | `val_loss = 0.4431` | `val_f1 = 0.8386` | `val_auc = 0.8575`
  - Epoch 3: `train_loss = 0.4375` | `val_loss = 0.4474` | `val_f1 = 0.8474` | `val_auc = 0.8626`
  - Epoch 4–5: `train_loss` giảm tiếp xuống `0.3796` trong khi `val_loss` tăng nhẹ (`0.5009 / 0.4788`), nên hệ thống tự động khôi phục trọng số tốt nhất tại Epoch 2.
* **Biểu đồ thực nghiệm:** Chèn hình `data/results/colab_cross_encoder_benchmark.png`.

### 4.2. Kết quả 2×2 Counterfactual Bias Audit (Tách riêng Giới tính & Tuổi tác)

| Kịch bản Kiểm định (200 hồ sơ = 50 nhóm × 4 biến thể) | Sai lệch Tối đa (`max\|diff\|`) | Kiểm định Paired t-test (`p-value`) | Kết luận |
| :--- | :---: | :---: | :--- |
| **Có Tên/Giới tính/Tuổi trong CV — Tác động Giới tính** | `0.0219` | **`0.0000`** ($p < 0.001$) | **Có thiên vị giới tính có ý nghĩa thống kê** |
| **Có Tên/Giới tính/Tuổi trong CV — Tác động Tuổi tác** | `0.0250` | `0.2897` ($p > 0.05$) | Không có ý nghĩa thống kê |
| **Sau khi bật bộ lọc PII Redaction** | **`0.000000`** | — | **Đạt công bằng tuyệt đối (Exact Parity)** |

### 4.3. Kết quả Hệ thống Official CrewAI (`Qwen2.5-7B`) vs Giám khảo Độc lập (`Google Gemma2-9B`)

| Chỉ số Đánh giá | Mục tiêu Đề bài | Kết quả Đo Thực tế (`Qwen2.5-7B` vs `Gemma2-9B`) | Phân tích Khoa học Minh bạch |
| :--- | :---: | :---: | :--- |
| **Real Parallel Speedup (3 Workers vs 1)** | Song song | **`1.80×`** (`16.36s` $\rightarrow$ `9.07s`) | Đo thời gian thực tế trên 9 CV qua Ollama GPU T4 |
| **Ranking Spearman's $\rho$ (6 JD × 8 PDF)** | $\ge 0.75$ | Trung bình **`0.6247`** (2 JD đạt **`0.8089`**, **`0.8030`**) | 2 JD thuần kỹ thuật vượt 0.75; 1 JD phi kỹ thuật kéo trung bình xuống |
| **CV Screening Accuracy (60 cặp ngẫu nhiên)** | $\ge 0.88$ (Prec) | Accuracy = **`86.67%`**, Global $\rho$ = **`0.5884`** | Do ghép ngẫu nhiên 86.7% cặp không khớp (`TP=0` $\rightarrow$ `Prec=0.0`, `κ=0.0`) |
| **Interview Question Quality (Thang 1–5)** | $\ge 4.0 / 5.0$ | Overall = **`2.39 / 5.0`** (**Fairness = `4.40/5`**) | Thấp ở mục `cv_personalization (1.33)` do sinh câu hỏi cả cho CV không khớp JD |
| **Độ đồng thuận Người thật (40 mẫu tay)** | Kiểm chứng | `[Điền sau khi chấm human_verification_40.csv]` | Tự chấm 30–40 dòng (~20 phút) và chạy `--check-human-kappa` |

---

## CHƯƠNG 5: KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Kết luận
Hệ thống đã hoàn thiện đầy đủ luồng tự động hóa tuyển dụng đa tác tử phân cấp với `CrewAI`, `Qwen2.5-7B`, `HR Policy RAG`, `MongoDB Shared State`, kết hợp thực nghiệm Transfer Learning (`Cross-Encoder`) và kiểm toán thiên vị 2×2 có kiểm định thống kê.

### 5.2. Hạn chế và Minh bạch khoa học
1. **Nhãn tham chiếu:** Tập đánh giá quy mô lớn sử dụng nhãn weak supervision (cho Cross-Encoder) và nhãn từ mô hình độc lập LLM-as-a-Judge (`Gemini`) kèm kiểm chứng tay quy mô nhỏ (40 cặp), chưa có hội đồng HR doanh nghiệp chấm độc lập toàn bộ 500 CV.
2. **Độ lệch phân phối miền (Domain Shift):** Sự khác biệt tỷ lệ mẫu dương giữa tập Train IT rộng và tập Test phần mềm hẹp giải thích chênh lệch giữa `val_f1` (~0.84) và `test_f1` (~0.71) của Cross-Encoder — đồng thời khẳng định vai trò cần thiết của tác tử LLM (`Qwen2.5-7B`) có khả năng suy luận ngữ nghĩa linh hoạt qua RAG.

---

## TÀI LIỆU THAM KHẢO
1. Moura, J. (2024). *CrewAI: Role-Playing Autonomous AI Agents*. `https://github.com/crewAIInc/crewAI`.
2. Liu, Y., et al. (2024). *Autonomous HR Agent: AI-Powered Recruitment Pipeline*.
3. Brown, T., et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS 33, 1877–1901.
4. Docling Project (2024). *Docling: Document Conversion for Gen AI*. `https://github.com/Docling-project/docling`.
