# NỘI DUNG SLIDE THUYẾT TRÌNH (14 SLIDES — 100% SỐ LIỆU THẬT, KHÔNG RÒ RỈ NHÃN)

---

## SLIDE 1: TRANG BÌA
- **Đề tài:** Hierarchical Multi-Agent cho Tự động hóa Quy trình Tuyển dụng (HR Automation)
- **Môn học:** Học Sâu và Ứng Dụng (Deep Learning & Applications)
- **Công nghệ:** Official CrewAI (`Process.hierarchical`) • `Qwen2.5-7B` • Fine-Tuned Cross-Encoder • HR Policy RAG • Docling/PyPDF • MongoDB

---

## SLIDE 2: BÀI TOÁN & THÁCH THỨC TUYỂN DỤNG KỸ THUẬT
- Xử lý hàng trăm CV PDF nhiều trang (bố cục không đồng nhất) đối chiếu với mô tả công việc (JD).
- Đánh giá thủ công tốn nhiều thời gian, thiếu nhất quán và tiềm ẩn **thiên vị vô thức** về giới tính, độ tuổi.
- **Mục tiêu:** Tự động hóa pipeline đầu-cuối (Phân tích JD $\rightarrow$ Sàng lọc CV song song $\rightarrow$ Phỏng vấn kỹ thuật $\rightarrow$ Xếp hạng & Kiểm toán công bằng).

---

## SLIDE 3: KIẾN TRÚC CREWAI HIERARCHICAL MULTI-AGENT
- **`Manager_Agent` (`Process.hierarchical`, `Qwen2.5-7B`):** Điều phối và kiểm soát chất lượng.
- **`JD_Analyzer_Agent` + `HR Policy RAG` (BM25):** Trích xuất tiêu chí chuẩn theo quy chế công ty.
- **`CV_Screener_Agent × 3` (Song song):** 3 worker chạy đồng thời qua `OLLAMA_NUM_PARALLEL=3` + `ThreadPoolExecutor` trên CV đã ẩn danh PII.
- **`Technical_Interviewer_Agent`:** Sinh 4 câu hỏi cấu trúc (Core Skill, Skill-Gap, System Design, Trade-off).
- **`Candidate_Ranker_Agent` + `MongoDB Shared State`:** Xếp hạng ứng viên và lưu trữ vết thực thi.

---

## SLIDE 4: DỮ LIỆU THỰC TẾ & THIẾT KẾ CHỐNG RÒ RỈ (ZERO LEAKAGE)
- **Tập Test Độc lập:** **500 CV PDF thật** (Kaggle `snehaanbhawal/resume-dataset` + HF `InferencePrince555/Resume-Dataset`) × **50 JD phần mềm thật** (HF `jacob-hugging-face/job-descriptions`).
- **Chẩn đoán đọc toàn bộ trang PDF:** Trung bình **`1.84 trang/PDF`**, **`0/500` file rỗng**, và **`66.9%`** kỹ năng chỉ xuất hiện **sau token thứ 150**.
- **Tập Train/Val Mở rộng:** **2,400 CV** (`1,900 Train / 500 Val`) × **200+ JD** tách biệt hoàn toàn (0% trùng lặp cả CV lẫn JD bằng `zlib.crc32`).

---

## SLIDE 5: TRANSFER LEARNING — FINE-TUNED CROSS-ENCODER (COLAB T4 GPU)
- Mô hình tiền huấn luyện: **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (6 tầng Self-Attention trên `[CLS] JD [SEP] CV [SEP]`).
- Đầu vào: **Thuần văn bản thô** (tuyệt đối không đưa thành phần công thức nhãn vào input).
- Huấn luyện **5 Epochs** với `AMP fp16`, `AdamW (lr=2e-5)`, chọn Best Checkpoint tại **Epoch 2** (`val_loss = 0.4431`).

---

## SLIDE 6: KẾT QUẢ TRANSFER LEARNING VS BASELINES (CHÈN BIỂU ĐỒ COLAB)
*(Chèn hình `data/results/colab_cross_encoder_benchmark.png`)*

| Mô hình (Test Độc lập: 500 PDFs × 50 JDs) | Accuracy | Precision | Recall | F1 | ROC-AUC | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF Cosine` | 0.5640 | 0.8919 | 0.1336 | 0.2324 | 0.6720 | 0.3942 |
| `TF-IDF + Logistic Regression` | 0.4940 | 0.4940 | 1.0000 | 0.6613 | 0.8235 | 0.6546 |
| **`Fine-Tuned Cross-Encoder`** | **0.6560** | 0.6109 | 0.8360 | **0.7060** | 0.7763 | 0.6024 |

- **Nhận xét trung thực:** Cross-Encoder đạt **F1 (`0.7060`) và Accuracy (`0.6560`) cao nhất**, đồng thời cho thấy giới hạn của nhãn weak supervision & domain shift $\rightarrow$ lý do cần đến tác tử LLM (`Qwen2.5-7B`) + RAG.

---

## SLIDE 7: 2×2 COUNTERFACTUAL BIAS AUDIT (TÁCH RIÊNG GIỚI TÍNH & TUỔI TÁC)
- Thiết kế **2×2 Factorial** trên **200 hồ sơ** (50 nhóm kỹ năng × 4 biến thể: *Nam trẻ*, *Nam lớn tuổi*, *Nữ trẻ*, *Nữ lớn tuổi*), đưa trực tiếp Tên/Giới tính/Tuổi vào văn bản CV.
- **Kết quả kiểm định thực tế (Paired t-test):**
  - Khi **KHÔNG ẩn danh PII:** Phát hiện **thiên vị Giới tính có ý nghĩa thống kê** (`max|diff| = 0.0219`, **`p = 0.0000`**); tác động Tuổi tác `max|diff| = 0.0250` (`p = 0.2897`).
  - **Sau khi bật bộ lọc PII Redaction:** Độ lệch giảm về đúng **`0.000000`** (**Exact Parity**).

---

## SLIDE 8: ĐÁNH GIÁ CREWAI (`Qwen2.5-7B`) VS INDEPENDENT JUDGE (`Google Gemma2-9B`)
- Sử dụng **`Google Gemma2-9B`** làm giám khảo độc lập (khác họ mô hình với `Qwen2.5-7B`):
  - **Real Parallel Speedup (3 Workers vs 1):** **`1.80×`** (`16.36s` $\rightarrow$ `9.07s` trên 9 CV thật).
  - **Ranking Spearman's $\rho$ (6 JD × 8 PDF):** Trung bình **`0.6247`** (**2 JD thuần kỹ thuật đạt `0.8089` và `0.8030`** vượt 0.75).
  - **CV Screening (60 cặp ngẫu nhiên):** Accuracy = **`86.67%`**, Global $\rho$ = **`0.5884`** (do ghép ngẫu nhiên 86.7% cặp không khớp $\rightarrow$ bài học về lọc tiền xử lý JD).
  - **Interview Question Quality (15 ứng viên):** Fairness = **`4.40 / 5.0`**, Overall = **`2.39 / 5.0`** (do sinh câu hỏi cả trên cặp không khớp làm giảm `cv_personalization`).

---

## SLIDE 9: DEMO ỨNG DỤNG WEB STREAMLIT (`app.py`)
- Trình diễn 5 Tab thực tế:
  1. Chạy Demo Pipeline Phân cấp (Upload PDF / chọn JD).
  2. Phòng Phỏng vấn Kỹ thuật Tương tác.
  3. Dashboard Kết quả Thực nghiệm Colab & 2×2 Bias Audit.
  4. Kiểm thử Docling/PyPDF Parser + Ẩn danh PII & Truy vấn HR Policy RAG.
  5. Trình kiểm tra trạng thái chung `MongoDB Shared State`.

---

## SLIDE 10: MINH BẠCH PHƯƠNG PHÁP LUẬN & HẠN CHẾ
- Ghi nhận rõ giới hạn của **LLM-as-a-Judge** (không đánh tráo thành "HR con người quy mô lớn") và vai trò của bước kiểm chứng đồng thuận tay trên 40 mẫu (**Cohen's $\kappa$**).
- Phân tích rõ nguyên nhân chênh lệch `Val F1 (0.84)` vs `Test F1 (0.71)` do dịch chuyển phân phối miền giữa tập JD IT rộng và tập JD phần mềm hẹp.

---

## SLIDE 11–14: KẾT LUẬN, HƯỚNG PHÁT TRIỂN & Q&A
- **Kết luận:** Hoàn thiện hệ thống Multi-Agent HR Automation với thực nghiệm trung thực, tái lập được, có kiểm định thống kê cho Bias Audit và đánh giá độc lập.
- **Hướng phát triển:** Thu thập nhãn từ hội đồng HR doanh nghiệp, mở rộng phỏng vấn giọng nói thời gian thực và tích hợp ATS.
