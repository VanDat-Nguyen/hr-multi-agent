# 🤖 Hierarchical Multi-Agent cho Tự động hóa Quy trình Tuyển dụng (HR Automation)

Dự án môn **Học Sâu và Ứng Dụng (Deep Learning & Applications)** xây dựng hệ thống tuyển dụng tự động đầu-cuối (**End-to-End Recruitment Pipeline**) sử dụng kiến trúc **CrewAI Hierarchical Multi-Agent**, mô hình **Qwen2.5-7B**, **HR Policy RAG**, **Docling PDF Parser** và **MongoDB Shared State**.

---

## 📂 Cấu trúc Thư mục Dự án

```text
hr-multi-agent/
├── app.py                                      # Giao diện Web App Demo (Streamlit - 5 Tabs)
├── data/
│   ├── generate_dataset.py                     # Script sinh 50 JD, 500 CV & 10 file PDF mẫu
│   ├── company_policies/
│   │   └── hr_policy_and_bias_guidelines.md    # Tài liệu Quy định HR & Chống thiên vị cho RAG
│   ├── jds/software_jds_50.json                # 50 JD phần mềm thực tế
│   ├── cvs/technical_cvs_500.json              # 500 CV kỹ thuật kèm nhãn HR Ground-Truth
│   ├── sample_pdfs/CV-0001.pdf..CV-0010.pdf    # 10 file CV định dạng PDF thực tế
│   └── results/benchmark_evaluation_report.json# Báo cáo kết quả thực nghiệm đầy đủ
├── src/
│   ├── agents/crew_pipeline.py                 # CrewAI Hierarchical: Manager -> [JD_Analyzer, 3x CV_Screener, Interviewer, Ranker]
│   ├── database/mongo_state.py                 # MongoDB Shared State (pymongo + Local Document Store)
│   ├── parsers/cv_docling_parser.py            # Docling / pypdf CV Parser & Bộ ẩn danh PII
│   ├── rag/policy_rag.py                       # Hybrid BM25 + TF-IDF HR Policy RAG
│   └── evaluation/evaluate_pipeline.py         # Script đánh giá Precision, Judge, Spearman, Bias Audit
├── docs/
│   ├── Bao_Cao_Do_An.md                        # Toàn văn Báo cáo Đồ án (5 Chương)
│   └── Slide_Thuyet_Trinh.md                   # Nội dung 15 Slide thuyết trình + Q&A phản biện
└── tests/
    └── test_pipeline.py                        # Bộ kiểm thử tự động (Unit & Integration Tests)
```

---

## 🚀 Hướng dẫn Chạy Nhanh (Trên Laptop HP i5-8250U của bạn)

Mở Terminal tại thư mục `/home/john/.gemini/antigravity/scratch/hr-multi-agent` và chạy:

### 1. Chạy Kiểm định Thực nghiệm trên 50 JD & 500 CV
```bash
/home/john/miniforge3/bin/python3 src/evaluation/evaluate_pipeline.py
```

### 2. Chạy Kiểm thử Tự động (Unit Tests)
```bash
/home/john/miniforge3/bin/python3 tests/test_pipeline.py
```

### 3. Khởi chạy Giao diện Web App Demo (Streamlit)
```bash
/home/john/miniforge3/bin/streamlit run app.py
```
Sau khi chạy lệnh trên, trình duyệt sẽ tự động mở tại địa chỉ `http://localhost:8501`.
