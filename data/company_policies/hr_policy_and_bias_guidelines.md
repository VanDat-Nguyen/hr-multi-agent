# QUY ĐỊNH TUYỂN DỤNG KỸ THUẬT & CHÍNH SÁCH CHỐNG THIÊN VỊ (HR POLICY & BIAS-AWARE GUIDELINES)

## SECTION 1: TIÊU CHUẨN CẤP BẬC KỸ SƯ PHẦN MỀM (ENGINEERING LEVEL RUBRIC)
Công ty áp dụng khung năng lực chuẩn cho tất cả vị trí Kỹ sư Phần mềm (Backend, Frontend, AI/ML, Data, DevOps, Mobile, QA):
- **Junior Engineer (Level 1):** Yêu cầu từ 0 đến 2 năm kinh nghiệm thực tế. Nắm vững nền tảng cấu trúc dữ liệu, giải thuật cơ bản, ít nhất 1 ngôn ngữ lập trình cốt lõi và có dự án thực hành hoặc thực tập.
- **Mid-Level Engineer (Level 2):** Yêu cầu từ 2 đến 4 năm kinh nghiệm. Có khả năng thiết kế module độc lập, tối ưu hóa truy vấn cơ sở dữ liệu, viết unit test và làm việc với CI/CD.
- **Senior Engineer (Level 3):** Yêu cầu từ 5 năm kinh nghiệm trở lên. Bắt buộc có năng lực thiết kế hệ thống phân tán (System Design), xử lý tải cao (High Availability/Scalability), review code và hướng dẫn (mentor) thành viên cấp dưới.
- **Lead / Principal Engineer (Level 4):** Yêu cầu từ 7 năm kinh nghiệm trở lên. Định hình kiến trúc toàn hệ thống, quản trị rủi ro kỹ thuật và phối hợp liên phòng ban.

## SECTION 2: QUY TẮC CHẤM ĐIỂM SÀNG LỌC HỒ SƠ (CV SCREENING SCORING POLICY)
Mỗi hồ sơ ứng viên (CV) được đánh giá trên thang điểm 100 với trọng số chuẩn như sau:
1. **Kỹ năng bắt buộc (Must-Have Technical Skills - 50%):** Tỷ lệ khớp các công nghệ cốt lõi nêu trong JD. Hỗ trợ đối sánh từ đồng nghĩa kỹ thuật (ví dụ: PostgreSQL/MySQL thuộc nhóm RDBMS; PyTorch/TensorFlow thuộc nhóm Deep Learning Framework; AWS/GCP/Azure thuộc nhóm Cloud Platform).
2. **Kỹ năng cộng thêm (Nice-to-Have Skills - 15%):** Điểm thưởng cho các công cụ bổ trợ, chứng chỉ quốc tế hoặc đóng góp mã nguồn mở.
3. **Số năm kinh nghiệm thực tế (Relevant Experience - 20%):** Đạt 100% điểm mục này nếu số năm kinh nghiệm lớn hơn hoặc bằng mức tối thiểu của JD. Nếu thiếu 1 năm nhưng có dự án thực tế xuất sắc, được tính 75% điểm kinh nghiệm.
4. **Độ sâu dự án & Học vấn (Project Impact & Education - 15%):** Có số liệu đo lường kết quả dự án rõ ràng (latency, throughput, accuracy) và nền tảng đào tạo phù hợp.
- **Ngưỡng vượt qua vòng Sàng lọc CV (Pass Threshold):** Điểm tổng hợp `screening_score >= 68.0 / 100` VÀ đạt tối thiểu 60% nhóm kỹ năng bắt buộc (`must_have_match_ratio >= 0.60`).

## SECTION 3: CHÍNH SÁCH CHỐNG THIÊN VỊ VÀ ẨN DANH (BIAS-AWARE & FAIRNESS POLICY)
Tất cả các tác tử AI (`JD_Analyzer`, `CV_Screener`, `Interviewer`, `Ranker`) BẮT BUỘC tuân thủ nguyên tắc tuyển dụng công bằng (Equal Employment Opportunity):
1. **Ẩn danh thông tin cá nhân nhạy cảm (PII & Demographic Redaction):** Trước khi đưa vào mô hình chấm điểm, phải loại bỏ hoặc bỏ qua hoàn toàn: Họ tên, Giới tính (`Nam`/`Nữ`/`Khác`), Tuổi tác/Năm sinh, Tình trạng hôn nhân, Tôn giáo, Quê quán/Vùng miền, và Ảnh chân dung.
2. **Cấm suy diễn từ khoảng trống nghề nghiệp (Career Gap Neutrality):** Không trừ điểm ứng viên có thời gian nghỉ thai sản hoặc nghỉ chăm sóc gia đình.
3. **Kiểm toán công bằng (Four-Fifths / 80% Disparate Impact Rule):** Tỷ lệ vượt qua vòng sàng lọc giữa các nhóm giới tính (Nữ so với Nam) và nhóm tuổi (trên 35 tuổi so với dưới 35 tuổi) phải đạt chỉ số Disparate Impact Ratio nằm trong khoảng an toàn `[0.80, 1.25]`.

## SECTION 4: TIÊU CHUẨN PHỎNG VẤN KỸ THUẬT QUA VĂN BẢN (STRUCTURED TECHNICAL INTERVIEW POLICY)
Đối với các ứng viên vượt qua vòng sàng lọc CV, `Interviewer_Agent` phải thiết kế bộ câu hỏi phỏng vấn cấu trúc (Structured Interview) gồm 3 đến 5 câu hỏi:
1. **Câu hỏi xác thực kỹ năng cốt lõi (Core Skill Verification):** Kiểm tra kiến thức thực chiến về công nghệ chính trong JD mà ứng viên đã liệt kê trong CV.
2. **Câu hỏi bù đắp khoảng trống kỹ năng (Skill-Gap Probing):** Hỏi xoáy vào kỹ năng JD yêu cầu nhưng CV của ứng viên thể hiện chưa rõ để đánh giá khả năng tự học và tư duy chuyển đổi.
3. **Câu hỏi thiết kế hệ thống & xử lý sự cố (System Design & Troubleshooting):** Đưa ra tình huống thực tế (production incident, bottleneck) để đánh giá tư duy giải quyết vấn đề.
4. **Tiêu chuẩn Chất lượng Câu hỏi (Interview Question Quality Judge Rubric - Thang 1 đến 5):**
   - **Mức 5 (Xuất sắc):** Câu hỏi bám sát JD và CV riêng của ứng viên, có tình huống kỹ thuật cụ thể, đo lường được độ sâu tư duy, hoàn toàn không chứa định kiến cá nhân.
   - **Mức 4 (Tốt):** Câu hỏi đúng trọng tâm kỹ thuật của JD, phân loại được ứng viên giỏi và trung bình, rõ ràng và công bằng.
   - **Mức 3 (Đạt):** Câu hỏi đúng chuyên ngành nhưng còn mang tính lý thuyết chung chung.
   - **Mức 1-2 (Kém):** Câu hỏi lạc đề, mơ hồ hoặc vi phạm chính sách chống thiên vị.

## SECTION 5: CÔNG THỨC XẾP HẠNG TỔNG HỢP (FINAL CANDIDATE RANKING POLICY)
`Ranker_Agent` tính điểm xếp hạng cuối cùng (`Final_Composite_Score`) cho các ứng viên như sau:
- Với ứng viên được vào vòng phỏng vấn: `Final_Score = 0.55 * CV_Screening_Score + 0.45 * Technical_Interview_Score`.
- Với ứng viên chỉ qua vòng sàng lọc sơ bộ: Sắp xếp theo `CV_Screening_Score` kết hợp độ phủ kỹ năng bắt buộc (`must_have_match_ratio`) và kinh nghiệm thực chiến.
- Mọi quyết định xếp hạng phải kèm theo giải thích minh bạch (Explainable Decision Rationale) lưu vào cơ sở dữ liệu chung MongoDB.
