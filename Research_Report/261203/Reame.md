# Báo cáo nghiên cứu ngày 03/12/2026

## A. Công việc đã làm 
- Chạy test checkpoint Egoev dataset 
- Xuất keyframe 
- Chỉnh sửa lại các sơ đồ 
- Viết lại nội dung Proposed method 

### 1. Test checkpoint EgoEvGesture

Em đã chạy đánh giá checkpoint VideoMamba-Tiny trên EgoEvGesture (Heterogeneous Cleaned Split v1), gồm 38 lớp. Checkpoint được chọn theo validation accuracy trong quá trình huấn luyện; file kết quả ghi checkpoint hoàn thành epoch 9.

#### a. Kết quả validation và test

- Best validation accuracy: **69,53%**.
- Tập test độc lập: 1.695 mẫu, gồm Subject 1, Subject 2 và Subject 9.
- Test Top-1 accuracy: **62,01%** (1051/1695 mẫu đúng).
- Test Top-3 accuracy: **83,42%**.
- Test Top-5 accuracy: **87,02%**.
- Balanced accuracy: 62,75%.
- Macro-F1: 61,27%.
- Weighted-F1: 61,16%.
- NLL loss: 2,5415; ECE (15 bins): 0,3191; Brier score: 0,6804.

Accuracy trên tập test thấp hơn best validation accuracy 7,52 điểm phần trăm. Kết quả validation là giá trị lưu trong checkpoint, không phải một lần chạy lại toàn bộ tập validation. Các chỉ số còn lại ở trên được tính trên test split, không gọi là validation.

#### b. Kết quả theo subject và lớp

- Subject 1: 674 mẫu, Top-1 69,14%, Macro-F1 67,57%.
- Subject 2: 597 mẫu, Top-1 48,91%, Macro-F1 44,24%.
- Subject 9: 424 mẫu, Top-1 69,10%, Macro-F1 63,77%.
- Các lớp có F1 thấp gồm class 37 (12,70%), class 8 (19,05%) và class 25 (29,41%). Class 2 đạt F1 93,18%.

Subject 2 thấp hơn hai subject còn lại khoảng 20 điểm phần trăm Top-1. Cần phân tích khác biệt dữ liệu giữa các subject và các cặp lớp dễ nhầm lẫn; chưa đủ căn cứ để kết luận nguyên nhân. ECE tương đối cao cho thấy cần thận trọng khi diễn giải confidence.

![Confusion matrix trên tập test EgoEvGesture](../261028/egoevResult/test_eval/confusion_matrix_test.png)

![F1 theo lớp trên tập test](../261028/egoevResult/test_eval/per_class_f1_test.png)

![Accuracy theo subject](../261028/egoevResult/test_eval/per_subject_accuracy_test.png)

Dữ liệu kết quả: [test_metrics_summary.json](../261028/egoevResult/test_eval/test_metrics_summary.json), [per_subject_metrics.csv](../261028/egoevResult/test_eval/per_subject_metrics.csv), [per_class_metrics.csv](../261028/egoevResult/test_eval/per_class_metrics.csv), [test_predictions.csv](../261028/egoevResult/test_eval/test_predictions.csv).

### 2. Xuất keyframe và phân tích lỗi

Em đã xuất 184 keyframe theo danh sách mẫu đã chọn (76 mẫu dự đoán đúng và 108 mẫu dự đoán sai) để phân tích định tính. Đây là số mẫu được chọn để minh họa, không phải tổng số dự đoán đúng/sai trên toàn bộ tập test. Có một file keyframe đúng đang có kích thước 0 byte, cần xuất lại trước khi đưa vào bài báo.

![Keyframe preview](../261028/egoevResult/test_eval/keyframes_preview.png)

[Danh sách keyframe (CSV: chỉ số mẫu, subject, nhãn thật, nhãn dự đoán, confidence và tên ảnh)](../261028/egoevResult/test_eval/keyframes_manifest.csv) · [Mẫu đúng](../261028/egoevResult/test_eval/keyframes_correct) · [Mẫu sai](../261028/egoevResult/test_eval/keyframes_error)

### 3. Chỉnh sửa các figure của bài báo

Phạm vi chỉnh sửa theo yêu cầu của thầy gồm Fig. 1 và Fig. 2. Dưới đây là nội dung hai sơ đồ hiện có trong bài báo.

#### a. Fig. 1 - Overall Framework

Sơ đồ hiện có gồm fine-tuning, isolated recognition và continuous recognition offline; thể hiện checkpoint dùng chung, đầu vào và đầu ra của hai giao thức. Liên quan Q1–Q2.

[Fig1.pdf](../IEEE_Access/Figures/Fig1.pdf) · [Fig1.drawio](../IEEE_Access/Figures/Fig1.drawio)

#### b. Fig. 2 - VideoMamba-Tiny Architecture

Bản đã sửa gồm hai panel: clip-to-class computation và spatial-first bidirectional spatio-temporal scan/B-Mamba block. Sơ đồ thể hiện 16 RGB frames, patch embedding, 3137 tokens, 24 encoder layers, CLS và classifier; panel (b) mô tả thứ tự token theo frame, forward/backward scan, flip, Conv1D + SiLU, SSM, gating, fusion và residual. Liên quan Q5–Q6. Cần đối chiếu chi tiết kiến trúc với implementation trước khi chốt nội dung.

[Fig2.pdf đã sửa](../IEEE_Access/Figures/Fig2.pdf) · [Fig2.drawio](../IEEE_Access/Figures/Fig2.drawio)

Bản thiết kế tổng hợp: [VideoMamba_Technical_Diagrams_v3.drawio](../IEEE_Access/Figures/VideoMamba_Technical_Diagrams_v3.drawio). Bản PDF bài báo đã được cập nhật trong [commit 99d4855](https://github.com/HoangAnh301194/Research-notes/commit/99d4855f4e845c4616f21766b649f6a4f5d1b446): [main.pdf](../IEEE_Access/main.pdf).

### 4. Tiến độ viết Proposed Method (cập nhật ngày 05/12/2026)

Em đặt ra 13 câu hỏi để xây dựng nội dung Proposed Method. Đã cập nhật bản thảo Q1–Q5, tiếp tục hoàn thiện Q6–Q13.

- Q1. Bài toán nghiên cứu là gì? Isolated và Continuous Recognition khác nhau như thế nào?
- Q2. Tại sao sử dụng clip classification kết hợp probability aggregation thay vì mạng temporal segmentation end-to-end?
- Q3. Tại sao lựa chọn State Space Model thay vì CNN, LSTM hoặc Transformer?
- Q4. Tại sao lựa chọn VideoMamba-Tiny thay vì Small hoặc Middle?
- Q5. Selective State Space Mechanism hoạt động như thế nào?
- Q6. VideoMamba mô hình hóa đặc trưng không gian và thời gian như thế nào?
- Q7. Tại sao sử dụng overlapping temporal windows?
- Q8. Tại sao sử dụng fixed-stride temporal sampling?
- Q9. Tại sao tổng hợp xác suất thay vì majority voting trên nhãn?
- Q10. Tại sao sử dụng uniform weighting?
- Q11. Xác định ranh giới cử chỉ từ frame-level prediction như thế nào?
- Q12. Độ phức tạp tính toán của toàn bộ framework là bao nhiêu?
- Q13. Phương pháp hiện tại là offline hay online?

[Bản thảo bài báo](../IEEE_Access/main.tex) · [PDF](../IEEE_Access/main.pdf)

## B. Công việc tiếp theo

- Tiếp tục hoàn thiện nội dung Q6–Q13, kiểm tra công thức và thống nhất ký hiệu với mã nguồn.
- Tìm tài liệu tham khảo để minh chứng cho từng luận điểm, đặc biệt là các mục TODO REF-Q1 đến REF-Q5 trong LaTeX.
- Xác minh phiên bản selective scan sử dụng trong môi trường huấn luyện.
- Rà soát Fig. 1 và Fig. 2 theo góp ý, đối chiếu kiến trúc với mã nguồn và xuất lại keyframe bị lỗi.
- Hoàn thiện Proposed Method, kiểm tra bản PDF đã cập nhật và biên dịch lại sau các chỉnh sửa tiếp theo.
- Sau khi hoàn thiện Proposed Method, viết chi tiết Experiments and Results; đánh giá độ chính xác, khả năng xác định ranh giới và hiệu quả tính toán dựa trên kết quả thực nghiệm.

## C. Khó khăn

- Kết quả EgoEvGesture trên tập test còn chênh lệch giữa các subject; cần phân tích nguyên nhân nhầm lớp, confidence và khác biệt dữ liệu.
- Chưa có đầy đủ tài liệu tham khảo để đối chiếu và minh chứng cho từng luận điểm về lựa chọn kiến trúc, cơ chế SSM và thiết kế nhận dạng liên tục.
- Cần thống nhất ký hiệu và công thức toán học với implementation thực tế, đặc biệt là sự khác biệt giữa rời rạc hóa ZOH lý thuyết và selective scan trong mã nguồn.
- Cần chọn lọc lượng nội dung toán học và hình minh họa phù hợp với phạm vi Proposed Method, tránh trình bày quá dài phần kiến trúc kế thừa.
- Cần phân định rõ nội dung phương pháp hiện tại, đóng góp thực nghiệm và các hướng phát triển chưa được triển khai, tránh đưa ra kết luận về độ chính xác hoặc hiệu quả tính toán khi chưa có đối chiếu thực nghiệm đầy đủ.
