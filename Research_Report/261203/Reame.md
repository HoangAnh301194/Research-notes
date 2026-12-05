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

- [Danh sách keyframe (CSV: chỉ số mẫu, subject, nhãn thật, nhãn dự đoán, confidence và tên ảnh)](../261028/egoevResult/test_eval/keyframes_manifest.csv)

- [correct keyframe](../261028/egoevResult/test_eval/keyframes_correct)

- [error keyframe](../261028/egoevResult/test_eval/keyframes_error)

### 3. Chỉnh sửa các figure của bài báo

Đã bỏ viền nét đứt của các khung nhóm trong bản Draw.io Fig. 1 và Fig. 2, giữ màu nền và luồng mũi tên. Các file PDF và ảnh minh họa cần xuất lại từ bản Draw.io mới.

#### a. Fig. 1 - Overall Framework

Sơ đồ hiện có gồm fine-tuning, isolated recognition và continuous recognition offline; cùng 1 pipeline sẽ có một trường màu. 

[Fig1.pdf](../IEEE_Access/Figures/Fig1.pdf) · [Fig1.drawio](../IEEE_Access/Figures/Fig1.drawio)

![alt text](image.png)

#### b. Fig. 2 - VideoMamba-Tiny Architecture

[Fig2.pdf đã sửa](../IEEE_Access/Figures/Fig2.pdf) · [Fig2.drawio](../IEEE_Access/Figures/Fig2.drawio)

![alt text](image-1.png)

- Khối mô tả chi tiết bên dưới cùng màu với khối đại diện trên pipeline ở bên trên 
- Mũi tên mô tả hướng forward và backward token class scan làm mờ đi . 

### 4. Tiến độ viết Proposed Method 

**[Xem bản PDF bài báo IEEE Access](../IEEE_Access/main.pdf)**

**[Xem và chỉnh sửa bản thảo trên Overleaf](https://www.overleaf.com/project/6b142486ea16da35e3b56ef4/share#b0c4f6dad6d316598afa00c6a9bde6b9ddaec4d8187a4a5c)**

Hiện tại qua quá trình trao đổi, phản biện với chat gpt , gemini , claude thì em có list ra một số các câu hỏi để khi viết sẽ trình bày rõ trong quá trình viết proposed method nhưu sau ạ : 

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

Em xin phép nhận thêm ý kiến từ Thầy phần Proposed Method theo hướng trả lời các câu hỏi trên như vậy đã ổn chưa ạ? Thầy có góp ý em nên bỏ bớt hoặc bổ sung nội dung nào không ạ? Em cần chuẩn bị thêm các hình ảnh mô tả phương pháp, khái niệm nào không ạ ? 

## B. Công việc tiếp theo

- Tiếp tục viết tiếp proposed method 
- Tìm tài liệu tham khảo dẫn chứng cho các công thức , phương pháp sử dụng 