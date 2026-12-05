# Báo cáo nghiên cứu ngày 03/12/2026

## A. Công việc đã làm

### 1. Thực nghiệm và chuẩn bị bài báo

- Chạy test checkpoint Egoev dataset.
- Xuất keyframe.
- Chỉnh sửa lại các sơ đồ.
- Viết lại nội dung Proposed Method.

### 2. Tiến độ viết Proposed Method (cập nhật ngày 05/12/2026)

Hiện tại em đang viết Section III - Proposed Method theo định dạng IEEE Access. Hướng nghiên cứu là đánh giá khả năng sử dụng VideoMamba-Tiny cho nhận dạng cử chỉ tay liên tục với mô hình có quy mô tham số nhỏ. Em sử dụng chung một checkpoint đã fine-tune trên từng dataset cho hai giao thức Isolated Recognition và Continuous Recognition, không huấn luyện thêm mạng phân đoạn thời gian. Phần VideoMamba là kiến trúc kế thừa; trọng tâm bài báo là thiết kế quy trình nhận dạng liên tục và đánh giá thực nghiệm.

Để làm rõ cơ sở lựa chọn phương pháp, em đặt ra 13 câu hỏi và xây dựng hướng trả lời tương ứng như sau.

#### 1. Problem Formulation and Overall Framework

##### Q1. Bài toán nghiên cứu là gì? Isolated và Continuous Recognition khác nhau như thế nào?

Định nghĩa video đầu vào, tập lớp Gesture/No Gesture, clip có ranh giới cho trước, chuỗi nhãn theo frame và tập segment dự đoán. Làm rõ hai giao thức sử dụng chung checkpoint trên mỗi dataset. Trình bày sơ đồ tổng quan Fig. 1.

**Tiến độ:** Đã viết.

##### Q2. Tại sao sử dụng clip classification kết hợp probability aggregation thay vì mạng temporal segmentation end-to-end?

Tách phân loại và xác định ranh giới; tái sử dụng classifier, không thêm tham số học được ở khâu tổng hợp. Điều chỉnh phạm vi quan sát và mật độ dự đoán thông qua window length, sampling và stride. Nêu hạn chế khi window chứa nhiều cử chỉ hoặc đi qua ranh giới.

**Tiến độ:** Đã viết.

#### 2. Lightweight Video State Space Backbone

##### Q3. Tại sao lựa chọn State Space Model thay vì CNN, LSTM hoặc Transformer?

Phân tích phụ thuộc thời gian, hướng và thứ tự chuyển động, tính dư thừa của video. Giải thích selective mechanism và so sánh độ phức tạp theo chiều dài chuỗi: selective scan O(n), global self-attention O(n²) khi cố định các chiều đặc trưng và trạng thái. Không mặc định SSM nhanh hoặc chính xác hơn.

**Tiến độ:** Đã viết.

##### Q4. Tại sao lựa chọn VideoMamba-Tiny thay vì Small hoặc Middle?

Trình bày quy mô mô hình, 24 blocks, embedding dimension 192 và khoảng 7 triệu tham số của Tiny. So sánh cấu hình danh nghĩa với các phiên bản lớn hơn, giải thích lựa chọn backbone nhỏ khi cần inference nhiều window. Đối chiếu số tham số chính xác với checkpoint và nguồn gốc kiến trúc.

**Tiến độ:** Đã viết bản thảo.

##### Q5. Selective State Space Mechanism hoạt động như thế nào?

Trình bày mô hình trạng thái liên tục, rời rạc hóa Zero-Order Hold, phương trình truy hồi, sự khác nhau giữa LTI SSM và Selective SSM. Giải thích B, C, Delta phụ thuộc đầu vào, A và D không phụ thuộc trực tiếp vào token. Phân biệt ZOH lý thuyết với phép tính input injection trong reference implementation; giải thích associative parallel scan.

**Tiến độ:** Đã viết.

##### Q6. VideoMamba mô hình hóa đặc trưng không gian và thời gian như thế nào?

Trình bày 3D patch embedding, kích thước tensor (3 × 16 × 224 × 224), 3136 patch tokens và CLS token, spatial/temporal positional embedding, thứ tự token, forward/backward selective scan, feature fusion, residual, RMSNorm và classification head. Đối chiếu Fig. 2 với mã nguồn.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

#### 3. Continuous Gesture Recognition

##### Q7. Tại sao sử dụng overlapping temporal windows?

Giải thích tác dụng của cửa sổ chồng lấn trong việc quan sát cử chỉ tại nhiều vị trí, giảm phụ thuộc vào một cửa sổ cắt qua ranh giới. Trình bày công thức start/end, overlap ratio và tail-aligned window; không khẳng định chồng lấn luôn cải thiện độ chính xác.

**Tiến độ:** Có bản thảo, cần bổ sung lập luận.

##### Q8. Tại sao sử dụng fixed-stride temporal sampling?

Phân biệt window length L, số frame đầu vào T, window stride S và sampling stride q = L/T. Trình bày cách lấy mẫu cố định 16 frame; IPN-Hand L=64, S=16, q=4; CTPGesture v1 L=32, S=8, q=2. Phân tích đánh đổi giữa phạm vi quan sát và mất thông tin chuyển động nhanh.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q9. Tại sao tổng hợp xác suất thay vì majority voting trên nhãn?

Chiếu vector xác suất của từng window về timeline, lấy trung bình tại mỗi frame rồi argmax. Giải thích việc giữ thông tin điểm số của nhiều lớp thay vì chỉ giữ nhãn top-1; minh họa bằng ví dụ số. Không giả định xác suất đã được calibration.

**Tiến độ:** Có công thức, cần bổ sung lập luận.

##### Q10. Tại sao sử dụng uniform weighting?

Giải thích trung bình đều là baseline đơn giản, không thêm tham số học được. Phân tích hạn chế ở biên cửa sổ, đề xuất Gaussian weighting hoặc confidence weighting để khảo sát nếu có thí nghiệm; chưa xem các phương án đó là thành phần đã triển khai.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q11. Xác định ranh giới cử chỉ từ frame-level prediction như thế nào?

Trình bày argmax, phát hiện điểm chuyển nhãn, gom các frame liên tiếp cùng lớp và loại No Gesture. Xem xét video ngắn, phần cuối video, phân mảnh và hai cử chỉ cùng lớp liền nhau. Mô tả smoothing, merging, minimum duration là tùy chọn; RAW là baseline chính. Đối chiếu Fig. 3.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

#### 4. Scope and Computational Considerations

##### Q12. Độ phức tạp tính toán của toàn bộ framework là bao nhiêu?

Tính số window K = 1 nếu N ≤ L, ngược lại K = 1 + ceil((N−L)/S). Phân tích tổng chi phí backbone K × F_clip, aggregation O(KLC), argmax O(NC) và segment extraction O(N). Phân biệt chi phí lý thuyết, số tham số, FLOPs và latency thực tế.

**Tiến độ:** Có bản thảo, cần bổ sung dẫn xuất.

##### Q13. Phương pháp hiện tại là offline hay online?

Giải thích dự đoán của một frame có thể phụ thuộc vào các frame phía sau do tổng hợp window. Xác định giao thức hiện tại là offline; bidirectional scan trong clip đã quan sát không tự nó loại trừ online inference. Causal buffer và adaptive inference chỉ là hướng phát triển nếu chưa triển khai.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

### 3. Công thức và hình minh họa

- Fig. 1: Tổng quan framework, fine-tuning, shared checkpoint và hai giao thức đánh giá.
- Fig. 2: Kiến trúc VideoMamba-Tiny, patch/token embedding, selective state space modeling và phân loại cử chỉ.
- Fig. 3: Overlapping windows, temporal sampling, probability aggregation, segment extraction và optional refinement.

Em đã lưu thêm các dẫn xuất toán học và ý tưởng hình minh họa cho Q1–Q5 trong comment của file LaTeX, gồm dẫn xuất ZOH, LTI recurrence/convolution, selective gating, parallel scan, so sánh model scale và cơ sở thiết kế framework. Các nội dung này sẽ được chọn lọc để bổ sung vào bản thảo sau khi đối chiếu tài liệu tham khảo.

Đã cập nhật bản thảo cho 5/13 câu hỏi (Q1–Q5). Q6–Q13 đã có nội dung nền trong Proposed Method nhưng chưa được hoàn thiện theo từng câu hỏi.

**Bản thảo:** [main.tex](../IEEE_Access/main.tex)  
**Các sơ đồ:** [Figures](../IEEE_Access/Figures)  
**Phiên bản Proposed Method sau Q5:** [commit 531d4e2](https://github.com/HoangAnh301194/Research-notes/commit/531d4e2d6e80d7d6dd67ade26b41f3629e054d71)

## B. Công việc tiếp theo

- Tiếp tục hoàn thiện nội dung Q6–Q13, kiểm tra công thức và thống nhất ký hiệu với mã nguồn.
- Tìm tài liệu tham khảo để minh chứng cho từng luận điểm, đặc biệt là các mục TODO REF-Q1 đến REF-Q5 trong LaTeX.
- Xác minh phiên bản selective scan sử dụng trong môi trường huấn luyện.
- Chọn lọc và chỉnh sửa hình minh họa, đối chiếu với kiến trúc và quy trình thực nghiệm.
- Hoàn thiện Proposed Method, biên dịch lại PDF và kiểm tra bố cục công thức, figure, citation.
- Sau khi hoàn thiện Proposed Method, viết chi tiết Experiments and Results; đánh giá độ chính xác, khả năng xác định ranh giới và hiệu quả tính toán dựa trên kết quả thực nghiệm.

## C. Khó khăn

- Chưa có đầy đủ tài liệu tham khảo để đối chiếu và minh chứng cho từng luận điểm về lựa chọn kiến trúc, cơ chế SSM và thiết kế nhận dạng liên tục.
- Cần thống nhất ký hiệu và công thức toán học với implementation thực tế, đặc biệt là sự khác biệt giữa rời rạc hóa ZOH lý thuyết và selective scan trong mã nguồn.
- Cần chọn lọc lượng nội dung toán học và hình minh họa phù hợp với phạm vi Proposed Method, tránh trình bày quá dài phần kiến trúc kế thừa.
- Cần phân định rõ nội dung phương pháp hiện tại, đóng góp thực nghiệm và các hướng phát triển chưa được triển khai, tránh đưa ra kết luận về độ chính xác hoặc hiệu quả tính toán khi chưa có đối chiếu thực nghiệm đầy đủ.
