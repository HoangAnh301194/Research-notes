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

Em đã xuất 184 keyframe theo manifest, gồm 76 mẫu dự đoán đúng và 108 mẫu dự đoán sai được chọn để phân tích định tính. Đây là số mẫu được chọn để minh họa, không phải tổng số dự đoán đúng/sai trên toàn bộ tập test. Có một file keyframe đúng đang có kích thước 0 byte, cần xuất lại trước khi đưa vào bài báo.

[Keyframe preview](../261028/egoevResult/test_eval/keyframes_preview.png) · [Manifest](../261028/egoevResult/test_eval/keyframes_manifest.csv) · [Mẫu đúng](../261028/egoevResult/test_eval/keyframes_correct) · [Mẫu sai](../261028/egoevResult/test_eval/keyframes_error)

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

Hiện tại em đang viết Section III - Proposed Method theo định dạng IEEE Access. Hướng nghiên cứu là đánh giá khả năng sử dụng VideoMamba-Tiny cho nhận dạng cử chỉ tay liên tục với mô hình có quy mô tham số nhỏ. Em sử dụng chung một checkpoint đã fine-tune trên từng dataset cho hai giao thức Isolated Recognition và Continuous Recognition, không huấn luyện thêm mạng phân đoạn thời gian. Phần VideoMamba là kiến trúc kế thừa; trọng tâm bài báo là thiết kế quy trình nhận dạng liên tục và đánh giá thực nghiệm.

Để làm rõ cơ sở lựa chọn phương pháp, em đặt ra 13 câu hỏi. Với mỗi câu hỏi, em trình bày hướng trả lời, nội dung đã có hoặc mới bổ sung trong main.tex và hình minh họa dự kiến thiết kế. Phần cập nhật Q1–Q5 được đối chiếu với bản trước khi rà soát (commit d7a0b89); Q6–Q13 chưa được rà soát chi tiết theo từng câu hỏi. Nội dung đã viết được tóm tắt theo từng câu hỏi; bản đầy đủ và các công thức nằm trong main.tex. Các comment Research Notes không được tính là nội dung đã viết trong bản thảo chính.

#### 1. Problem Formulation and Overall Framework

##### Q1. Bài toán nghiên cứu là gì? Isolated và Continuous Recognition khác nhau như thế nào?

**Hướng trình bày:**

Định nghĩa video đầu vào, tập lớp Gesture/No Gesture, clip có ranh giới cho trước, chuỗi nhãn theo frame và tập segment dự đoán. Làm rõ hai giao thức sử dụng chung checkpoint trên mỗi dataset. Trình bày sơ đồ tổng quan Fig. 1.

**Nội dung đã viết trong bài báo:**

Đổi tên mục A thành Problem Formulation and Overall Framework. Bổ sung định nghĩa toán học riêng cho Isolated Recognition: đoạn video V[s:e], phép tiền xử lý P_iso, tensor clip và vector xác suất p = fθ(X). Làm rõ đầu ra của Continuous Recognition là chuỗi nhãn theo frame và tập segment có chỉ số đầu, cuối, lớp dự đoán; bổ sung điều kiện cùng checkpoint trên mỗi dataset. Các công thức biểu diễn video và segment đã có từ bản trước, nay được giải thích rõ hơn.

**Hình hiện có / đã chỉnh sửa:**

Fig. 1 hiện có: [PDF](../IEEE_Access/Figures/Fig1.pdf). Đã thể hiện hai giao thức dùng chung checkpoint; dự kiến bổ sung keyframe thật nếu cần.

**Hình minh họa dự kiến thiết kế:**

Hoàn thiện Fig. 1 với ba nhánh: fine-tuning, isolated inference trên clip đã cắt và continuous inference trên video chưa cắt. Dùng cùng một khối checkpoint cho hai nhánh đánh giá; minh họa đầu ra isolated là một nhãn, đầu ra continuous là timeline có ranh giới cử chỉ. Có thể dùng keyframe thật để thể hiện đoạn Gesture và No Gesture.

**Tiến độ:** Đã viết.

##### Q2. Tại sao sử dụng clip classification kết hợp probability aggregation thay vì mạng temporal segmentation end-to-end?

**Hướng trình bày:**

Tách phân loại và xác định ranh giới; tái sử dụng classifier, không thêm tham số học được ở khâu tổng hợp. Điều chỉnh phạm vi quan sát và mật độ dự đoán thông qua window length, sampling và stride. Nêu hạn chế khi window chứa nhiều cử chỉ hoặc đi qua ranh giới.

**Nội dung đã viết trong bài báo:**

Bổ sung hai đoạn giải thích cơ sở modular framework: tách classification và localization, giữ kích thước đầu vào cố định, phân biệt L, T, S, không thêm tham số học được ở aggregation và segmentation. Nêu ảnh hưởng của stride đến số lần gọi mô hình và hạn chế khi window chứa nhiều lớp. Các biểu thức P_framework = P_classifier và F_video = K × F_clip đã được lưu trong Research Notes để chọn lọc đưa vào bản chính.

**Hình hiện có:**

Fig. 1: [PDF](../IEEE_Access/Figures/Fig1.pdf).

**Hình minh họa dự kiến thiết kế:**

Thiết kế sơ đồ đối chiếu mạng temporal segmentation có khối học được riêng với pipeline clip classifier + aggregation không thêm tham số. Đánh dấu khối có/không có tham số học được; minh họa 16, 32, 64 frame được lấy mẫu thành cùng 16 frame. Tích hợp phần tổng quan vào Fig. 1; phần lấy mẫu được minh họa trong Fig. 3 hiện có.

**Tiến độ:** Đã viết.

#### 2. Lightweight Video State Space Backbone

##### Q3. Tại sao lựa chọn State Space Model thay vì CNN, LSTM hoặc Transformer?

**Hướng trình bày:**

Phân tích phụ thuộc thời gian, hướng và thứ tự chuyển động, tính dư thừa của video. Giải thích selective mechanism và so sánh độ phức tạp theo chiều dài chuỗi: selective scan O(n), global self-attention O(n²) khi cố định các chiều đặc trưng và trạng thái. Không mặc định SSM nhanh hoặc chính xác hơn.

**Nội dung đã viết trong bài báo:**

Đổi tên mục B thành Lightweight Video State Space Backbone. Bổ sung hai đoạn về phụ thuộc thời gian, hướng/thứ tự chuyển động, dư thừa video, cơ chế chọn lọc thông tin qua latent state và độ phức tạp tuyến tính của selective scan. Bổ sung citation Mamba và VideoMamba đã có trong bibliography; rút gọn đoạn complexity cũ. Research Notes có phép tính 3137 token, n² = 9.840.769 cặp score cho global attention và so sánh với O(n) khi cố định các chiều khác.

**Hình minh họa dự kiến thiết kế:**

Dùng chuỗi keyframe của hai cử chỉ có tư thế tương tự nhưng hướng chuyển động trái ngược; vẽ sơ đồ tương tác toàn cặp token của global attention đối chiếu với truyền trạng thái trong SSM. Có thể vẽ đồ thị lý thuyết n và n² theo độ dài chuỗi, ghi rõ không phải FLOPs hoặc latency đo được. Chọn hình phù hợp để ghép vào Fig. 2 hoặc một figure phân tích riêng.

**Tiến độ:** Đã viết.

##### Q4. Tại sao lựa chọn VideoMamba-Tiny thay vì Small hoặc Middle?

**Hướng trình bày:**

Trình bày quy mô mô hình, 24 blocks, embedding dimension 192 và khoảng 7 triệu tham số của Tiny. So sánh cấu hình danh nghĩa với các phiên bản lớn hơn, giải thích lựa chọn backbone nhỏ khi cần inference nhiều window. Đối chiếu số tham số chính xác với checkpoint và nguồn gốc kiến trúc.

**Nội dung đã viết trong bài báo:**

Bổ sung hai đoạn tạm thời giải thích lựa chọn Tiny: 24 bidirectional blocks, embedding dimension 192, khoảng 7M tham số và nhu cầu inference lặp lại trên nhiều window. Research Notes lưu cấu hình danh nghĩa Tiny/Small/Middle, công thức dung lượng trọng số P × b/8 và ví dụ chi phí phép chiếu d². Số tham số của các phiên bản lớn và checkpoint theo dataset cần đối chiếu lại trước khi công bố.

**Hình minh họa dự kiến thiết kế:**

Dự kiến vẽ biểu đồ số tham số danh nghĩa Tiny/Small/Middle sau khi xác minh nguồn; sơ đồ ba tensor cùng 3137 token nhưng chiều embedding 192/384/576, chú thích số tầng tương ứng. Có thể đặt biểu đồ so sánh quy mô ở phần Experiments nếu cần; chưa khẳng định tốc độ hoặc độ chính xác của các model chưa benchmark.

**Tiến độ:** Đã viết bản thảo.

##### Q5. Selective State Space Mechanism hoạt động như thế nào?

**Hướng trình bày:**

Trình bày mô hình trạng thái liên tục, rời rạc hóa Zero-Order Hold, phương trình truy hồi, sự khác nhau giữa LTI SSM và Selective SSM. Giải thích B, C, Delta phụ thuộc đầu vào, A và D không phụ thuộc trực tiếp vào token. Phân biệt ZOH lý thuyết với phép tính input injection trong reference implementation; giải thích associative parallel scan.

**Nội dung đã viết trong bài báo:**

Thay phần SSM ngắn cũ bằng các phương trình trạng thái liên tục, định nghĩa chiều A/B/C/D, rời rạc hóa ZOH (hàm mũ ma trận và tích phân), sinh B_i/C_i/Delta_i từ feature đầu vào, Softplus và selective recurrence. Làm rõ A và D không phụ thuộc token, Delta không phải chu kỳ frame, và phân biệt input injection ZOH chính xác với dạng Delta_i B_i trong reference scan. Bổ sung nguyên lý associative parallel scan. Research Notes lưu đầy đủ dẫn xuất tích phân, LTI recurrence/convolution, scalar gating, content-dependent kernel, phép hợp thành affine, khai triển Taylor, tensor đa kênh và Mamba block. Chưa xác minh phiên bản kernel thực nghiệm.

**Hình hiện có / đã chỉnh sửa:**

Fig. 2 đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig2.pdf). Panel (b) đã có SSM block hai hướng; các hình dẫn xuất và selective parameter chi tiết vẫn là kế hoạch.

**Hình minh họa dự kiến thiết kế:**

Dự kiến thiết kế sơ đồ hệ trạng thái liên tục và ZOH; đối chiếu LTI recurrence với convolution; sơ đồ token sinh B_i, C_i, Delta_i và cập nhật trạng thái; đồ thị suy giảm e^(-a Delta); sơ đồ parallel prefix scan; sơ đồ hai nhánh Conv1D–SiLU–SSM và SiLU gate. Ưu tiên hình selective mechanism và block thực tế để bổ sung Fig. 2, các hình cơ sở lý thuyết còn lại dùng khi cần. Đồ thị retention chỉ là minh họa toán học, không phải dữ liệu đo từ model.

**Tiến độ:** Đã viết.

##### Q6. VideoMamba mô hình hóa đặc trưng không gian và thời gian như thế nào?

**Hướng trình bày:**

Trình bày 3D patch embedding, kích thước tensor (3 × 16 × 224 × 224), 3136 patch tokens và CLS token, spatial/temporal positional embedding, thứ tự token, forward/backward selective scan, feature fusion, residual, RMSNorm và classification head. Đối chiếu Fig. 2 với mã nguồn.

**Nội dung đã viết trong bài báo:**

Bản thảo hiện có mô tả tiền xử lý, Conv3D patch embedding, công thức số patch N_p = (T/P_t)(H/P_h)(W/P_w), 3136 patch token và CLS, positional embedding, hai hướng selective scan, phép cộng feature và RMSNorm cuối encoder; đã có công thức logits, softmax, cross-entropy. Đây là nội dung có trước đợt rà soát Q1–Q5; chưa hoàn thiện Q6. Cần đối chiếu thứ tự flatten token, cách cộng positional embedding, residual, gating, thứ tự fusion và tensor shape với code.

**Hình hiện có / đã chỉnh sửa:**

Fig. 2 đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig2.pdf). Đã có clip-to-class và spatial-first bidirectional scan; cần kiểm tra token ordering, gating và residual với code.

**Hình minh họa dự kiến thiết kế:**

Hoàn thiện Fig. 2 theo dòng tensor từ RGB clip 3 × 16 × 224 × 224 qua Conv3D, grid patch 16 × 14 × 14, sequence 3137 × 192, encoder 24 blocks, CLS và classifier. Vẽ chi tiết một bidirectional block với nhánh thuận/ngược, đảo thứ tự, phép fusion, residual và normalization đúng implementation. Dự kiến thêm hình phân rã spatial/temporal positional embedding và token ordering.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

#### 3. Continuous Gesture Recognition

##### Q7. Tại sao sử dụng overlapping temporal windows?

**Hướng trình bày:**

Giải thích tác dụng của cửa sổ chồng lấn trong việc quan sát cử chỉ tại nhiều vị trí, giảm phụ thuộc vào một cửa sổ cắt qua ranh giới. Trình bày công thức start/end, overlap ratio và tail-aligned window; không khẳng định chồng lấn luôn cải thiện độ chính xác.

**Nội dung đã viết trong bài báo:**

Bản thảo đã có định nghĩa L, S, tập vị trí bắt đầu regular window, tail-aligned window, giới hạn end index và tỷ lệ overlap ρ = 1 − S/L. Chưa bổ sung phần giải thích tại sao overlap hữu ích và đánh đổi với chi phí inference ở Q7.

**Hình hiện có:**

Fig. 3(a) hiện có: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã minh họa cửa sổ chồng lấn, L/S và overlap 75%.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline video có Gesture/No Gesture và các window chồng lấn, ghi rõ L và S; đối chiếu non-overlapping với overlapping windows khi ranh giới cử chỉ nằm giữa hai window. Minh họa trường hợp cửa sổ cuối được căn theo N−L để phủ hết video. Có thể dùng làm minh họa bổ sung khi giải thích phương pháp; Fig. 3(a) hiện có được giữ nguyên.

**Tiến độ:** Có bản thảo, cần bổ sung lập luận.

##### Q8. Tại sao sử dụng fixed-stride temporal sampling?

**Hướng trình bày:**

Phân biệt window length L, số frame đầu vào T, window stride S và sampling stride q = L/T. Trình bày cách lấy mẫu cố định 16 frame; IPN-Hand L=64, S=16, q=4; CTPGesture v1 L=32, S=8, q=2. Phân tích đánh đổi giữa phạm vi quan sát và mất thông tin chuyển động nhanh.

**Nội dung đã viết trong bài báo:**

Bản thảo đã có công thức q = L/T, chỉ số frame được lấy mẫu min(s_k + i q, N−1), xử lý video ngắn và bảng cấu hình IPN-Hand/CTPGesture v1. Chưa bổ sung phân tích khoảng thời gian giữa các mẫu, độ phủ thực tế (T−1)q+1 frame và nguy cơ bỏ sót chuyển động nhanh.

**Hình hiện có:**

Fig. 3(a) hiện có: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã có sampling offsets q=4 và q=2; hình riêng về video ngắn chưa thiết kế.

**Hình minh họa dự kiến thiết kế:**

Vẽ hai dải window 64 và 32 frame, tô màu 16 frame được chọn tương ứng q=4 và q=2; chú thích S là bước dịch giữa các window, q là bước lấy mẫu bên trong window. Minh họa cùng một tensor đầu vào backbone và trường hợp lặp frame cuối ở video ngắn. Dùng để giải thích thêm nếu cần; giữ nguyên Fig. 3(a).

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q9. Tại sao tổng hợp xác suất thay vì majority voting trên nhãn?

**Hướng trình bày:**

Chiếu vector xác suất của từng window về timeline, lấy trung bình tại mỗi frame rồi argmax. Giải thích việc giữ thông tin điểm số của nhiều lớp thay vì chỉ giữ nhãn top-1; minh họa bằng ví dụ số. Không giả định xác suất đã được calibration.

**Nội dung đã viết trong bài báo:**

Bản thảo đã có công thức tập window phủ frame K(t), trung bình xác suất theo lớp và cách cộng dồn chia cho coverage count. Chưa bổ sung lý do giữ vector xác suất thay vì bỏ thông tin qua hard argmax trước khi tổng hợp, chưa có ví dụ số đối chiếu majority voting.

**Hình hiện có:**

Fig. 3(b) hiện có: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã có ví dụ xác suất tại t=40; đối chiếu majority voting vẫn là kế hoạch.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline các window kèm vector xác suất, ma trận window-to-frame coverage và heatmap xác suất sau tổng hợp. Thêm ví dụ nhỏ hai hoặc ba lớp, minh họa trường hợp majority voting và probability averaging cho kết quả khác nhau. Dùng số liệu giả lập có chú thích hoặc trích log thật sau khi kiểm tra. Dùng làm ví dụ giải thích bổ sung nếu cần; giữ nguyên Fig. 3(b).

**Tiến độ:** Có công thức, cần bổ sung lập luận.

##### Q10. Tại sao sử dụng uniform weighting?

**Hướng trình bày:**

Giải thích trung bình đều là baseline đơn giản, không thêm tham số học được. Phân tích hạn chế ở biên cửa sổ, đề xuất Gaussian weighting hoặc confidence weighting để khảo sát nếu có thí nghiệm; chưa xem các phương án đó là thành phần đã triển khai.

**Nội dung đã viết trong bài báo:**

Bản thảo đã mô tả mọi window phủ một frame nhận trọng số bằng nhau và không dùng learned temporal attention. Chưa bổ sung phân tích giới hạn của uniform weighting tại biên window. Gaussian weighting và confidence weighting mới là phương án dự kiến khảo sát, chưa được xác nhận triển khai hoặc cho kết quả tốt hơn.

**Hình hiện có:**

Fig. 3(b) đã có uniform mean: [PDF](../IEEE_Access/Figures/Fig3.pdf). Gaussian weighting chưa được xác nhận triển khai.

**Hình minh họa dự kiến thiết kế:**

Vẽ đồ thị trọng số theo vị trí tương đối trong window: uniform là đường ngang, Gaussian là đường cong có đỉnh ở giữa. Minh họa phép tổng hợp nhiều window có trọng số và sự khác biệt với trung bình đều. Chỉ đưa Gaussian vào sơ đồ phương pháp chính nếu đã triển khai và đánh giá; hiện là hình nghiên cứu/ablation dự kiến.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q11. Xác định ranh giới cử chỉ từ frame-level prediction như thế nào?

**Hướng trình bày:**

Trình bày argmax, phát hiện điểm chuyển nhãn, gom các frame liên tiếp cùng lớp và loại No Gesture. Xem xét video ngắn, phần cuối video, phân mảnh và hai cử chỉ cùng lớp liền nhau. Mô tả smoothing, merging, minimum duration là tùy chọn; RAW là baseline chính. Đối chiếu Fig. 3.

**Nội dung đã viết trong bài báo:**

Bản thảo đã có argmax theo frame, tập chỉ số chuyển nhãn, công thức gom các đoạn liên tiếp cùng lớp, loại No Gesture; đã mô tả moving average ba window, merging và minimum-duration suppression tùy chọn. RAW là baseline chính. Chưa rà soát đầy đủ các tình huống phân mảnh, cử chỉ cùng lớp liên tiếp và ảnh hưởng của hậu xử lý lên ranh giới.

**Hình hiện có:**

Fig. 3(b,c) hiện có: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã minh họa raw segment extraction và optional refinement.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline theo các bước probability heatmap → raw labels → điểm đổi nhãn → gesture segments; bổ sung ví dụ trước/sau optional smoothing, merge gap và loại segment ngắn. Dùng dải màu nhất quán cho Gesture/No Gesture, phân biệt ground truth và prediction nếu lấy mẫu từ log. Dùng làm minh họa bổ sung nếu cần; giữ nguyên Fig. 3(b,c).

**Tiến độ:** Có bản thảo, cần hoàn thiện.

#### 4. Scope and Computational Considerations

##### Q12. Độ phức tạp tính toán của toàn bộ framework là bao nhiêu?

**Hướng trình bày:**

Tính số window K = 1 nếu N ≤ L, ngược lại K = 1 + ceil((N−L)/S). Phân tích tổng chi phí backbone K × F_clip, aggregation O(KLC), argmax O(NC) và segment extraction O(N). Phân biệt chi phí lý thuyết, số tham số, FLOPs và latency thực tế.

**Nội dung đã viết trong bài báo:**

Bản thảo hiện giải thích K xấp xỉ N/S khi video dài, tác động của stride lên số lần inference, linear scaling của backbone theo token và các thành phần latency toàn hệ thống. Công thức K chính xác cho tail-aligned windows và các bước phân tích chi phí đã được đề cập trong Research Notes Q2; chưa đưa đầy đủ dẫn xuất vào phần Q12.

**Hình minh họa dự kiến thiết kế:**

Dự kiến vẽ sơ đồ phân rã chi phí theo decode, preprocessing, clip inference lặp K lần, aggregation và segmentation; đồ thị lý thuyết K theo S với N,L cố định. Biểu đồ FLOPs/latency/memory hoặc accuracy–efficiency chỉ dùng kết quả benchmark thực tế ở Experiments.

**Tiến độ:** Có bản thảo, cần bổ sung dẫn xuất.

##### Q13. Phương pháp hiện tại là offline hay online?

**Hướng trình bày:**

Giải thích dự đoán của một frame có thể phụ thuộc vào các frame phía sau do tổng hợp window. Xác định giao thức hiện tại là offline; bidirectional scan trong clip đã quan sát không tự nó loại trừ online inference. Causal buffer và adaptive inference chỉ là hướng phát triển nếu chưa triển khai.

**Nội dung đã viết trong bài báo:**

Bản thảo đã khẳng định continuous inference là offline do dự đoán frame có thể sử dụng thông tin tương lai; đã phân biệt bidirectional modeling bên trong clip quan sát được với causal streaming và nêu chưa triển khai end-aligned online buffer. Chưa hoàn thiện lập luận về phạm vi sử dụng và độ trễ quan sát.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline tại thời điểm t, đánh dấu các window offline có frame sau t và causal buffer chỉ gồm frame đã quan sát. Minh họa thời gian chờ đủ dữ liệu và thời điểm phát quyết định. Nếu thiết kế sơ đồ online/adaptive inference thì ghi rõ là hướng phát triển, không phải pipeline đã triển khai.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

### 5. Tổng hợp công thức và kế hoạch hình minh họa

- Fig. 1: Tổng quan framework, fine-tuning, shared checkpoint và hai giao thức đánh giá.
- Fig. 2: Kiến trúc VideoMamba-Tiny, patch/token embedding, selective state space modeling và phân loại cử chỉ.
- Fig. 3: Overlapping windows, temporal sampling, probability aggregation, segment extraction và optional refinement.

Em đã lưu thêm các dẫn xuất toán học và ý tưởng hình minh họa cho Q1–Q5 trong comment của file LaTeX, gồm dẫn xuất ZOH, LTI recurrence/convolution, selective gating, parallel scan, so sánh model scale và cơ sở thiết kế framework. Các nội dung này sẽ được chọn lọc để bổ sung vào bản thảo sau khi đối chiếu tài liệu tham khảo.

Đã cập nhật bản thảo cho 5/13 câu hỏi (Q1–Q5). Q6–Q13 đã có nội dung nền trong Proposed Method nhưng chưa được hoàn thiện theo từng câu hỏi. Các hình dự kiến ở trên sẽ được chọn lọc và ghép thành các panel của Fig. 1–3 hoặc chuyển sang Experiments nếu là biểu đồ benchmark; không nhất thiết tạo 13 figure riêng. Phạm vi chỉnh sửa figure theo góp ý là Fig. 1 và Fig. 2; Fig. 3 là sơ đồ hiện có. Các ý tưởng hình mở rộng vẫn ở giai đoạn dự kiến.

**Bản thảo:** [main.tex](../IEEE_Access/main.tex)  
**Các sơ đồ:** [Figures](../IEEE_Access/Figures)  
**Phiên bản Proposed Method sau Q5:** [commit 531d4e2](https://github.com/HoangAnh301194/Research-notes/commit/531d4e2d6e80d7d6dd67ade26b41f3629e054d71)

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
