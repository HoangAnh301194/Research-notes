# Báo cáo nghiên cứu ngày 03/12/2026

## A. Công việc đã làm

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

Em đã chỉnh sửa sơ đồ Fig. 2 và Fig. 3 theo góp ý, lưu bản Draw.io và xuất lại PDF. Các thay đổi được lưu trong [commit bab8b8f](https://github.com/HoangAnh301194/Research-notes/commit/bab8b8fb4b82bfa0028375c0032dd1cd3d566606). Fig. 1 đã có từ trước, không thay đổi trong commit này.

#### a. Fig. 1 - Overall Framework

Sơ đồ hiện có gồm fine-tuning, isolated recognition và continuous recognition offline; thể hiện checkpoint dùng chung, đầu vào và đầu ra của hai giao thức. Liên quan Q1–Q2.

[Fig1.pdf](../IEEE_Access/Figures/Fig1.pdf) · [Fig1.drawio](../IEEE_Access/Figures/Fig1.drawio)

#### b. Fig. 2 - VideoMamba-Tiny Architecture

Bản đã sửa gồm hai panel: clip-to-class computation và spatial-first bidirectional spatio-temporal scan/B-Mamba block. Sơ đồ thể hiện 16 RGB frames, patch embedding, 3137 tokens, 24 encoder layers, CLS và classifier; panel (b) mô tả thứ tự token theo frame, forward/backward scan, flip, Conv1D + SiLU, SSM, gating, fusion và residual. Liên quan Q5–Q6. Cần đối chiếu chi tiết kiến trúc với implementation trước khi chốt nội dung.

[Fig2.pdf đã sửa](../IEEE_Access/Figures/Fig2.pdf) · [Fig2.drawio](../IEEE_Access/Figures/Fig2.drawio)

#### c. Fig. 3 - Temporal Sampling and Aggregation

Bản đã sửa cập nhật cách trình bày ký hiệu xác suất và công thức tổng hợp, thể hiện ba panel: overlapping windows/fixed-stride sampling, window-to-frame probability aggregation/segment extraction và optional refinement. Có ví dụ IPN-Hand và CTPGesture v1, overlap 75%, ví dụ tổng hợp xác suất tại frame t=40 và các bước smoothing, gap linking, loại segment ngắn. Giá trị xác suất trong hình là ví dụ minh họa, không phải số liệu test. Liên quan Q7–Q11.

[Fig3.pdf đã sửa](../IEEE_Access/Figures/Fig3.pdf) · [Fig3.drawio](../IEEE_Access/Figures/Fig3.drawio)

Bản thiết kế tổng hợp: [VideoMamba_Technical_Diagrams_v3.drawio](../IEEE_Access/Figures/VideoMamba_Technical_Diagrams_v3.drawio). Bản PDF bài báo đã được cập nhật trong [commit 99d4855](https://github.com/HoangAnh301194/Research-notes/commit/99d4855f4e845c4616f21766b649f6a4f5d1b446): [main.pdf](../IEEE_Access/main.pdf).

### 4. Tiến độ viết Proposed Method (cập nhật ngày 05/12/2026)

Hiện tại em đang viết Section III - Proposed Method theo định dạng IEEE Access. Hướng nghiên cứu là đánh giá khả năng sử dụng VideoMamba-Tiny cho nhận dạng cử chỉ tay liên tục với mô hình có quy mô tham số nhỏ. Em sử dụng chung một checkpoint đã fine-tune trên từng dataset cho hai giao thức Isolated Recognition và Continuous Recognition, không huấn luyện thêm mạng phân đoạn thời gian. Phần VideoMamba là kiến trúc kế thừa; trọng tâm bài báo là thiết kế quy trình nhận dạng liên tục và đánh giá thực nghiệm.

Để làm rõ cơ sở lựa chọn phương pháp, em đặt ra 13 câu hỏi. Với mỗi câu hỏi, em trình bày hướng trả lời, nội dung đã có hoặc mới bổ sung trong main.tex và hình minh họa dự kiến thiết kế. Phần cập nhật Q1–Q5 được đối chiếu với bản trước khi rà soát (commit d7a0b89); Q6–Q13 chưa được rà soát chi tiết theo từng câu hỏi. Các đoạn tiếng Anh bên dưới được trích trực tiếp từ main.tex ở phiên bản sau Q5, giữ nguyên nội dung câu chữ và công thức; chỉ chuyển cú pháp trình bày công thức sang Markdown, giữ các khóa citation và tham chiếu LaTeX để đối chiếu. Các comment Research Notes không được tính là nội dung đã viết trong bản thảo chính.

#### 1. Problem Formulation and Overall Framework

##### Q1. Bài toán nghiên cứu là gì? Isolated và Continuous Recognition khác nhau như thế nào?

**Hướng trình bày:**

Định nghĩa video đầu vào, tập lớp Gesture/No Gesture, clip có ranh giới cho trước, chuỗi nhãn theo frame và tập segment dự đoán. Làm rõ hai giao thức sử dụng chung checkpoint trên mỗi dataset. Trình bày sơ đồ tổng quan Fig. 1.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn bản thảo tiếng Anh hiện tại (đã cập nhật theo câu hỏi).*

Continuous hand gesture recognition requires both gesture classification and temporal localization in untrimmed video sequences. Unlike isolated gesture classification, in which annotated temporal boundaries are provided, continuous recognition must distinguish gesture instances from non-gesture intervals and determine their temporal extent.

Let an untrimmed RGB video be represented as

$$
\mathcal V=\{I_t\}_{t=0}^{N-1},\qquad
I_t\in\mathbb R^{3\times H_0\times W_0},
$$

where $N$ is the number of frames, $t$ is the zero-based frame index, and $H_0,W_0$ are the original spatial dimensions. Let $\mathcal C=\{0,\ldots,C-1\}$ denote the set of $C$ classes, with class zero representing No Gesture.

In isolated gesture classification, the temporal boundaries of an annotated interval $[s,e]$, with $0\leq s\leq e<N$, are known. The corresponding subsequence is

$$
\mathcal V_{s:e}=\{I_t\}_{t=s}^{e}.
$$

A temporal sampling and preprocessing operator $\mathcal P_{\mathrm{iso}}$ converts this interval into a fixed-length input clip:

$$
\mathbf X=\mathcal P_{\mathrm{iso}}(\mathcal V_{s:e})
\in\mathbb R^{3\times T\times H\times W},
$$

where $T$ is the number of sampled frames and $H,W$ are the preprocessed spatial dimensions. The classifier $f_\theta$, parameterized by $\theta$, produces a class probability vector $\mathbf p=f_\theta(\mathbf X)\in[0,1]^C$, with $\sum_{c\in\mathcal C}p_c=1$. The objective is to predict the category of the given interval; the classification rule is detailed in Section `\ref{sec:isolated}`.

In continuous gesture recognition, the number, categories, and temporal boundaries of gesture instances are unknown at inference time. Given the complete video $\mathcal V$, the objective is to estimate the frame-level label sequence

$$
\hat{\mathbf y}=(\hat y_0,\ldots,\hat y_{N-1}),
\quad \hat y_t\in\mathcal C,
$$

and the corresponding foreground segment set

$$
\hat{\mathcal G}=\{(\hat s_j,\hat e_j,\hat c_j)\}_{j=1}^{M},
$$

where $M$ is the number of predicted foreground segments, and $\hat s_j$, $\hat e_j$, and $\hat c_j\neq 0$ denote the inclusive start, inclusive end, and category of segment $j$, respectively.

As illustrated in Fig. `\ref{fig:framework}`, the framework comprises clip-level fine-tuning and two evaluation protocols: isolated gesture classification and offline continuous gesture recognition. For each dataset, VideoMamba-Tiny is fine-tuned once, and the same resulting checkpoint is used for both protocols without training an additional temporal segmentation network. In continuous inference, overlapping temporal windows are extracted from the untrimmed video and sampled into fixed-length clips. The resulting class probabilities are projected onto the original timeline and averaged per frame, from which foreground gesture segments are extracted without requiring ground-truth boundaries at inference time.

**Hình hiện có / đã chỉnh sửa:**

Fig. 1 hiện có: [PDF](../IEEE_Access/Figures/Fig1.pdf). Đã thể hiện hai giao thức dùng chung checkpoint; dự kiến bổ sung keyframe thật nếu cần.

**Hình minh họa dự kiến thiết kế:**

Hoàn thiện Fig. 1 với ba nhánh: fine-tuning, isolated inference trên clip đã cắt và continuous inference trên video chưa cắt. Dùng cùng một khối checkpoint cho hai nhánh đánh giá; minh họa đầu ra isolated là một nhãn, đầu ra continuous là timeline có ranh giới cử chỉ. Có thể dùng keyframe thật để thể hiện đoạn Gesture và No Gesture.

**Tiến độ:** Đã viết.

##### Q2. Tại sao sử dụng clip classification kết hợp probability aggregation thay vì mạng temporal segmentation end-to-end?

**Hướng trình bày:**

Tách phân loại và xác định ranh giới; tái sử dụng classifier, không thêm tham số học được ở khâu tổng hợp. Điều chỉnh phạm vi quan sát và mật độ dự đoán thông qua window length, sampling và stride. Nêu hạn chế khi window chứa nhiều cử chỉ hoặc đi qua ranh giới.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn bản thảo tiếng Anh hiện tại (đã cập nhật theo câu hỏi).*

The modular design separates clip-level classification from temporal localization and retains the fixed input size of the backbone while allowing the temporal coverage of each observation window to vary. The window length $L$ determines the nominal observation span, temporal sampling maps each window to $T$ input frames, and the window stride $S$ controls the density of clip-level predictions. For a fixed input size, changing the temporal coverage does not increase the number of input tokens per model evaluation, whereas reducing the window stride generally increases the number of model evaluations.

The aggregation and segmentation stages introduce no additional learnable parameters. This design provides a controlled setting for investigating the trade-off between gesture classification performance, temporal localization accuracy, and computational efficiency without introducing a separate trainable segmentation network. However, since each window produces a single class probability vector, temporal localization depends on the quality of the clip-level predictions and the temporal inference configuration, particularly for windows spanning gesture boundaries or containing multiple gesture categories. The inference procedure and its computational considerations are detailed in Sections `\ref{sec:continuous}` and `\ref{sec:scope}`, respectively.

**Hình hiện có / đã chỉnh sửa:**

Fig. 1 và Fig. 3 hiện có: [Fig. 1](../IEEE_Access/Figures/Fig1.pdf), [Fig. 3 đã sửa](../IEEE_Access/Figures/Fig3.pdf).

**Hình minh họa dự kiến thiết kế:**

Thiết kế sơ đồ đối chiếu mạng temporal segmentation có khối học được riêng với pipeline clip classifier + aggregation không thêm tham số. Đánh dấu khối có/không có tham số học được; minh họa 16, 32, 64 frame được lấy mẫu thành cùng 16 frame. Tích hợp phần tổng quan vào Fig. 1 và phần lấy mẫu vào Fig. 3 để tránh trùng hình.

**Tiến độ:** Đã viết.

#### 2. Lightweight Video State Space Backbone

##### Q3. Tại sao lựa chọn State Space Model thay vì CNN, LSTM hoặc Transformer?

**Hướng trình bày:**

Phân tích phụ thuộc thời gian, hướng và thứ tự chuyển động, tính dư thừa của video. Giải thích selective mechanism và so sánh độ phức tạp theo chiều dài chuỗi: selective scan O(n), global self-attention O(n²) khi cố định các chiều đặc trưng và trạng thái. Không mặc định SSM nhanh hoặc chính xác hơn.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn bản thảo tiếng Anh hiện tại (đã cập nhật theo câu hỏi).*

Dynamic hand gesture recognition requires modeling both spatial hand configurations and their temporal evolution, as gestures with similar visual appearances may differ in motion direction, ordering, and duration. Video sequences also contain substantial redundancy across adjacent frames, motivating a sequence modeling architecture capable of integrating informative spatio-temporal features while controlling computational complexity.

Selective state space models (SSMs) provide an input-dependent mechanism for regulating information propagation through latent states `\cite{gu2024mamba}`. Unlike global self-attention, which explicitly models pairwise token interactions, selective scanning exhibits linear computational scaling with sequence length under fixed feature and state dimensions. These properties motivate the adoption of VideoMamba `\cite{li2024videomamba}` as the recognition backbone for investigating the accuracy–efficiency trade-off in continuous hand gesture recognition.

**Hình minh họa dự kiến thiết kế:**

Dùng chuỗi keyframe của hai cử chỉ có tư thế tương tự nhưng hướng chuyển động trái ngược; vẽ sơ đồ tương tác toàn cặp token của global attention đối chiếu với truyền trạng thái trong SSM. Có thể vẽ đồ thị lý thuyết n và n² theo độ dài chuỗi, ghi rõ không phải FLOPs hoặc latency đo được. Chọn hình phù hợp để ghép vào Fig. 2 hoặc một figure phân tích riêng.

**Tiến độ:** Đã viết.

##### Q4. Tại sao lựa chọn VideoMamba-Tiny thay vì Small hoặc Middle?

**Hướng trình bày:**

Trình bày quy mô mô hình, 24 blocks, embedding dimension 192 và khoảng 7 triệu tham số của Tiny. So sánh cấu hình danh nghĩa với các phiên bản lớn hơn, giải thích lựa chọn backbone nhỏ khi cần inference nhiều window. Đối chiếu số tham số chính xác với checkpoint và nguồn gốc kiến trúc.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn bản thảo tiếng Anh hiện tại (đã cập nhật theo câu hỏi).*

Among the available VideoMamba variants, the Tiny configuration is adopted to investigate continuous gesture recognition under a compact model parameter budget. VideoMamba-Tiny uses 24 bidirectional state space blocks with an embedding dimension of 192 and has approximately 7 million parameters `\cite{li2024videomamba}`. Relative to larger variants, the Tiny configuration reduces feature dimensionality while retaining the underlying bidirectional selective state space mechanism.

The compact architecture is particularly relevant to the proposed clip-based framework, in which the backbone is repeatedly evaluated over overlapping temporal windows. This choice establishes a compact model configuration for investigating recognition performance and temporal localization under computational constraints, without presupposing an empirical advantage over other architectures.

**Hình minh họa dự kiến thiết kế:**

Dự kiến vẽ biểu đồ số tham số danh nghĩa Tiny/Small/Middle sau khi xác minh nguồn; sơ đồ ba tensor cùng 3137 token nhưng chiều embedding 192/384/576, chú thích số tầng tương ứng. Có thể đặt biểu đồ so sánh quy mô ở phần Experiments nếu cần; chưa khẳng định tốc độ hoặc độ chính xác của các model chưa benchmark.

**Tiến độ:** Đã viết bản thảo.

##### Q5. Selective State Space Mechanism hoạt động như thế nào?

**Hướng trình bày:**

Trình bày mô hình trạng thái liên tục, rời rạc hóa Zero-Order Hold, phương trình truy hồi, sự khác nhau giữa LTI SSM và Selective SSM. Giải thích B, C, Delta phụ thuộc đầu vào, A và D không phụ thuộc trực tiếp vào token. Phân biệt ZOH lý thuyết với phép tính input injection trong reference implementation; giải thích associative parallel scan.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn bản thảo tiếng Anh hiện tại (đã cập nhật theo câu hỏi).*

State space models represent sequential dependencies through latent state evolution. For a scalar input and output and an $m$-dimensional latent state, a conventional continuous-time SSM is expressed as

$$
\begin{aligned}
\dot{\mathbf h}(t)&=\mathbf A\mathbf h(t)+\mathbf Bx(t),\\
o(t)&=\mathbf C\mathbf h(t)+Dx(t),
\end{aligned}
$$

where $x(t)$, $\mathbf h(t)$, and $o(t)$ denote the input, latent state, and output, respectively. The matrices $\mathbf A\in\mathbb R^{m\times m}$, $\mathbf B\in\mathbb R^{m\times 1}$, and $\mathbf C\in\mathbb R^{1\times m}$ govern state evolution, input injection, and state readout, while $D$ represents direct feedthrough.

Under the zero-order hold assumption, the continuous model can be discretized as

$$
\begin{aligned}
\overline{\mathbf A}&=\exp(\Delta\mathbf A),\\
\overline{\mathbf B}&=\int_0^\Delta
\exp(\tau\mathbf A)\mathbf B\,d\tau,
\end{aligned}
$$

where $\Delta>0$ is the discretization step. For invertible $\mathbf A$, the latter is equivalent to $\mathbf A^{-1}(\exp(\Delta\mathbf A)-\mathbf I)\mathbf B$. The integral formulation also applies to singular $\mathbf A$.

Unlike conventional linear time-invariant SSMs, Mamba introduces input-dependent selection `\cite{gu2024mamba}`. Given the internal feature vector $\mathbf u_i$ at sequence position $i$, the selective parameters for an illustrative feature channel are

$$
\begin{aligned}
\mathbf B_i&=f_B(\mathbf u_i),\\
\mathbf C_i&=f_C(\mathbf u_i),\\
\Delta_i&=\operatorname{softplus}
\bigl(b_\Delta+f_\Delta(\mathbf u_i)\bigr),
\end{aligned}
$$

where $f_B$, $f_C$, and $f_\Delta$ are learnable projections, $b_\Delta$ is a bias, and $\operatorname{softplus}(v)=\log(1+\exp(v))$. The state dynamics $\mathbf A$ and direct feedthrough $D$ are learned but input-independent. Here $\Delta_i$ denotes a latent discretization step, not the physical interval between video frames.

The selective recurrence for a scalar channel input $x_i$ of $\mathbf u_i$ is

$$
\begin{aligned}
\mathbf h_i&=\overline{\mathbf A}_i\mathbf h_{i-1}
+\overline{\mathbf B}_ix_i,
\\
o_i&=\mathbf C_i\mathbf h_i+Dx_i,
\end{aligned}
$$

with $\overline{\mathbf A}_i=\exp(\Delta_i\mathbf A)$ and the theoretical zero-order hold injection $\overline{\mathbf B}_i=\int_0^{\Delta_i}\exp(\tau\mathbf A)\mathbf B_i\,d\tau$. The input-dependent parameters regulate state retention, input injection, and state readout, thereby adapting information propagation to the sequence content.

The zero-order hold formulation describes the theoretical discretization. In the Mamba-1 reference selective scan, the input injection is computed using $\Delta_i\mathbf B_i$ in place of the exact integral, corresponding to a first-order approximation of the injection term, while the exponential state transition is retained.
In practice, the recurrence operates over multiple internal feature channels, with channel-specific state dynamics and discretization steps. Since the resulting affine state updates can be composed associatively, a hardware-aware parallel scan can evaluate the sequence with linear computational work in its length for fixed feature and state dimensions.

**Hình hiện có / đã chỉnh sửa:**

Fig. 2 đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig2.pdf). Panel (b) đã có SSM block hai hướng; các hình dẫn xuất và selective parameter chi tiết vẫn là kế hoạch.

**Hình minh họa dự kiến thiết kế:**

Dự kiến thiết kế sơ đồ hệ trạng thái liên tục và ZOH; đối chiếu LTI recurrence với convolution; sơ đồ token sinh B_i, C_i, Delta_i và cập nhật trạng thái; đồ thị suy giảm e^(-a Delta); sơ đồ parallel prefix scan; sơ đồ hai nhánh Conv1D–SiLU–SSM và SiLU gate. Ưu tiên hình selective mechanism và block thực tế để bổ sung Fig. 2, các hình cơ sở lý thuyết còn lại dùng khi cần. Đồ thị retention chỉ là minh họa toán học, không phải dữ liệu đo từ model.

**Tiến độ:** Đã viết.

##### Q6. VideoMamba mô hình hóa đặc trưng không gian và thời gian như thế nào?

**Hướng trình bày:**

Trình bày 3D patch embedding, kích thước tensor (3 × 16 × 224 × 224), 3136 patch tokens và CLS token, spatial/temporal positional embedding, thứ tự token, forward/backward selective scan, feature fusion, residual, RMSNorm và classification head. Đối chiếu Fig. 2 với mã nguồn.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

**Video Representation and Preprocessing**
Gesture instances vary in duration and motion speed. During fine-tuning with frame sampling rate $r=2$ (nominal span $Tr$), annotated segments longer than $Tr$ frames are sampled from a random $Tr$-frame sub-window (or a centered $Tr$-frame sub-window during validation) into $T$ frames, whereas shorter segments are sampled across the available interval with boundary clamping; horizontal flipping is disabled to preserve directional left/right gesture semantics. During isolated evaluation, each labeled interval $[s,e]$ is uniformly sampled across its full extent at $T$ zero-based positions ($T>1$):

$$
u_i=\operatorname{round}\left(s+\frac{i(e-s)}{T-1}\right),
\quad i=0,\ldots,T-1.
$$

At evaluation time, each selected frame is resized along its shorter side to $H$ while preserving aspect ratio, center-cropped to $H\times W$, scaled to $[0,1]$, and normalized per RGB channel:

$$
X'_{c,i,h,w}=\frac{X_{c,i,h,w}-\mu_c}{\sigma_c},
$$

using ImageNet mean $\boldsymbol\mu=(0.485,\allowbreak 0.456,\allowbreak 0.406)$ and standard deviation $\boldsymbol\sigma=(0.229,\allowbreak 0.224,\allowbreak 0.225)$. This yields the input clip tensor

$$
\mathbf X\in\mathbb R^{3\times T\times H\times W},
$$

with $T=16$ and $H=W=224$.

**Spatio-Temporal Token Embedding**
As shown in Fig. `\ref{fig:backbone}`, the adopted VideoMamba-Tiny architecture `\cite{li2024videomamba}` partitions each clip via 3D convolution into non-overlapping spatio-temporal patches of size $(P_t,P_h,P_w)$ and projects each patch into a $d$-dimensional embedding, producing

$$
N_p=\frac{T}{P_t}\frac{H}{P_h}\frac{W}{P_w}
$$

patch tokens. With $(P_t,P_h,P_w)=(1,16,16)$ and $d=192$, each clip yields $N_p=3136$ patch tokens ($14\times 14$ per frame across $16$ frames). Prepending a learnable classification token and adding factorized spatial and temporal positional embeddings forms the initial token sequence of length $3137$:

$$
\mathbf Z^{(0)}=\mathcal E(\mathbf X)\in\mathbb R^{(N_p+1)\times d}.
$$

To capture non-causal context within an observed clip, VideoMamba applies forward and backward selective scans in each encoder block. Denoting sequence reversal by $\mathcal R$, the directional branches are

$$
\mathbf Z_f=\mathrm{SSM}_f(\mathbf Z),\qquad
\mathbf Z_b=\mathcal R\bigl(\mathrm{SSM}_b(\mathcal R(\mathbf Z))\bigr),
$$

whose outputs are summed before linear projection. VideoMamba-Tiny stacks 24 such bidirectional blocks followed by root-mean-square normalization (RMSNorm). For an input sequence of $(N_p+1)$ tokens, bidirectional scanning preserves linear sequence-length scaling under fixed feature and state dimensions. Actual end-to-end efficiency also depends on the inference configuration and implementation.

**Gesture Classification**
The normalized classification token $\mathbf h_{\mathrm{cls}}\in\mathbb R^d$ is linearly projected to class logits:

$$
\mathbf z=\mathbf W_{\mathrm{cls}}\mathbf h_{\mathrm{cls}}+\mathbf b_{\mathrm{cls}},
$$

and converted into class probabilities via softmax:

$$
p_c=\frac{\exp(z_c)}{\sum_{r=0}^{C-1}\exp(z_r)},
\quad c\in\mathcal C.
$$

The predicted clip label is

$$
\hat c=\argmax_{c\in\mathcal C}p_c.
$$

Fine-tuning minimizes the standard cross-entropy loss over batch size $B$ without label smoothing or mixup:

$$
\mathcal L_{\mathrm{CE}}=-\frac{1}{B}\sum_{b=1}^{B}\sum_{c=0}^{C-1}y_{b,c}\log p_{b,c}.
$$

The resulting classifier $f_\theta$ is reused directly for continuous inference.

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

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

**Overlapping Temporal Window Construction**
Let $L$ denote window length and $S$ the stride ($1\leq S\leq L$). For $N>L$, the regular window starts are

$$
\mathcal S_{\mathrm{reg}}=\{kS:k=0,\ldots,\lfloor(N-L)/S\rfloor\},
$$

and the complete ordered start set is

$$
\mathcal S=
\begin{cases}
\{0\},&N\leq L,\\
\mathcal S_{\mathrm{reg}}\cup\{N-L\},&N>L,
\end{cases}
$$

with duplicates removed so that a tail-aligned window covers the end of the video. Each start $s_k\in\mathcal S$ defines a window

$$
e_k=\min(s_k+L-1,N-1),\qquad
W_k=\{I_t\}_{t=s_k}^{e_k}.
$$

Consecutive regular windows have nominal overlap

$$
\rho=1-\frac{S}{L},
$$

whereas the final tail-aligned window may overlap more strongly with its predecessor.

**Hình hiện có / đã chỉnh sửa:**

Fig. 3(a) đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã minh họa cửa sổ chồng lấn, L/S và overlap 75%.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline video có Gesture/No Gesture và các window chồng lấn, ghi rõ L và S; đối chiếu non-overlapping với overlapping windows khi ranh giới cử chỉ nằm giữa hai window. Minh họa trường hợp cửa sổ cuối được căn theo N−L để phủ hết video. Tích hợp vào Fig. 3(a).

**Tiến độ:** Có bản thảo, cần bổ sung lập luận.

##### Q8. Tại sao sử dụng fixed-stride temporal sampling?

**Hướng trình bày:**

Phân biệt window length L, số frame đầu vào T, window stride S và sampling stride q = L/T. Trình bày cách lấy mẫu cố định 16 frame; IPN-Hand L=64, S=16, q=4; CTPGesture v1 L=32, S=8, q=2. Phân tích đánh đổi giữa phạm vi quan sát và mất thông tin chuyển động nhanh.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).* Bảng cấu hình trong LaTeX không chép lại dưới dạng bảng để giữ định dạng báo cáo; thông số đã nêu ở phần hướng trả lời.

**Fixed-Stride Temporal Sampling**
Each window is sampled into $T$ frames. For the implemented settings, $L$ is divisible by $T$, giving $q=L/T$. The sampled clip is

$$
\mathbf X_k=\{I_{\min(s_k+iq,N-1)}\}_{i=0}^{T-1}.
$$

Index clipping handles short videos. Unlike $S$, which controls the spacing of window predictions, $q$ controls the spacing of sampled frames within a window. Thus, the temporal coverage is decoupled from the backbone input size. The current configurations are shown in Table `\ref{tab:windows}`.

**Hình hiện có / đã chỉnh sửa:**

Fig. 3(a) đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã có sampling offsets q=4 và q=2; hình riêng về video ngắn chưa thiết kế.

**Hình minh họa dự kiến thiết kế:**

Vẽ hai dải window 64 và 32 frame, tô màu 16 frame được chọn tương ứng q=4 và q=2; chú thích S là bước dịch giữa các window, q là bước lấy mẫu bên trong window. Minh họa cùng một tensor đầu vào backbone và trường hợp lặp frame cuối ở video ngắn. Ghép vào Fig. 3(a).

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q9. Tại sao tổng hợp xác suất thay vì majority voting trên nhãn?

**Hướng trình bày:**

Chiếu vector xác suất của từng window về timeline, lấy trung bình tại mỗi frame rồi argmax. Giải thích việc giữ thông tin điểm số của nhiều lớp thay vì chỉ giữ nhãn top-1; minh họa bằng ví dụ số. Không giả định xác suất đã được calibration.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

**Window-to-Frame Probability Aggregation**
For each window $k\in\{0,\ldots,K-1\}$ with $K=|\mathcal S|$, the trained classifier outputs a probability vector $\mathbf p_k=f_\theta(\mathbf X_k)\in[0,1]^C$. Let $\mathcal K(t)=\{k:s_k\leq t\leq e_k\}$ denote the set of windows covering frame $t$. Frame-level class probabilities are computed by uniform arithmetic averaging over all covering windows:

$$
\bar p_{t,c}=
\frac{1}{|\mathcal K(t)|}\sum_{k\in\mathcal K(t)}p_{k,c},
\quad c\in\mathcal C.
$$

In implementation, each vector $\mathbf p_k$ is accumulated directly across $[s_k,e_k]$ and divided by the per-frame coverage count; any uncovered frame ($\mathcal K(t)=\emptyset$) defaults to unit probability for No Gesture ($c=0$).

**Hình hiện có / đã chỉnh sửa:**

Fig. 3(b) đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã có ví dụ xác suất tại t=40; đối chiếu majority voting vẫn là kế hoạch.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline các window kèm vector xác suất, ma trận window-to-frame coverage và heatmap xác suất sau tổng hợp. Thêm ví dụ nhỏ hai hoặc ba lớp, minh họa trường hợp majority voting và probability averaging cho kết quả khác nhau. Dùng số liệu giả lập có chú thích hoặc trích log thật sau khi kiểm tra. Ghép vào Fig. 3(b).

**Tiến độ:** Có công thức, cần bổ sung lập luận.

##### Q10. Tại sao sử dụng uniform weighting?

**Hướng trình bày:**

Giải thích trung bình đều là baseline đơn giản, không thêm tham số học được. Phân tích hạn chế ở biên cửa sổ, đề xuất Gaussian weighting hoặc confidence weighting để khảo sát nếu có thí nghiệm; chưa xem các phương án đó là thành phần đã triển khai.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

All covering windows receive equal weight without a learned temporal attention mechanism.

**Hình hiện có / đã chỉnh sửa:**

Fig. 3(b) đã có uniform mean: [PDF](../IEEE_Access/Figures/Fig3.pdf). Gaussian weighting chưa được xác nhận triển khai.

**Hình minh họa dự kiến thiết kế:**

Vẽ đồ thị trọng số theo vị trí tương đối trong window: uniform là đường ngang, Gaussian là đường cong có đỉnh ở giữa. Minh họa phép tổng hợp nhiều window có trọng số và sự khác biệt với trung bình đều. Chỉ đưa Gaussian vào sơ đồ phương pháp chính nếu đã triển khai và đánh giá; hiện là hình nghiên cứu/ablation dự kiến.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

##### Q11. Xác định ranh giới cử chỉ từ frame-level prediction như thế nào?

**Hướng trình bày:**

Trình bày argmax, phát hiện điểm chuyển nhãn, gom các frame liên tiếp cùng lớp và loại No Gesture. Xem xét video ngắn, phần cuối video, phân mảnh và hai cử chỉ cùng lớp liền nhau. Mô tả smoothing, merging, minimum duration là tùy chọn; RAW là baseline chính. Đối chiếu Fig. 3.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

**Temporal Gesture Segmentation**
Each frame $t$ receives the raw label

$$
\hat y_t=\argmax_{c\in\mathcal C}\bar p_{t,c}.
$$

Collecting label transition indices

$$
\mathcal B=\{t:1\leq t<N,\ \hat y_t\neq\hat y_{t-1}\}
$$

and sorting $\{0,N\}\cup\mathcal B$ as $(b_0,\ldots,b_J)$ partitions the timeline into maximal constant-label runs $(b_j,b_{j+1}-1,\hat y_{b_j})$ for $j=0,\ldots,J-1$. Discarding runs with $\hat y_{b_j}=0$ yields the predicted foreground segment set $\hat{\mathcal G}$ without requiring test-time boundary annotations.

**Optional Temporal Refinement**
When enabled for post-processing ablation, a three-window moving average with edge replication is applied before frame-level aggregation:

$$
\tilde{\mathbf p}_k=
\frac{\mathbf p_{\max(0,k-1)}+\mathbf p_k+
\mathbf p_{\min(K-1,k+1)}}{3}.
$$

Subsequent heuristic segment-level operations may (i) iteratively merge same-class foreground segments separated by short intervening intervals of at most $\tau_{\mathrm{gap}}$ frames (regardless of the intervening label), and (ii) suppress foreground segments shorter than $\tau_{\mathrm{min}}$ frames by reassigning them to No Gesture, or—when neighbor filling is enabled—to the shared foreground class if both immediately adjacent segments carry the same non-background label and each lasts at least $\tau_{\mathrm{min}}$ frames. Raw predictions without refinement serve as the primary baseline; these conventional heuristics are not claimed as novel contributions.

**Hình hiện có / đã chỉnh sửa:**

Fig. 3(b,c) đã chỉnh sửa: [PDF](../IEEE_Access/Figures/Fig3.pdf). Đã minh họa raw segment extraction và optional refinement.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline theo các bước probability heatmap → raw labels → điểm đổi nhãn → gesture segments; bổ sung ví dụ trước/sau optional smoothing, merge gap và loại segment ngắn. Dùng dải màu nhất quán cho Gesture/No Gesture, phân biệt ground truth và prediction nếu lấy mẫu từ log. Tích hợp vào Fig. 3(b,c).

**Tiến độ:** Có bản thảo, cần hoàn thiện.

#### 4. Scope and Computational Considerations

##### Q12. Độ phức tạp tính toán của toàn bộ framework là bao nhiêu?

**Hướng trình bày:**

Tính số window K = 1 nếu N ≤ L, ngược lại K = 1 + ceil((N−L)/S). Phân tích tổng chi phí backbone K × F_clip, aggregation O(KLC), argmax O(NC) và segment extraction O(N). Phân biệt chi phí lý thuyết, số tham số, FLOPs và latency thực tế.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

For long videos, the backbone processes approximately $N/S$ windows with fixed input size. A smaller stride increases temporal prediction density at the expense of additional model calls. Model-level computation and temporal inference frequency must therefore be evaluated jointly. End-to-end latency additionally includes acquisition, decoding, preprocessing, buffering, inference, and decision logic.

**Hình minh họa dự kiến thiết kế:**

Dự kiến vẽ sơ đồ phân rã chi phí theo decode, preprocessing, clip inference lặp K lần, aggregation và segmentation; đồ thị lý thuyết K theo S với N,L cố định. Biểu đồ FLOPs/latency/memory hoặc accuracy–efficiency chỉ dùng kết quả benchmark thực tế ở Experiments.

**Tiến độ:** Có bản thảo, cần bổ sung dẫn xuất.

##### Q13. Phương pháp hiện tại là offline hay online?

**Hướng trình bày:**

Giải thích dự đoán của một frame có thể phụ thuộc vào các frame phía sau do tổng hợp window. Xác định giao thức hiện tại là offline; bidirectional scan trong clip đã quan sát không tự nó loại trừ online inference. Causal buffer và adaptive inference chỉ là hướng phát triển nếu chưa triển khai.

**Nội dung đã viết trong bài báo:**

*Trích nguyên văn nội dung nền tiếng Anh hiện có trong bản thảo (chưa hoàn thiện theo câu hỏi).*

The aggregation in `\eqref{eq:aggregation}` assigns a window prediction to its complete temporal interval. Thus, the label at time $t$ can depend on frames after $t$. The present inference protocol is offline and must not be interpreted as causal streaming recognition. Bidirectional modeling within an already observed clip is compatible with an end-aligned online buffer, but that alternative is not implemented here.

**Hình minh họa dự kiến thiết kế:**

Vẽ timeline tại thời điểm t, đánh dấu các window offline có frame sau t và causal buffer chỉ gồm frame đã quan sát. Minh họa thời gian chờ đủ dữ liệu và thời điểm phát quyết định. Nếu thiết kế sơ đồ online/adaptive inference thì ghi rõ là hướng phát triển, không phải pipeline đã triển khai.

**Tiến độ:** Có bản thảo, cần hoàn thiện.

### 5. Tổng hợp công thức và kế hoạch hình minh họa

- Fig. 1: Tổng quan framework, fine-tuning, shared checkpoint và hai giao thức đánh giá.
- Fig. 2: Kiến trúc VideoMamba-Tiny, patch/token embedding, selective state space modeling và phân loại cử chỉ.
- Fig. 3: Overlapping windows, temporal sampling, probability aggregation, segment extraction và optional refinement.

Em đã lưu thêm các dẫn xuất toán học và ý tưởng hình minh họa cho Q1–Q5 trong comment của file LaTeX, gồm dẫn xuất ZOH, LTI recurrence/convolution, selective gating, parallel scan, so sánh model scale và cơ sở thiết kế framework. Các nội dung này sẽ được chọn lọc để bổ sung vào bản thảo sau khi đối chiếu tài liệu tham khảo.

Đã cập nhật bản thảo cho 5/13 câu hỏi (Q1–Q5). Q6–Q13 đã có nội dung nền trong Proposed Method nhưng chưa được hoàn thiện theo từng câu hỏi. Các hình dự kiến ở trên sẽ được chọn lọc và ghép thành các panel của Fig. 1–3 hoặc chuyển sang Experiments nếu là biểu đồ benchmark; không nhất thiết tạo 13 figure riêng. Fig. 2 và Fig. 3 đã được chỉnh sửa và xuất lại PDF; các ý tưởng hình mở rộng vẫn ở giai đoạn dự kiến.

**Bản thảo:** [main.tex](../IEEE_Access/main.tex)  
**Các sơ đồ:** [Figures](../IEEE_Access/Figures)  
**Phiên bản Proposed Method sau Q5:** [commit 531d4e2](https://github.com/HoangAnh301194/Research-notes/commit/531d4e2d6e80d7d6dd67ade26b41f3629e054d71)

## B. Công việc tiếp theo

- Tiếp tục hoàn thiện nội dung Q6–Q13, kiểm tra công thức và thống nhất ký hiệu với mã nguồn.
- Tìm tài liệu tham khảo để minh chứng cho từng luận điểm, đặc biệt là các mục TODO REF-Q1 đến REF-Q5 trong LaTeX.
- Xác minh phiên bản selective scan sử dụng trong môi trường huấn luyện.
- Đối chiếu Fig. 2–3 đã sửa với mã nguồn; chọn lọc hình minh họa còn thiếu và xuất lại keyframe bị lỗi.
- Hoàn thiện Proposed Method, kiểm tra bản PDF đã cập nhật và biên dịch lại sau các chỉnh sửa tiếp theo.
- Sau khi hoàn thiện Proposed Method, viết chi tiết Experiments and Results; đánh giá độ chính xác, khả năng xác định ranh giới và hiệu quả tính toán dựa trên kết quả thực nghiệm.

## C. Khó khăn

- Kết quả EgoEvGesture trên tập test còn chênh lệch giữa các subject; cần phân tích nguyên nhân nhầm lớp, confidence và khác biệt dữ liệu.
- Chưa có đầy đủ tài liệu tham khảo để đối chiếu và minh chứng cho từng luận điểm về lựa chọn kiến trúc, cơ chế SSM và thiết kế nhận dạng liên tục.
- Cần thống nhất ký hiệu và công thức toán học với implementation thực tế, đặc biệt là sự khác biệt giữa rời rạc hóa ZOH lý thuyết và selective scan trong mã nguồn.
- Cần chọn lọc lượng nội dung toán học và hình minh họa phù hợp với phạm vi Proposed Method, tránh trình bày quá dài phần kiến trúc kế thừa.
- Cần phân định rõ nội dung phương pháp hiện tại, đóng góp thực nghiệm và các hướng phát triển chưa được triển khai, tránh đưa ra kết luận về độ chính xác hoặc hiệu quả tính toán khi chưa có đối chiếu thực nghiệm đầy đủ.
