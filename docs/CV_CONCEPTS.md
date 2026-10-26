# Kiến thức computer vision dùng trong repo này

Tài liệu liệt kê **mọi khái niệm CV mà code trong repo thực sự dùng**, mỗi
khái niệm nói rõ: nó là gì, repo dùng ở đâu, và vì sao chọn cách đó. Không có
khái niệm nào ở đây mà code không chạm tới. Ví dụ số đều lấy từ bản ghi thật.

Xem thêm: [PIPELINE.md](PIPELINE.md) — một bản ghi đi qua toàn bộ pipeline ·
[EVALUATION.md](EVALUATION.md) — cách chấm điểm, viết cho người mới ·
[DATA_NOTES.md](DATA_NOTES.md) — dữ liệu phát hành thực sự chứa gì

---

## Bản đồ nhanh: khái niệm → chỗ dùng trong code

| # | Khái niệm | File / hàm |
| --- | --- | --- |
| 1 | Grounded VQA (hỏi–đáp có định vị) | `prompts.py`, `infer.py` |
| 2 | Ảnh y khoa: DICOM → PNG, resize bóp méo | `vindr.py: read_resize_factors` |
| 3 | Bounding box và ba hệ toạ độ | `boxes.py: to_resized, to_normalized, from_normalized` |
| 4 | IoU | `boxes.py: iou` |
| 5 | GIoU | `losses.py: giou_loss` |
| 6 | Gộp chú thích nhiều bác sĩ (consensus) | `vindr.py: fuse_boxes`, `majority_labels` |
| 7 | Box dưới dạng token văn bản | `boxes.py: format_loc`, `prompts.py` |
| 8 | Hồi quy box khả vi qua phân phối chữ số | `losses.py: SoftBoxGIoULoss` |
| 9 | Loss đa nhiệm | `losses.py: multitask_loss`, `train.py` |
| 10 | Mô hình thị giác–ngôn ngữ (SigLIP + Gemma) | `modeling.py`, `data.py` |
| 11 | LoRA / QLoRA, đóng băng vision tower | `train.py: load_model` |
| 12 | Chấm detection: TP/FP/FN, ghép box, mIoU | `boxes.py: match_any, greedy_match`, `evaluate.py` |
| 13 | Phân loại đa nhãn từ văn bản | `evaluate.py: mentioned, eval_vqa` |
| 14 | Chia tập phân tầng theo ảnh | `build_dataset.py: stratify_key, make_splits` |
| 15 | Vẽ box lên canvas | `boxes.py: to_canvas`, `visualize.py` |
| 16 | Oracle test cho bộ chấm | `evaluate.py: oracle_predictions` |

---

## 1. Bài toán: grounded VQA

Ba bài toán CV hay gặp, và repo nằm ở đâu:

| Bài toán | Đầu vào | Đầu ra |
| --- | --- | --- |
| Phân loại ảnh | ảnh | nhãn |
| Phát hiện đối tượng (object detection) | ảnh | danh sách (nhãn, box) |
| VQA | ảnh + câu hỏi | văn bản |
| **Grounded VQA** (repo này) | ảnh + câu hỏi | **văn bản có chứa box** |

Mô hình phải vừa *nói* thấy bệnh gì, vừa *chỉ* nó nằm đâu, và cả hai nằm
chung trong một chuỗi sinh ra:

```
The cardiomegaly is centered on the cardiac silhouette <loc_332_588_794_783>.
```

Điểm khác biệt với detector truyền thống (YOLO, Faster R-CNN): **không có đầu
hồi quy box riêng**. Box là chữ, mô hình viết nó ra như viết mọi từ khác.
Hệ quả là toàn bộ phần "CV" của repo xoay quanh việc **biến hình học thành
văn bản và ngược lại** sao cho vẫn học và chấm được.

---

## 2. Ảnh y khoa và resize bóp méo

Ảnh VinDr-CXR gốc là DICOM, mỗi tấm một kích thước (ví dụ 2080 × 2336 hoặc
2304 × 2880). Bản trên đĩa đã được resize về PNG **224 × 224**.

Resize về hình vuông từ ảnh chữ nhật là resize **không đẳng hướng**: hệ số
hai trục khác nhau.

```
fx = 224 / 2080 = 0,107692
fy = 224 / 2336 = 0,095890
```

`resize_factors.csv` lưu sẵn `fx`, `fy` cho từng ảnh, `vindr.read_resize_factors`
đọc vào `ImageMeta`. Mọi phép chuyển toạ độ phải nhân **đúng hệ số của đúng
trục**. Dùng một tỉ lệ chung cho cả hai trục thì box bị méo, và không có lỗi
nào báo ra.

Ảnh xám được mở bằng `Image.open(path).convert("RGB")` trong
`data.VinDrCXRVQADataset` vì bộ mã hoá ảnh của MedGemma nhận 3 kênh. Processor
của MedGemma sau đó tự resize tiếp lên **896 × 896** (`data.image_size` trong
config), độ phân giải gốc của SigLIP. Tức ảnh 224 bị phóng lên 4 lần trước khi
vào mô hình. Đây là giới hạn của bản VinDr đã resize sẵn, không phải lựa chọn.

---

## 3. Bounding box và ba hệ toạ độ

Một box là bộ bốn số **(x_min, y_min, x_max, y_max)**, góc trên trái và góc
dưới phải, gốc toạ độ ở góc trên trái ảnh, y tăng xuống dưới. Kiểu `Box` trong
`boxes.py` định nghĩa đúng thứ tự này.

Repo giữ **cùng một box trong ba hệ** và lưu sẵn cả ba vào mỗi bản ghi JSONL:

| Hệ | Ví dụ | Dùng cho | Hàm chuyển |
| --- | --- | --- | --- |
| Pixel gốc (DICOM) | `691 1375 1653 1831` | ground truth, chấm điểm | — |
| Pixel 224 × 224 | `74,4 131,9 178,0 175,6` | vẽ lên file PNG | `to_resized` |
| Chuẩn hoá 0–999 | `332 588 794 783` | **huấn luyện** | `to_normalized`, `from_normalized` |

**Chuẩn hoá toạ độ** là chia cho kích thước ảnh rồi nhân với 999:

```
x_norm = x_pixel × 999 / width
```

Lý do chuẩn hoá: `332` nghĩa là "33% chiều ngang" trên mọi ảnh, nên mô hình
học vị trí giải phẫu thay vì thuộc pixel từng tấm. Lý do chọn 0–999 thay vì
0–1: mỗi toạ độ thành đúng **3 chữ số**, cần cho mục 8.

Hai chi tiết nhỏ trong `to_normalized`:

- **Clamp** về `[0, 999]`, vì một số box VinDr thò ra ngoài biên ảnh vài pixel.
- **Làm tròn** về số nguyên, nên chuyển đi rồi chuyển về lệch tối đa nửa đơn vị,
  tức khoảng 1 pixel trên ảnh 2000 pixel. Không đáng kể với IoU.

---

## 4. IoU, thước đo duy nhất cho "box đúng chỗ chưa"

**Intersection over Union**: diện tích phần giao chia diện tích phần hợp của
hai box. Bằng 1 khi trùng khít, bằng 0 khi không chạm nhau.

```
inter = max(0, min(x2a, x2b) − max(x1a, x1b)) × max(0, min(y2a, y2b) − max(y1a, y1b))
union = area(a) + area(b) − inter
IoU   = inter / union
```

`boxes.iou` là đúng công thức này. IoU xuất hiện ở **bốn chỗ** trong repo:

| Chỗ dùng | Ngưỡng | Ý nghĩa |
| --- | --- | --- |
| Gộp box bác sĩ (`fuse_boxes`) | 0,3 | hai box cùng lớp chồng ≥ 0,3 là cùng một tổn thương |
| Sửa nhãn (`repair_box`) | > 0 | box công bố có chạm box đúng lớp không |
| Chấm detection (Bảng 5) | 0,3 | dự đoán là TP khi IoU ≥ 0,3 với một box thật |
| Chất lượng định vị (Bảng 6) | 0,5 và 0,3 | "tốt" và "chấp nhận được" |

Ngưỡng 0,3 là của paper, thấp hơn 0,5 thường thấy trong COCO. Trên X-quang,
ranh giới tổn thương vốn mờ và ba bác sĩ vẽ lệch nhau sẵn, nên ngưỡng thấp
là hợp lý.

**Vì sao IoU không dùng làm loss được.** Khi hai box không chồng nhau, IoU
bằng 0 bất kể chúng cách nhau 10 pixel hay 1000 pixel. Đạo hàm bằng 0, mô
hình không biết phải dịch về hướng nào. Đầu huấn luyện mô hình đoán lung
tung nên đây là trường hợp phổ biến.

---

## 5. GIoU, phiên bản có gradient khi không chồng nhau

**Generalized IoU** thêm một số hạng phạt dựa trên box bao nhỏ nhất chứa cả
hai box (`enclosing`):

```
GIoU = IoU − (enclosing − union) / enclosing
```

Khi hai box xa nhau, `enclosing` lớn, số hạng phạt tiến về 1, GIoU tiến về −1.
Càng kéo hai box lại gần thì `enclosing` nhỏ đi và GIoU tăng, nên luôn có
gradient. Loss là `1 − GIoU`, nằm trong `[0, 2]`.

`losses.giou_loss` có một chi tiết phòng thủ: trước khi tính diện tích, nó
sắp lại góc bằng `min`/`max` để một box bị mô hình viết ngược (x_max < x_min)
vẫn có diện tích dương thay vì âm.

---

## 6. Gộp chú thích của nhiều bác sĩ

Mỗi ảnh train VinDr được **ba bác sĩ đọc độc lập**, nên một tổn thương thường
xuất hiện thành 2 hoặc 3 box gần trùng nhau. Nếu coi chúng là 3 tổn thương
khác nhau thì recall bị tính sai và mô hình bị dạy vẽ 3 box chồng lên nhau.

`vindr.fuse_boxes` làm **phân cụm tham lam theo IoU, theo từng lớp**:

1. Nhóm box theo `class_name`. Không bao giờ gộp hai lớp khác nhau.
2. Trong mỗi lớp, duyệt box từ **lớn đến nhỏ**. Box lớn làm mỏ neo cho cụm.
3. Box mới ghép vào cụm đầu tiên có một thành viên chồng nó với IoU ≥ 0,3;
   không có thì mở cụm mới.
4. Mỗi cụm thành một box đồng thuận là **trung bình cộng** tọa độ, kèm
   `votes` = số bác sĩ đồng ý.

Ví dụ ảnh `051132a778e61a86eb147c7c6f564dfe`, ba box Cardiomegaly:

```
R10  952,06  1317,80  2033,72  1723,94
R8   948,38  1267,42  2063,35  1672,18
R9   962,09  1331,01  2035,49  1624,95
─────────────────────────────────────── trung bình
     954,18  1305,41  2044,19  1673,69   votes = 3
```

**Trung bình chứ không phải hợp** (`mean_box` chứ không phải `union_box`,
dù `boxes.py` có cả hai). Hợp sẽ phình box ra bằng phần tử lớn nhất của cả
ba, còn trung bình là ước lượng tốt nhất của ranh giới thật.

Đây là dạng đơn giản của **Weighted Boxes Fusion**, bỏ trọng số confidence vì
bác sĩ không cho điểm tin cậy. Ở mức ảnh, `majority_labels` làm việc tương
tự cho nhãn: giữ nhãn mà hơn nửa số bác sĩ đồng ý.

Kết quả trên tập validation: 5.561 box thô gộp thành 3.379 box đồng thuận
(`build_summary.json`).

---

## 7. Box dưới dạng token văn bản

Mô hình ngôn ngữ chỉ sinh token. Để nó sinh box, box phải thành chuỗi:

```
<loc_332_588_794_783>
```

Đây là cách của Pix2Seq và PaLI-Gemma, nhưng có một khác biệt quan trọng.
PaLI-Gemma thêm 1024 token `<loc0000>` … `<loc1023>` vào từ vựng. Repo này
**không thêm token nào**, vì paper nói rõ "không sửa kiến trúc". Thay vào đó
toạ độ được viết bằng **chữ số thường**, và Gemma tách mỗi chữ số thành một
token riêng (`data.digit_token_ids` kiểm tra điều này lúc khởi động):

```
'<' 'loc' '_' '3' '3' '2' '_' '5' '8' '8' '_' '7' '9' '4' '_' '7' '8' '3' '>'
```

Hai yêu cầu để cách này hoạt động:

- **Độ rộng cố định.** `format_loc(box, width=3)` đệm số 0 bên trái, nên
  `<loc_007_012_450_999>` luôn đúng 4 nhóm × 3 chữ số, 12 token chữ số. Toạ độ
  pixel gốc (`691` so với `1375`) không có tính chất này; đặt `loc_format: pixel`
  thì loss box tự tắt.
- **Tìm được vị trí 12 token đó trong chuỗi.** `prompts.build_target` trả về
  vị trí ký tự của span, `data.MedGemmaCollator._locate_digits` dùng
  `offset_mapping` của tokenizer để đổi sang chỉ số token. Không tìm đủ đúng
  12 token thì mẫu đó bỏ qua phần loss box, không giám sát sai chỗ.

Chiều ngược lại, `boxes.extract_locs` dùng regex `LOC_RE` lấy mọi span
`<loc_a_b_c_d>` trong văn bản mô hình sinh ra. Regex cho phép số âm, để output
hỏng lộ ra thành box sai thay vì bị bỏ qua im lặng.

---

## 8. Hồi quy box khả vi qua phân phối chữ số

Đây là ý tưởng CV đáng chú ý nhất của repo, và là cách hiện thực "IoU-based
regression" mà paper chỉ mô tả bằng một câu.

Vấn đề: mô hình sinh token rời rạc, `argmax` không có đạo hàm, nên không thể
lấy box mô hình viết ra rồi tính IoU rồi lan truyền ngược.

Giải pháp trong `losses.SoftBoxGIoULoss`:

1. Tại mỗi trong 12 vị trí chữ số, lấy logits của mô hình, **chỉ giữ 10 token
   `'0'`…`'9'`** rồi softmax lại. Mô hình được tự do đặt xác suất ở token khác,
   nhưng chỉ chữ số mang nghĩa toạ độ.
2. **Chữ số kỳ vọng** `e = Σ p(d) · d`, là hàm khả vi của logits. Nếu mô hình
   phân vân giữa 3 và 4 thì e ≈ 3,5.
3. Ghép 3 chữ số kỳ vọng thành toạ độ: `100·e₀ + 10·e₁ + e₂`, chia 999 để về
   thang `[0, 1]`.
4. Bốn toạ độ thành một **soft box**, tính `1 − GIoU` với box đúng.

Toàn bộ chuỗi này khả vi từ loss về tới logits, nên không cần đầu hồi quy.

Một chi tiết dễ sai: `gather_digit_logits` lấy logits ở vị trí **i − 1** cho
chữ số ở nhãn i, vì mô hình nhân quả dự đoán token kế tiếp.

Giới hạn: biểu diễn theo hàng trăm, chục, đơn vị không "mượt" hoàn toàn.
Mô hình phân vân giữa `299` và `300` có kỳ vọng chữ số hàng trăm là 2,5, hàng
chục 4,5, đơn vị 4,5, ra khoảng 300, vẫn hợp lý, nhưng ở biên của hàng trăm
gradient có thể nhiễu. Thực nghiệm cho thấy chấp nhận được.

---

## 9. Loss đa nhiệm

```
L_total = L_VQA + λ · L_bbox        λ = 0,5
```

- `L_VQA`: cross-entropy chuẩn trên token của câu trả lời. Prompt, token ảnh
  và padding bị che bằng nhãn `−100` để mô hình không được thưởng vì học
  thuộc câu hỏi.
- `L_bbox`: soft GIoU ở mục 8, chỉ trên các mẫu tìm được 12 token chữ số.

`train.MultiTaskTrainer.compute_loss` ghép hai thứ qua `multitask_loss`, và
log riêng `bbox_loss` để theo dõi phần hình học có hội tụ không. Cần log
riêng vì `L_VQA` lớn hơn nhiều, nếu chỉ nhìn tổng thì không biết phần box
đang học hay đang đứng yên.

Đặt `loss.bbox_loss: none` trong config để chạy ablation chỉ cross-entropy.

---

## 10. Mô hình thị giác–ngôn ngữ

MedGemma-4B-it gồm ba phần, và repo đối xử khác nhau với từng phần:

| Phần | Vai trò | Repo làm gì |
| --- | --- | --- |
| **SigLIP vision tower** | mã hoá ảnh 896 × 896 thành 256 token thị giác | **đóng băng** |
| **Multi-modal projector** | chiếu token thị giác vào không gian từ của Gemma | **đóng băng** |
| **Gemma 3 language model** | đọc token ảnh + câu hỏi, sinh câu trả lời | gắn LoRA |

Token ảnh là 256 vị trí trong `input_ids` được đánh dấu bằng token đặc biệt
`<image>`; `data._image_token_ids` tìm id của chúng để che khỏi nhãn.

`attn_implementation: eager` vì Gemma 3 khuyến nghị thế; với ảnh 256 token và
vision tower 27 lớp thì ma trận attention khá lớn, là lý do mục 11 phải cẩn
thận khi đóng băng.

---

## 11. LoRA, QLoRA và đóng băng vision tower

**LoRA** thêm vào mỗi ma trận trọng số W một cặp ma trận nhỏ A·B hạng thấp
(r = 16) và chỉ học A, B. Trọng số gốc giữ nguyên. Paper: r = 16, α = 32,
dropout 0,1, chỉ trên 4 ma trận attention của language model, ra 8,9M tham
số, 0,21% mô hình. Config mặc định của repo gắn thêm 3 ma trận MLP, ra 29,8M
(0,69%); bỏ `gate_proj, up_proj, down_proj` để khớp paper.

**QLoRA**: khi `load_in_4bit: true`, trọng số gốc lượng tử hoá NF4 4-bit để
vừa card 16 GB, còn adapter LoRA vẫn ở fp16. Trên card ≥ 24 GB loader tự bỏ
lượng tử hoá vì không cần.

**Đóng băng vision tower** là quyết định CV quan trọng: paper chỉ thích nghi
phía ngôn ngữ, giữ nguyên cách SigLIP nhìn ảnh. `train.load_model` đặt
`requires_grad = False` cho mọi tham số có `vision_tower` hoặc
`multi_modal_projector` trong tên. Có một cái bẫy: peft ghép `target_modules`
theo hậu tố, nên `q_proj` cũng khớp các lớp attention trong SigLIP và âm thầm
mở băng lại. `modeling.language_side_targets` giải tên đầy đủ và loại hẳn các
module thuộc vision tower trước khi đưa cho peft.

---

## 12. Chấm detection: TP, FP, FN, ghép box, mIoU

Chấm một ảnh: có danh sách box dự đoán và danh sách box thật, cần đếm:

- **TP**: dự đoán trúng một box thật (IoU ≥ 0,3)
- **FP**: dự đoán không trúng box nào
- **FN**: box thật không được dự đoán nào trúng

Rồi Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 là trung bình điều hoà.

Trước khi đếm, dự đoán phải **về cùng hệ toạ độ với ground truth**:
`evaluate.to_pixel_space` đổi từ `norm1000` hoặc `resized` về pixel gốc bằng
kích thước của đúng ảnh đó. Chấm nhầm hệ là IoU bằng 0 toàn bộ.

Repo có **hai cách ghép** box dự đoán với box thật, chọn bằng `eval.match`:

| Cách | Hàm | Quy tắc | Khi nào dùng |
| --- | --- | --- | --- |
| `any` (mặc định) | `match_any` | dự đoán là TP nếu chồng **bất kỳ** box thật nào; box thật là FN chỉ khi **không** dự đoán nào chạm nó | đúng mô tả Mục 3.2 của paper |
| `greedy` | `greedy_match` | ghép **1-1** theo IoU giảm dần; dự đoán thứ hai trên cùng tổn thương thành FP | quy ước detection chuẩn, nghiêm hơn paper |

Khác biệt thực tế: với `any`, hai dự đoán chồng lên cùng một tổn thương đều là
TP, và TP + FN không bằng số box thật. Với `greedy`, TP + FN luôn bằng số box
thật. Chuyển từ `greedy` sang `any` thay đổi điểm đáng kể, nên repo ghi rõ
cách nào đang dùng trong output.

Hai cách tính IoU trung bình:

- **mIoU(TP)**, Bảng 5: trung bình IoU chỉ trên các cặp đã ghép thành công.
  Đo "khi trúng thì trúng khít đến đâu", không phạt box trượt.
- **mean IoU (all preds)**, Bảng 6: trung bình IoU tốt nhất của **mọi** dự
  đoán, kể cả trượt. Thấp hơn và trung thực hơn.

Bảng 6 còn tính **theo từng ảnh**: ảnh được coi là "tốt" nếu dự đoán tốt nhất
của nó đạt IoU ≥ 0,5, "chấp nhận được" nếu ≥ 0,3.

**Trần recall.** Mỗi ảnh có trung bình 8,4 box thật nhưng chỉ khoảng 4 câu
hỏi, mỗi câu một box. Mô hình hoàn hảo cũng chỉ đạt recall khoảng 0,47.
Chi tiết trong EVALUATION.md.

---

## 13. Phân loại đa nhãn từ văn bản

Bảng 4 là một bài **phân loại đa nhãn 14 lớp** nhưng nhãn dự đoán phải
**trích từ văn bản**, không có đầu phân loại.

`evaluate.mentioned` làm việc đó: tìm các dạng viết của từng bệnh
(`PATHOLOGY_SYNONYMS`, ví dụ "enlarged heart" cho Cardiomegaly), và **bỏ qua
mention bị phủ định** như "no pleural effusion" bằng cửa sổ 40 ký tự trước
mention, reset khi gặp dấu chấm hoặc "but".

Ground truth của một ảnh là tập bệnh mà bác sĩ đã **vẽ box**, không phải nhãn
cấp ảnh. Chấm theo micro-average trên (ảnh × 14 lớp). Accuracy được in ra
nhưng không đáng tin vì TN áp đảo; F1 là số để so sánh.

---

## 14. Chia tập phân tầng theo ảnh

Hai nguyên tắc CV khi chia train/val:

- **Chia theo ảnh, không theo QA pair.** Một ảnh có 3–5 câu hỏi; nếu chia theo
  câu hỏi thì cùng một ảnh vừa ở train vừa ở val, mô hình thuộc ảnh và điểm
  val ảo. `make_splits` gán `split` cho `image_id` rồi mọi QA pair đi theo ảnh.
- **Phân tầng theo lớp hiếm nhất.** `stratify_key` lấy bệnh hiếm nhất có trên
  ảnh làm khoá. Keying theo bệnh phổ biến nhất thì Atelectasis (0,1%) và
  Consolidation (0,3%) có thể rơi hết vào train và val không bao giờ gặp.

Seed 42 cố định, nhưng paper không công bố seed nên số box val chênh 1,6% so
với paper là nhiễu chia tập, không phải lỗi.

---

## 15. Vẽ box lên canvas

`visualize.py` dựng Hình 2 của paper: ground truth xanh lá, mô hình gốc vàng,
mô hình fine-tune đỏ. Hai việc CV ở đây:

- **Đưa mọi box về cùng một canvas.** Ground truth ở pixel gốc, dự đoán ở
  `norm1000`, còn ảnh trên đĩa 224 × 224 được phóng ×3 cho dễ nhìn.
  `boxes.to_canvas(box, space, w, h, canvas_w, canvas_h)` nhận hệ của box và
  đổi thẳng ra pixel canvas, nên không bao giờ phải nhớ "đã đổi chưa".
- **Ghi IoU cạnh mỗi box dự đoán**, là IoU tốt nhất với một box thật, để nhìn
  hình là biết box đó trúng hay trượt.

---

## 16. Oracle test: chứng minh bộ chấm đúng trước khi tin điểm

Nguyên tắc: trước khi chấm mô hình, **chấm chính đáp án**. `oracle_predictions`
đem `gt_finding` và `gt_location` của từng QA pair giả làm dự đoán.

```bash
python -m vindr_cxr_vqa.evaluate --oracle --split val
```

Nếu precision box không ra 1,0 thì lỗi nằm ở bộ chấm (parse `<loc>`, đổi hệ
toạ độ, ghép box), không phải mô hình. Recall oracle không bằng 1,0 và đó
chính là trần ở mục 12.

Chạy oracle với `--box-source published` còn cho thấy điểm trong DATA_NOTES:
box công bố ghép sai lớp nhưng vẫn là box thật trên ảnh, nên vẫn ghép được
với **một** box thật nào đó. Bộ chấm không phân biệt lớp khi ghép, nên lỗi
nhãn–box của dataset **không hiện ra ở Bảng 5**. Chỉ Bảng 4 và việc nhìn hình
mới lộ ra.

---

## Những gì repo cố tình không dùng

Để tránh hiểu nhầm khi so với pipeline detection thông thường:

| Không dùng | Lý do |
| --- | --- |
| Anchor, NMS, confidence score | mô hình không phải detector; box là văn bản, mỗi câu một box |
| mAP theo COCO | paper dùng Precision/Recall/F1 ở một ngưỡng IoU, không có confidence để vẽ đường PR |
| Augmentation ảnh (flip, crop) | flip ngang đổi trái–phải, sai về giải phẫu; crop làm toạ độ chuẩn hoá sai |
| Fine-tune vision tower | paper giữ nguyên SigLIP; mở ra tốn ~4 GiB attention mỗi lớp |
| Token `<loc>` đặc biệt kiểu PaLI-Gemma | paper yêu cầu không sửa kiến trúc hay từ vựng |
