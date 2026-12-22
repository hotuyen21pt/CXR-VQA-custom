# Giao thức chấm — tái hiện arXiv:2511.00504v2 và dùng làm baseline

Tài liệu này ghi lại **cách repo chấm Bảng 4, 5, 6**, căn cứ vào câu nào
trong paper, và chỗ nào là quyết định của repo vì paper không nói. Mọi model
(MedGemma gốc, bản fine-tune, hay một biến thể thêm layer mới) đều phải chấm
bằng đúng giao thức này thì các con số mới so được với nhau.

Một lệnh chấm cho mọi model:

```bash
python -m vindr_cxr_vqa.evaluate --pred <preds>.jsonl --split val --out eval_val_<tag>.json
python -m vindr_cxr_vqa.results --base eval_val_base.json --ft eval_val_<tag>.json --split val
```

## 1. Dữ liệu và split

**Ảnh nào được dùng.** Cuộc thi `vinbigdata-chest-xray-abnormalities-detection`
có 15,000 ảnh train có nhãn và 3,000 ảnh test không nhãn (bỏ qua). Trong
15,000 ảnh train (đếm từ `annotations_train.csv`):

| | Số ảnh |
|---|---|
| Chỉ "No finding" (bình thường) | 10,478 |
| Có ít nhất 1 box bệnh | 4,522 |
| — trong đó có câu hỏi VQA (`data_v1.json`) | **4,394** |
| — có box nhưng bác sĩ khác ghi "No finding", không có câu hỏi | 128 |

Chỉ 4,394 ảnh có câu hỏi và câu trả lời. Ảnh bình thường và 128 ảnh bất đồng
không có câu hỏi; dùng chúng thì phải tự sinh câu hỏi, tức là tăng cường dữ
liệu, mà paper không làm. Vì vậy baseline dùng đúng 4,394 ảnh như paper. Ảnh
lấy từ DICOM gốc của cuộc thi (`kaggle_dicom_subset.ipynb`).

| | Số ảnh | Nguồn |
|---|---|---|
| train | 3,735 | Bảng 3 của paper |
| val | 659 (5,561 box) | Bảng 3; paper ghi 5,471 box |
| test | 300, **nằm trong val** | Bảng 3 |

- `data_v1.json` (HuggingFace `Dangindev/VinDR-CXR-VQA`) **không có split**,
  paper chỉ cho số lượng. Repo chia ngẫu nhiên có phân tầng theo bệnh, seed
  cố định (`configs/default.yaml: split`), ra đúng 3,735 / 659 / 300. Không
  thể khớp từng ảnh với paper vì tác giả không công bố danh sách.
- 3,735 + 659 = 4,394 là toàn bộ bản công bố, nên test 300 bắt buộc là tập
  con của val.
- Val có 5,561 box thô, paper ghi 5,471 (lệch 1.6%). Không có box trùng và
  không lớp nào có đúng 90 box, nên chưa giải thích được.

**Dùng split nào:**
- **So với paper**: val 659 ảnh — paper chỉ báo cáo trên val.
- **So các biến thể của bạn với nhau** khi có chọn ngưỡng hay siêu tham số:
  chọn trên val trừ test (359 ảnh), báo cáo trên **test 300**. Chọn trên val
  rồi báo cáo trên val là lạc quan.

## 2. Bảng 4 — VQA (text-based lesion classification)

**Paper viết** (Mục 3.2): *"we evaluate text-based lesion classification
using Accuracy, Precision, Recall, and F1 score on the validation set (659
images, 5,471 ground-truth bounding boxes)"*. Không nói đơn vị đếm và đáp án là
gì. Cột Accuracy in đúng bằng F1 (0.558 / 0.624).

**Repo chấm (số chính, `vqa_lesion`)**: theo từng câu hỏi.
- Mỗi câu hỏi nói về một bệnh (`gt_finding`).
- Dự đoán = mọi bệnh trong 14 bệnh mà câu trả lời nhắc tới (không bị phủ
  định), tính trên cả câu trả lời.
- Nhắc đúng bệnh được hỏi → **TP**; không nhắc → **FN**; mỗi bệnh khác được
  nhắc → **FP**.
- Cộng dồn trên mọi câu của split (micro). P và R tính trên **cùng một bộ
  TP/FP/FN**.

**Vì sao chọn cách này**: trong 14 cách có P và R cùng hệ quy chiếu mà repo đã
thử (theo ảnh hoặc câu; đáp án là bệnh được hỏi, bệnh có box, hoặc nhãn cấp
ảnh; chấm cả câu hoặc bỏ "Reasoning:"), đây là cách gần số của paper nhất. Nó
cũng là cách hiểu trực tiếp của "lesion classification" trong VQA.

**Không cách nào cùng hệ quy chiếu tái hiện đúng P .471 / R .926 của paper.**
R ≈ .93 chỉ đạt được khi đáp án là bệnh được hỏi, mà khi đó gộp theo ảnh thì
P chỉ .27–.35. Cặp số của paper chỉ ra được khi P so với mọi bệnh có box còn R
so với bệnh được hỏi (`vqa_hybrid`). Dòng đó được in kèm, ghi "reference
only", để đặt cạnh số paper — không dùng làm số chính vì P và R khác đáp án,
và R gần như cho không (câu hỏi đã nêu tên bệnh).

**Trần của cách chấm**: chính câu trả lời mẫu của dataset (`--oracle`) đạt
P .694, R 1.000, F1 .819 — câu trả lời mẫu cũng nhắc các bệnh khác.

## 3. Bảng 5 — phát hiện box

**Paper viết**: *"TP if it overlaps any ground-truth box with IoU ≥ 0.3,
otherwise FP. Missed ground-truth boxes are FN … mIoU computed over TPs only."*

**Repo chấm** (`detection`) đúng câu chữ: mỗi box dự đoán của một ảnh so với
mọi box thô của bác sĩ trên ảnh đó (`--gt-source raw`, `match: any`), không xét
nhãn bệnh. mIoU chỉ trên TP.

## 4. Bảng 6 — định vị theo ảnh

**Paper viết**: *"on a per-image basis … proportion of validation images
achieving at least one prediction with IoU ≥ 0.5 … and IoU ≥ 0.3 … plus mean
IoU over all predictions."*

**Repo chấm** (`localization`) đúng câu chữ.

**Lưu ý**: bảng này dễ đạt điểm. In 4 box cố định cho mọi ảnh đã được 29.7% /
53.9%. Muốn biết box có trúng đúng bệnh được hỏi không, xem thêm `grounding`
(box của câu trả lời có trúng box đã sửa của chính bệnh đó không; luôn
chấm với box đã sửa, kể cả khi train bằng box công bố).

## 5. Cấu hình train của baseline so với paper

| | Paper (Mục 3.1) | Repo (`configs/default.yaml`) |
|---|---|---|
| Model | MedGemma-4B-it | như paper |
| LoRA | r 16, alpha 32, dropout 0.1, attention (8.9M tham số) | như paper: `q/k/v/o_proj`, vision tower đóng băng |
| Tối ưu | AdamW, lr 2e-5, wd 0.01, batch hiệu dụng 16, 3 epoch | như paper; trên GPU nhỏ đổi batch × accum nhưng giữ 16 |
| Loss | L_VQA + 0.5 · L_bbox | như paper (`lambda_bbox: 0.5`, soft-IoU) |
| Box dùng để train | Bản công bố | như paper: `box_source: published` |
| Tăng cường dữ liệu | Không | Không |
| Zero-shot ("Pretrained") | MedGemma gốc, không adapter | như paper (bước baseline trong notebook train) |

Khác biệt không tránh được:

| | Paper | Repo | Lý do |
|---|---|---|---|
| Toạ độ trong câu trả lời | Không nói | `norm1000` (`<loc_xxx_xxx_xxx_xxx>` 0–999) | L_bbox cần độ rộng số cố định |
| Độ chính xác số | fp16, không lượng tử, A6000 48 GB | 4-bit trên GPU < 20 GB (Kaggle T4) | phần cứng |
| Lưu checkpoint | Mỗi epoch | Mỗi 100 bước trên Kaggle | phiên Kaggle bị cắt sau 12 giờ |
| Ảnh | Không nói | PNG từ DICOM gốc, cạnh dài 1024 | 224 px quá nhỏ so với đầu vào 896 |
| Danh sách ảnh val | Không công bố | Chia lại theo seed, cùng số lượng | — |

Những thay đổi so với baseline nên làm thành ablation, báo cáo riêng: train
trên box đã sửa (`box_source: fixed`), thêm LoRA cho MLP (`gate/up/down_proj`).

## 6. Khi thêm layer / phương pháp mới

1. Giữ nguyên `data/processed/` (split), `configs/default.yaml: eval` và
   `evaluate.py`.
2. Sinh prediction cùng định dạng JSONL (`sample_id`, `image_id`,
   `prediction`), toạ độ `norm1000`.
3. Báo cáo Bảng 4 `vqa_lesion`, Bảng 5 `detection`, Bảng 6 `localization`;
   kèm `grounding` nếu phương pháp nhắm vào việc chỉ đúng chỗ.
4. Ghi rõ model được train trên ảnh nào (`image_source.json` cạnh adapter).
