# Hệ Thống Dịch Máy Văn Bản Pháp Luật Anh – Việt (`en-vi-legal-mt`)

Bài tập lớn môn **Xử lý Ngôn ngữ Tự nhiên** — Xây dựng hệ thống dịch máy **toàn bộ văn bản pháp luật hai chiều** (**Anh → Việt** và **Việt → Anh**) chạy hoàn toàn **local**, không gọi API bên ngoài, tuân thủ nghiêm ngặt giới hạn mỗi mô hình **`≤ 3B` tham số**.

> **Lưu ý cho nhóm trước khi nộp bài (Mốc Freeze — 09/01/2027):** Các vị trí có nhãn `[CẬP NHẬT SAU FREEZE]` bên dưới cần điền đường dẫn Hugging Face công khai chính thức, phiên bản thư viện khóa (`==`) và bảng kết quả cuối cùng trước khi đóng gói `.zip`.

---

## 1. Tổng quan & Đặc điểm kỹ thuật

* **Bài toán:** Dịch toàn bộ tài liệu pháp luật thuộc **7 lĩnh vực** (`Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`), bảo toàn chính xác quyền và nghĩa vụ của từng chủ thể, điều kiện/ngoại lệ, thuật ngữ nhất quán, số liệu, thời hạn, ký hiệu văn bản (`.../NĐ-CP`, `.../QH15`), tham chiếu giữa các điều khoản và cấu trúc bố cục/Markdown gốc.
* **Kiến trúc mô hình (`≤ 3.00B` tham số):**
  * **Mô hình chính (1 mô hình 2 chiều thống nhất):** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số) tinh chỉnh bằng **QLoRA** (4-bit NF4 trên Kaggle T4/P100 với `fp16=True`, completion-only loss masking, `max_seq_len=3072` filter-drop) và **đã gộp (merge) adapter vào mô hình gốc FP16** trước khi đăng công khai lên Hugging Face.
  * **Ưu điểm trên máy local Windows (RTX 3050 6GB VRAM):** Trọng số FP16 chỉ ~3.1 GB VRAM, nạp 1 lần duy nhất cho cả hai chiều dịch với `attn_implementation="sdpa"`, length-sorted **Dynamic Token-Budget Batching** (`padding_side="left"`), giải mã tất định (`do_sample=False`).
  * **Thuật ngữ & Cấu trúc:** Kết hợp **Static Legal Glossary 2 chiều** (`data/glossary/legal_glossary.json`), chuẩn hóa **Unicode NFC** toàn tuyến và bộ cắt/ghép chia sẻ (`src/chunker.py`) bảo toàn Quốc hiệu 2 cột, `Article/Điều` tăng đơn điệu và hậu xử lý tất định.
* **Nhóm thực hiện (3 thành viên):**
  * **Thành viên 1:** `[Điền họ tên & MSSV]` — Dữ liệu, Splits, Alignment, Glossary tĩnh, Augmentation, Baseline NMT & `src/eval_metrics.py`.
  * **Thành viên 2:** `[Điền họ tên & MSSV]` — Prompt Builder, Benchmark SLM, QLoRA Fine-tuning & Ablation, Merge FP16, Hugging Face Release & Clean-Machine Test.
  * **Thành viên 3:** `[Điền họ tên & MSSV]` — Core Chunker, `inference.py` tối ưu 1 pha, `src/eval.py`, `public_test_submission.csv`, Báo cáo PDF & Đóng gói.

---

## 2. Cấu trúc thư mục dự án

```text
en-vi-legal-mt/
├── inference.py                     # Điểm chạy suy luận chuẩn đề bài (đặt tại thư mục gốc)
├── public_test_submission.csv       # Kết quả 50 văn bản Public Test (UTF-8, đặt tại thư mục gốc)
├── requirements.txt                 # Danh sách & phiên bản thư viện Python
├── README.md                        # Tài liệu hướng dẫn cài đặt, cấu hình & chạy hệ thống
├── config/
│   └── inference_config.json        # Cấu hình siêu tham số suy luận riêng từng chiều (en2vi, vi2en)
├── scripts/
│   └── download_models.py           # Tải checkpoint công khai từ Hugging Face vào ./models/
├── data/
│   ├── raw/                         # Dữ liệu gốc (en-vi-train.csv, en-vi-public_test.csv)
│   ├── splits/                      # train_split.csv, val_split.csv, val_fast.csv, train_aligned_base.csv, public_test.csv
│   ├── glossary/                    # legal_glossary.json (bảng thuật ngữ & modals 2 chiều theo 7 lĩnh vực)
│   └── augmented/                   # aug_bidirectional.csv + data_card.md (nguồn, phương pháp, cách dùng)
├── src/
│   ├── split_data.py                # Chia 90/10 phân tầng theo category (seed=42) + chuẩn hóa Unicode NFC
│   ├── chunker.py                   # Tách cấu trúc lõi (split_structural_units + split_markdown_chunks) & hậu xử lý
│   ├── aligner.py                   # Căn chỉnh song song En↔Vi từ chunker.py + lọc chất lượng + subsampling
│   ├── glossary.py                  # Tra cứu Glossary tĩnh 2 chiều (load_glossary, match_glossary_for_chunk)
│   ├── prompt_builder.py            # Module dựng prompt duy nhất dùng chung cho train & inference
│   ├── train_qlora.py               # Pipeline fine-tune QLoRA hai chiều trên Kaggle
│   ├── eval_metrics.py              # Metric Terminology Correctness, Consistency & Legal Auto Accuracy
│   └── eval.py                      # Đánh giá tổng hợp 5 tiêu chí (SacreBLEU, Time, Peak VRAM/RAM, Human Rubric)
├── notebooks/
│   ├── eda_and_align.ipynb          # EDA đo phân bố token thật & spot-check căn chỉnh
│   ├── baseline_nmt.ipynb           # Baseline Encoder-Decoder NMT (vinai-translate-v2 / EnViT5)
│   └── train_bidirectional.ipynb    # Notebook Kaggle gọi src/train_qlora.py
├── models/                          # Chứa trọng số mô hình đã tải từ Hugging Face (không nén vào .zip)
└── report/
    └── Final_Report.pdf             # Báo cáo tổng hợp cuối cùng
```

---

## 3. Yêu cầu môi trường & Cài đặt

### 3.1. Môi trường đã kiểm thử
* **Hệ điều hành:** Windows 10/11 (khuyến nghị bật UTF-8 trên PowerShell)
* **Python:** `3.12.10`
* **GPU khuyến nghị:** NVIDIA GPU ≥ 6 GB VRAM (đã tối ưu & đo kiểm trên **RTX 3050 6GB VRAM**, CUDA 12.x)

### 3.2. Các bước cài đặt (Windows PowerShell)

```powershell
# 1. Bật chế độ UTF-8 tránh lỗi cp1252 khi đọc/ghi tiếng Việt trên Windows
$env:PYTHONUTF8 = "1"

# 2. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt PyTorch hỗ trợ CUDA (bỏ --index-url nếu chạy CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. Cài đặt các thư viện còn lại
pip install -r requirements.txt
```

### 3.3. Phiên bản thư viện chính (`requirements.txt`)
*(Cập nhật phiên bản chính xác `==` sau khi đóng băng môi trường)*
* `torch >= 2.4.0` (CUDA 12.4)
* `transformers >= 4.46.0`
* `peft >= 0.13.0`
* `accelerate >= 1.0.0`
* `huggingface_hub >= 0.26.0`
* `sacrebleu >= 2.4.0`
* `pandas >= 2.2.0`, `scikit-learn >= 1.5.0`, `numpy >= 1.26.0`
* `psutil >= 6.0.0`, `tqdm >= 4.66.0`, `sentencepiece >= 0.2.0`, `protobuf >= 4.25.0`

---

## 4. Checkpoint Hugging Face & Cấu hình từng chiều dịch

### 4.1. Đường dẫn Checkpoint công khai (Public)
* **Hugging Face Repo:** `[CẬP NHẬT SAU FREEZE: https://huggingface.co/<username>/<repo-name>]`
* **Mô hình gốc (Base Model):** `Qwen/Qwen2.5-1.5B-Instruct`
* **Trạng thái trọng số:** **Đã gộp (Merged FP16)** hoàn chỉnh vào mô hình gốc (không cần nạp adapter riêng).
* **Tổng số tham số:** **`1,543,714,304`** (~1.54B `≤ 3.00B`).

### 4.2. Tải mô hình vào `./models/`

```powershell
python scripts/download_models.py
```

Sau khi tải xong, thư mục `./models/` chứa trực tiếp các tệp: `config.json`, `model*.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`.

### 4.3. Cấu hình suy luận theo từng chiều (`config/inference_config.json`)

| Tham số | Chiều Anh → Việt (`en2vi`) | Chiều Việt → Anh (`vi2en`) | Ghi chú |
| :--- | :---: | :---: | :--- |
| Kiểu dữ liệu & Attention | `float16` + `sdpa` | `float16` + `sdpa` | Nạp 1 lần dùng chung cả 2 chiều |
| `max_chunk_tokens` | `1024` | `1024` | Bảo toàn Quốc hiệu, `Article/Điều`, khoản |
| `length_ratio` (`max_new_tokens` động) | `1.6` (cap `1800`, `+64`) | `1.4` (cap `1600`, `+64`) | Cắt nhanh chunk ngắn, chống sinh lặp |
| `max_batch_tokens` / `max_batch_size` | `2560` / `16` | `2560` / `16` | Dynamic Token-Budget Batching (`padding_side="left"`) |
| `do_sample` / `repetition_penalty` | `false` / `1.0` | `false` / `1.0` | Giải mã tất định (Greedy decoding) |
| `max_glossary_items` | `15` | `15` | Bơm từ `data/glossary/legal_glossary.json` |

---

## 5. Hướng dẫn chạy Suy luận (`inference.py`)

### 5.1. Lệnh chạy chuẩn theo yêu cầu đề bài (không cần sửa mã nguồn)

```powershell
python inference.py --input private.csv --model_dir ./models --output predictions.csv
```

* **Đầu vào (`--input`):** Tệp CSV mã hóa UTF-8 (hỗ trợ cả `utf-8-sig` có BOM), gồm cột `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`. Chương trình tự động chuẩn hóa Unicode NFC và **dịch độc lập từng cột có nội dung** (cột thiếu hoặc ô `NaN` trả về chuỗi rỗng `""`).
* **Đầu ra (`--output`):** Tệp CSV mã hóa UTF-8 (`lineterminator="\n"`, quoting chuẩn an toàn với Markdown nhiều dòng), giữ nguyên thứ tự & `sample_id`, gồm đúng 3 cột:
  ```csv
  sample_id,vi_prediction,en_prediction
  ```
  *(trong đó `vi_prediction` là bản dịch **Anh → Việt**, `en_prediction` là bản dịch **Việt → Anh**).*

### 5.2. Chạy tạo `public_test_submission.csv`

```powershell
# Chạy suy luận trên 50 văn bản Public Test
python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv

# Kiểm định nhanh định dạng tệp kết quả (đúng 50 bản ghi, UTF-8, không NaN, không đảo cột)
python -c "import pandas as pd; ref=pd.read_csv('data/splits/public_test.csv', encoding='utf-8-sig'); sub=pd.read_csv('public_test_submission.csv', encoding='utf-8'); assert list(sub.columns)==['sample_id','vi_prediction','en_prediction']; assert len(sub)==50; assert (sub['sample_id'].values==ref['sample_id'].values).all(); assert sub['vi_prediction'].notna().all() and sub['en_prediction'].notna().all(); print('SUBMISSION VALID 100%!')"
```

---

## 6. Quy trình Tái lập Dữ liệu, Huấn luyện & Đánh giá

### 6.1. Chia dữ liệu & Chuẩn hóa Unicode NFC (Zero Data Leakage)

```powershell
python src/split_data.py
```

* Chia `en-vi-train.csv` (854 cặp) tỷ lệ **90/10** (`seed=42`, phân tầng theo cột `category` gồm 7 lĩnh vực) → `data/splits/train_split.csv` (~768 cặp), `data/splits/val_split.csv` (~86 cặp), `data/splits/val_fast.csv` (21 cặp = 3 × 7 lĩnh vực) và chuẩn hóa `data/splits/public_test.csv` (50 cặp).

### 6.2. Căn chỉnh song song & Tăng cường dữ liệu nội tại

```powershell
python src/aligner.py
```

* **Nguồn & phương pháp tăng cường dữ liệu:** Được tạo **100% nội tại** từ `data/splits/train_split.csv` (giao rỗng tuyệt đối với `val_split.csv` và `public_test.csv`, không gọi API ngoài), gồm các mức `clause`/`section` (`data/splits/train_aligned_base.csv` cho Run 1) và `doc` + `clause`/`section` + cửa sổ gộp 2–3 điều khoản `window` (`data/augmented/aug_bidirectional.csv` cho Run 2), lọc theo tỷ lệ `vi_chars/en_chars ∈ [0.62, 1.45]` và tổng độ dài `≤ 3072` tokens.
* Chi tiết đầy đủ nguồn dữ liệu, quy trình lọc và thống kê xem tại: `data/augmented/data_card.md`.

### 6.3. Huấn luyện QLoRA 2 chiều (Kaggle T4×2 / P100)

```bash
# Run 1: LoRA Base (1 epoch, subsampled, fp16, completion-only loss)
python src/train_qlora.py --data_path data/splits/train_aligned_base.csv --output_dir outputs/run1 --epochs 1 --max_seq_len 3072

# Run 2: LoRA + Intrinsic Augmentation + Static Glossary (glossary dropout 15-20%)
python src/train_qlora.py --data_path data/augmented/aug_bidirectional.csv --output_dir outputs/run2 --use_glossary --glossary_dropout 0.15 --epochs 1 --max_seq_len 3072
```

*(Chi tiết chạy trên Kaggle xem trong `notebooks/train_bidirectional.ipynb`; Baseline NMT xem trong `notebooks/baseline_nmt.ipynb`.)*

### 6.4. Đánh giá đủ 5 tiêu chí + Peak VRAM/RAM + Human Rubric

```powershell
# Chấm tự động (SacreBLEU, Terminology Correctness, Consistency, Legal Auto Accuracy, Time & Peak Memory)
python src/eval.py --pred val_preds_run2.csv --ref data/splits/val_split.csv --glossary data/glossary/legal_glossary.json --output eval_run2.json

# Xuất 21 đoạn trích đại diện (~1.500 ký tự/đoạn, phân tầng 7 lĩnh vực) cho Human Rubric
python src/eval.py --pred val_preds_run2.csv --ref data/splits/val_fast.csv --glossary data/glossary/legal_glossary.json --export_rubric_samples 21 --excerpt_chars 1500 --output rubric_sheet.csv
```

---

## 7. Tóm tắt kết quả thực nghiệm `[CẬP NHẬT SAU FREEZE]`

| Hệ thống | SacreBLEU (En→Vi) | SacreBLEU (Vi→En) | Term Correctness | Term Consistency | Legal Auto Acc | Avg Time (s/doc) | Peak VRAM (MB) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline NMT (`vinai-translate-v2`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Zero-shot SLM (`Qwen2.5-1.5B`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Run 1 (`LoRA Base`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Run 2 (`+ Aug & Static Glossary` — Final) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## 8. Tài liệu liên quan

* Báo cáo chi tiết: `report/Final_Report.pdf`
* Hồ sơ dữ liệu tăng cường: `data/augmented/data_card.md`
* Đặc tả kỹ thuật dự án: `specs/001-en-vi-legal-mt/spec.md`
