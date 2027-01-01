# Kế Hoạch Phân Công Công Việc Chi Tiết — Dự Án Dịch Máy Văn Bản Pháp Luật Anh – Việt

> **Phiên bản v3 (Đã tinh gọn & hiệu chỉnh thực tế theo độ dài dữ liệu và ngân sách GPU)** — đối chiếu đầy đủ yêu cầu đề bài, ràng buộc `≤ 3.00B` tham số nghiêm ngặt, dữ liệu thật `en-vi-train.csv` / `en-vi-public_test.csv`, tối ưu cho **Windows, Python 3.12, GPU RTX 3050 6GB VRAM** và quỹ thời gian thực tế còn lại (**02/01/2027 → 12/01/2027**).

---

## 1. Tổng quan bài toán, Ràng buộc kỹ thuật & Phân vai

* **Bài toán:** Xây dựng hệ thống dịch máy **toàn bộ văn bản pháp luật** hai chiều (**Anh → Việt** và **Việt → Anh**) thuộc 7 lĩnh vực pháp luật.
* **Yêu cầu chất lượng:** Thể hiện chính xác quyền và nghĩa vụ của từng chủ thể, điều kiện và ngoại lệ; giữ nhất quán thuật ngữ pháp lý xuyên suốt toàn văn bản; bảo toàn nguyên vẹn số liệu, thời hạn, ký hiệu văn bản, tham chiếu giữa các điều khoản và cấu trúc Markdown gốc.
* **Dữ liệu thực tế:** 1.004 cặp tài liệu thuộc 7 lĩnh vực trong cột `category` (`Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`):
  * `en-vi-train.csv`: **854 cặp** (~96.7 MB, **6 cột**: `sample_id, category, english_path, vietnamese_path, english_markdown, vietnamese_markdown`).
  * `en-vi-public_test.csv`: **50 cặp** (~5.68 MB, **đã có sẵn dạng CSV 6 cột trong file zip**, không cần bước chuyển Excel hay `openpyxl`).
  * **Private Test (ẩn):** Tệp `private.csv` mã hóa UTF-8, gồm `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`.
  * **Đặc thù & độ dài thực tế (cơ sở thiết kế hệ thống):**
    * **Văn bản rất dài:** Trung vị **29k ký tự EN / 26k ký tự VI** (~4.302 từ EN / 5.512 từ VI), P90 đạt **111k / 96k ký tự**, max lên tới **597k / 544k ký tự**.
    * **Hệ quả trực tiếp:** Toàn bộ tập train hai chiều ước tính **~40–50 triệu token/epoch** (quá sức chạy nhiều epoch trên Kaggle T4); riêng `public_test.csv` phải sinh **~1,4 triệu output tokens** (nếu không đo tốc độ sớm sẽ có rủi ro cao về tiêu chí *Inference Time* và thời gian chạy nộp bài).
    * **Cấu trúc văn bản:** Chủ yếu là công văn pháp luật **căn lề khoảng trắng** (Quốc hiệu – Tiêu ngữ 2 cột), **ngắt dòng cứng ~100 ký tự/dòng**, rất ít tiêu đề `#` (`3/854` bài), **`0/854` bài có bảng pipe `|...|`**, `208/854` bài tiếng Việt in đậm `**Điều X.**`, `81/854` bài không chia `Điều/Article`, và `59/854` bài tiếng Việt chứa **Unicode NFD**.
* **Ràng buộc bắt buộc từ đề bài:**
  * Mỗi mô hình có tối đa **3 tỷ tham số (`≤ 3.000.000.000` tham số)**.
  * Được phép dùng mô hình huấn luyện trước, tinh chỉnh (khuyến nghị LoRA trên Kaggle, gộp adapter vào mô hình gốc trước khi đăng công khai lên Hugging Face) và tăng cường dữ liệu (**nếu có augment phải nộp kèm dữ liệu đã tạo và mô tả rõ nguồn, phương pháp tạo, cách sử dụng khi huấn luyện**).
  * Hệ thống chạy hoàn toàn **local**, không gọi API bên ngoài.
* **Mốc thời gian cứng:**
  * **Hạn nộp bài (`.zip` trên Canvas):** `23:59 ngày 12/01/2027` *(mục tiêu nội bộ nộp trước `20:00` để có 4 giờ đệm)*.
  * **Bảo vệ vấn đáp:** `14/01/2027`.
* **Tài nguyên của nhóm:** 3 tài khoản Kaggle miễn phí (~30 giờ GPU T4×2 / P100 mỗi tuần/tài khoản, lưu ý **chỉ hỗ trợ `fp16`, không hỗ trợ `bf16` gốc**, giới hạn ổ đĩa ~20 GB) và máy cá nhân **Windows, Python 3.12, GPU RTX 3050 6GB VRAM**.

### Bảng phân vai 3 mảng cân bằng (đã điều chuyển Baseline NMT & metric thuật ngữ sang TV1)

| Vai trò | Họ và tên | Mảng phụ trách chính | Tài nguyên GPU chính |
| :--- | :--- | :--- | :--- |
| **Thành viên 1 (TV1)** | `[Điền tên]` | **Dữ liệu, Alignment, Glossary tĩnh, Augmentation, Baseline NMT & Metric thuật ngữ**: `src/split_data.py`, EDA đo token thật, `src/aligner.py` *(gọi chung logic cắt từ `chunker.py`)*, `legal_glossary.json` + `src/glossary.py` (chỉ Glossary tĩnh), `aug_bidirectional.csv` + `data_card.md`, **`notebooks/baseline_nmt.ipynb`** *(chuyển từ TV3)*, **`src/eval_metrics.py`** *(Terminology & Legal Auto Accuracy — chuyển từ TV3)*, đồng chấm Human Rubric & viết `report/part1_data_glossary.md` | Local CPU + Kaggle #3 (chạy Baseline NMT & benchmark `vinai-translate`) |
| **Thành viên 2 (TV2)** | `[Điền tên]` | **Benchmark SLM, Huấn luyện QLoRA 2 chiều (2 Run lõi), Merge FP16 & Checkpoint HF**: `src/prompt_builder.py`, benchmark tốc độ/chất lượng `Qwen` (Ngày 2–3), Baseline SLM Zero-shot, `src/train_qlora.py` (lấy mẫu con phân tầng, 1 epoch/Run), chạy **2 vòng Ablation lõi** trên Kaggle, merge LoRA trên base FP16, kiểm định `≤ 3.00B`, đăng Hugging Face Public, `config/inference_config.json`, đồng chấm Human Rubric, viết `report/part2_modeling_ablation.md` & **Clean-Machine Test** trên `.zip` cuối | Kaggle #1 & Kaggle #2 |
| **Thành viên 3 (TV3)** | `[Điền tên]` | **Chunker lõi, `inference.py` tối ưu 1 pha, Khung `eval.py`, Sinh Submission sớm & Đóng gói**: `src/chunker.py` *(hoàn thiện v1 sớm Ngày 2 để TV1 dùng chung)* + hậu xử lý, `inference.py` (1 pha batching tối ưu cho RTX 3050 6GB), `src/eval.py` (SacreBLEU + gọi `eval_metrics.py` của TV1 + Time/Peak VRAM/RAM + xuất Rubric đoạn trích), `scripts/download_models.py`, **sinh `public_test_submission.csv` sớm (Ngày 8–9)**, `README.md`, `requirements.txt`, ghép `Final_Report.pdf` & đóng gói `.zip` | GPU local RTX 3050 6GB VRAM |

> [!TIP]
> **Vì sao điều chuyển Baseline NMT & `src/eval_metrics.py` sang TV1?**
> Ở bản cũ, TV1 rảnh sau Ngày 4 trong khi TV3 ôm cả pipeline suy luận, toàn bộ 5 metric, Baseline NMT, README, PDF lẫn đóng gói. Chuyển Baseline NMT (phục vụ luôn vòng benchmark mô hình Ngày 2–3) và phần metric thuật ngữ/pháp lý (gắn trực tiếp với `legal_glossary.json` do TV1 tạo) sang TV1 giúp tải 3 người cân bằng suốt 11 ngày.

---

## 2. Chiến lược chọn Mô hình (Benchmark trước khi khóa) & Đáp ứng 5 tiêu chí

Thay vì khóa cứng mô hình ngay khi chưa đo tốc độ thực tế trên **RTX 3050 6GB** (với ~1,4 triệu output tokens trên `public_test.csv`), nhóm dành **Ngày 2–3** để chạy benchmark nhanh trên **~10 bài đại diện trích từ `val_fast.csv`** và quyết định theo **cả SacreBLEU lẫn tốc độ (giây/tài liệu)**:

* **Phương án mặc định (Ưu tiên #1 — 1 mô hình SLM 2 chiều):** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số) hoặc `Qwen/Qwen3-1.7B` (~**1.72B**, bắt buộc `enable_thinking=False`).
  * Trọng số FP16 chỉ ~3.1–3.5 GB VRAM → chạy mượt trên RTX 3050 6GB không cần 4-bit; tận dụng tín hiệu song ngữ hai chiều; nạp 1 lần duy nhất trong `inference.py`.
  * **Điều kiện chốt:** Tốc độ batching thực tế trên RTX 3050 6GB cho phép chạy xong 50 bài `public_test.csv` trong ngưỡng chấp nhận được (mục tiêu ≤ 3–4 giờ).
* **Phương án dự phòng tốc độ cao (Encoder-Decoder NMT chuyên dụng):** `vinai/vinai-translate-en2vi-v2` + `vinai/vinai-translate-vi2en-v2` (~**611M/mô hình**, kiến trúc `mBART-large-50`, mỗi chiều 1 mô hình — hoàn toàn hợp lệ vì đề quy định *"mỗi mô hình ≤ 3B"*).
  * Nhanh hơn LLM tự hồi quy nhiều lần, ít bị lặp chữ hay thêm lời dẫn, fine-tune trên Kaggle rất rẻ; đồng thời dùng làm **Baseline NMT** so sánh trong báo cáo. *(Lưu ý bắt buộc: mô hình dịch câu/đoạn ngắn nên sau khi unwrap hard-wrap phải tách đoạn/câu `≤ 256` tokens, không đưa chunk 1.024 tokens.)*
  * **Điều kiện kích hoạt:** Nếu benchmark Ngày 2–3 cho thấy họ `Qwen` chạy quá chậm trên RTX 3050 6GB (hoặc chất lượng kém hơn rõ so với `vinai-translate-v2`), chuyển sang fine-tune Seq2Seq `vinai-translate-v2` trên cặp đoạn ngắn (không dùng `prompt_builder.py` kiểu Causal LM; lưu 2 thư mục `./models/en2vi` và `./models/vi2en`, nạp tuần tự theo cột để giữ Peak VRAM rất thấp).
* **Các lựa chọn CHỦ ĐỘNG LOẠI BỎ để tránh quá sức:**
  * Loại `Qwen2.5-3B-Instruct` (~3.09B > 3.00B — vi phạm trần tham số).
  * Loại `Gemma-2-2B-it`, `Run 2b`, `Back-translation` (không đủ quỹ GPU Kaggle và không tạo thêm giá trị cốt lõi).
  * Loại **Dynamic Per-Document Glossary & Suy luận 2 Pha** (trích cặp dịch từ đầu ra LLM bằng regex quá mong manh và phình độ phức tạp ở 4 module; **Static Glossary** + dịch theo chunk lớn đã đủ đảm bảo cả Terminology Correctness lẫn Consistency).

### Ánh xạ 5 tiêu chí đánh giá (+ Peak Memory) sang giải pháp gọn, thực chiến

| Tiêu chí đánh giá | Giải pháp kỹ thuật & Cách đo lường | Phụ trách |
| :--- | :--- | :--- |
| **1. Translation Quality (`SacreBLEU`)** | Fine-tune LoRA/QLoRA 2 chiều (lấy mẫu con phân tầng, 1 epoch/Run, 2 Run lõi). Đo bằng `sacrebleu` trên `val_fast.csv` (vòng trung gian) và full `val_split.csv` (mốc chốt, chạy song song Kaggle `T4×2`), in rõ tokenizer (`intl` cho Vi, `13a` cho En) và signature. | TV2 & TV3 |
| **2. Terminology Correctness** | Xây dựng **Glossary pháp lý tĩnh 2 chiều** (`legal_glossary.json`, 150–400 mục chất lượng theo 7 lĩnh vực + modals) từ `train_split.csv`, bơm top-K mục xuất hiện trong chunk vào prompt khi train & inference. Đo tỷ lệ khớp thuật ngữ đích trong `src/eval_metrics.py`. | TV1 & TV2 |
| **3. Terminology Consistency** | Dùng **Glossary tĩnh thống nhất** (mọi chunk trong cùng tài liệu cùng nhận 1 ánh xạ duy nhất cho thuật ngữ xuất hiện) kết hợp kích thước chunk lớn bảo toàn trọn điều khoản/cụm điều khoản. Đo độ nhất quán ánh xạ 1-1 cho các thuật ngữ lặp ≥ 2 lần trong cùng tài liệu (`src/eval_metrics.py`). | TV1 & TV3 |
| **4. Legal Translation Accuracy** | **(a)** Bảng chuẩn hóa động từ tình thái & điều kiện/ngoại lệ trong Glossary (*shall/must/may/shall not/unless/notwithstanding/provided that*); **(b)** Đo tự động tỷ lệ bảo toàn số liệu, ngày/thời hạn, ký hiệu văn bản (`.../NĐ-CP`), modals/ngoại lệ và cấu trúc Markdown (`src/eval_metrics.py`); **(c)** **Human Rubric** chấm thủ công bởi 3 thành viên trên **đoạn trích đại diện 1.000–2.000 ký tự** từ 14–21 tài liệu phân tầng đủ 7 lĩnh vực (thang 1–5). | TV1, TV2 & TV3 |
| **5. Inference Time & Peak Memory** | Nạp 1 mô hình FP16 + SDPA (hoặc 2 model NMT tuần tự nếu kích hoạt dự phòng); **suy luận 1 pha** với length-sorted **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072`, `logits_to_keep = 1`, `padding_side = "left"`), `max_new_tokens` động, `do_sample = False`. Đo giây/tài liệu, **Peak GPU VRAM** (`max_memory_allocated` & `max_memory_reserved`) và **Peak CPU RAM** (`psutil` RSS — không dùng `tracemalloc`). | TV3 |

---

## 3. Giao ước chung bắt buộc (Interface Contract)

Cả 3 thành viên chốt thống nhất 5 quy ước dưới đây tại **Mốc 1 (Cuối Ngày 3 — `03/01/2027`)**:

### 3.1. Cấu trúc thư mục dự án (thống nhất duy nhất)

```text
en-vi-legal-mt/
├── inference.py                     # Đặt ở thư mục gốc, chạy trực tiếp theo CLI đề bài
├── public_test_submission.csv       # Đặt ở thư mục gốc (sinh sớm ở Ngày 8–9)
├── requirements.txt                 # Khóa rõ phiên bản thư viện (không cần openpyxl)
├── README.md                        # Hướng dẫn cài đặt, link HF, cấu hình từng chiều, lệnh chạy
├── config/
│   └── inference_config.json        # Siêu tham số suy luận riêng cho từng chiều (en2vi, vi2en)
├── scripts/
│   └── download_models.py           # Tải checkpoint HF công khai thẳng vào ./models/
├── data/
│   ├── raw/                         # en-vi-train.csv, en-vi-public_test.csv (hoặc đặt ở thư mục gốc)
│   ├── splits/                      # train_split.csv, val_split.csv, val_fast.csv (21 bài), public_test.csv, train_aligned_base.csv (Run 1)
│   ├── augmented/                   # aug_bidirectional.csv + data_card.md (bắt buộc nếu augment)
│   └── glossary/                    # legal_glossary.json (bảng ánh xạ tĩnh 2 chiều theo 7 lĩnh vực)
├── src/
│   ├── split_data.py                # Chia train/val phân tầng theo cột category (seed=42) + chuẩn hóa NFC
│   ├── chunker.py                   # 2 tầng: split_structural_units (cho aligner) + split_markdown_chunks (cho inference) + hậu xử lý
│   ├── aligner.py                   # Gọi split_structural_units() để căn chỉnh song song En↔Vi → train_aligned_base.csv (7 cột)
│   ├── glossary.py                  # Tra cứu Glossary tĩnh 2 chiều (gọn 2 hàm, không Dynamic Glossary)
│   ├── prompt_builder.py            # Module dựng prompt DUY NHẤT dùng chung cả train & inference
│   ├── train_qlora.py               # Pipeline fine-tune QLoRA nhận config qua CLI (hỗ trợ subsampling, 1 epoch)
│   ├── eval_metrics.py              # Metric Terminology Correctness, Consistency & Legal Auto Accuracy (TV1)
│   └── eval.py                      # Khung đánh giá tổng hợp: SacreBLEU + gọi eval_metrics + Time/Memory + Rubric (TV3)
├── notebooks/
│   ├── eda_and_align.ipynb          # EDA đo token thật, spot-check alignment & augmentation (TV1)
│   ├── baseline_nmt.ipynb           # Baseline NMT & benchmark vinai-translate-v2 / EnViT5 (TV1)
│   └── train_bidirectional.ipynb    # Notebook Kaggle gọi src/train_qlora.py (TV2)
├── models/                          # Chứa trực tiếp checkpoint đã merge FP16 (hoặc /en2vi, /vi2en nếu dùng NMT)
└── report/
    ├── part1_data_glossary.md       # Phần viết của TV1
    ├── part2_modeling_ablation.md   # Phần viết của TV2
    ├── part3_system_eval.md         # Phần viết của TV3
    └── Final_Report.pdf             # Báo cáo tổng hợp cuối cùng xuất PDF
```

### 3.2. Quy ước chống rò rỉ dữ liệu & đồng bộ Train–Inference

* **Tập Validation cố định:** Chia 854 cặp trong `en-vi-train.csv` tỷ lệ **90/10** (`seed=42`, phân tầng trực tiếp theo cột `category`) thành `train_split.csv` (~768 cặp) và `val_split.csv` (~86 cặp). Trích thêm `val_fast.csv` (**21 tài liệu = 3 bài × 7 lĩnh vực**, ngắn–vừa–dài) bên trong `val_split.csv` để chạy benchmark/đánh giá nhanh và trích đoạn chấm Human Rubric.
  * **Chuẩn hóa Unicode NFC ở cả 4 điểm:** `split_data.py`, `glossary.py`, `inference.py` (đầu vào & đầu ra), và `eval.py`.
  * **Cấm tuyệt đối** đưa bất kỳ mẫu nào từ `val_split.csv` hoặc `public_test.csv` vào Glossary hay Augmentation.
* **Một nguồn sự thật cho Logic cắt (`src/chunker.py` — 2 tầng):**
  * **Tầng 1 (`split_structural_units`):** Chỉ tách thuần theo cấu trúc văn bản (Preamble Quốc hiệu, `Article|Điều` tăng đơn điệu kèm `article_num`, fallback `Chương/I./1./a)/\n\s*\n`) — **không gộp/tách theo ngưỡng token**. `src/aligner.py` (TV1) gọi tầng 1 cho cả EN & VI để tránh lệch ranh giới chunk do chênh lệch số token giữa hai ngôn ngữ.
  * **Tầng 2 (`split_markdown_chunks`):** Gọi tầng 1 rồi mới gộp đơn vị ngắn / tách đơn vị vượt `max_chunk_tokens=1024` cho `inference.py` (TV3).
* **Một nguồn sự thật cho Prompt (`src/prompt_builder.py`):** Cả `src/train_qlora.py` (TV2) và `inference.py` (TV3) bắt buộc import cùng hàm dựng prompt từ `src/prompt_builder.py`.

### 3.3. Quy ước CLI, cấu hình `./models` & CSV Markdown nhiều dòng

* **Lệnh CLI bắt buộc của `inference.py` (không sửa mã nguồn khi chấm):**
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
* **Chuẩn cấu trúc `./models/`:** Chứa trực tiếp toàn bộ file mô hình đã gộp (`config.json`, `model*.safetensors`, `tokenizer*.json`, `generation_config.json`) nếu dùng 1 model Qwen (hoặc `./models/en2vi` & `./models/vi2en` nếu kích hoạt nhánh dự phòng NMT). `download_models.py` tự tải đúng cấu trúc vào `./models/`.
* **Quy chuẩn mã hóa UTF-8 & Multiline Markdown CSV:**
  * Đọc CSV bằng `encoding="utf-8-sig"`, ghi CSV bằng `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`).
  * Kiểm tra số bản ghi bằng `len(pd.read_csv(...)) == 50`, không dùng `wc -l`.
* **Xử lý an toàn mọi kịch bản cột của `private.csv`:**
  * Luôn giữ nguyên thứ tự và giá trị `sample_id`, đúng 3 cột: `sample_id,vi_prediction,en_prediction` (`vi_prediction` = Anh → Việt, `en_prediction` = Việt → Anh).
  * Chỉ có `english_markdown` → dịch `vi_prediction`, `en_prediction = ""`; chỉ có `vietnamese_markdown` → dịch `en_prediction`, `vi_prediction = ""`; có ô rỗng/`NaN` → dịch độc lập từng ô có nội dung, ô trống trả `""`.

---

## 4. Lộ trình thực hiện thực tế (Ngày 2 → Ngày 14: `02/01 → 14/01/2027`)

*(Ghi chú: Đã hết Ngày 01/01 nên toàn bộ nhịp làm việc bắt đầu tính từ sáng Ngày 2 — dời Mốc 1 sang Cuối Ngày 3, sinh sớm `public_test_submission.csv` ở Ngày 8–9.)*

| Giai đoạn | Thời gian | TV1 (Data / Align / Glossary / NMT / Metrics) | TV2 (Prompt / Benchmark SLM / QLoRA / HF) | TV3 (Chunker / Inference / Eval / Đóng gói) | Mốc đồng bộ (Sync Gate) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GĐ 0: Thông pipeline & Benchmark chốt Model** | **Ngày 2–3**<br>*(02–03/01)* | Chạy `split_data.py` (sáng Ngày 2), EDA đo token thật, chạy **Baseline NMT (`vinai-translate-v2` / `EnViT5`)** trên Kaggle #3, viết **`src/aligner.py` v1** *(gọi `chunker.py` của TV3)* xong cuối Ngày 3 | Chốt `src/prompt_builder.py`, kiểm tra `≤ 3.00B`, chạy **benchmark tốc độ & BLEU** (`Qwen2.5-1.5B` vs `Qwen3-1.7B` vs NMT của TV1) trên 10 bài `val_fast` + Baseline Zero-shot | Hoàn thiện **`src/chunker.py` v1 ngay Ngày 2** (để TV1 import vào `aligner.py`), dựng `inference.py` v1 + khung `src/eval.py` v1, **đo tốc độ token/giây thật trên RTX 3050 6GB** | **Mốc 1 (Cuối Ngày 3):** Chốt splits, **chốt backbone chính thức** (theo cả BLEU lẫn tốc độ), `chunker.py` + `aligner.py` v1 + `inference.py` v1 chạy thông |
| **GĐ 1: Dữ liệu, Metric & 2 Run Ablation lõi** | **Ngày 4–7**<br>*(04–07/01)* | Hoàn thiện `legal_glossary.json`, `src/glossary.py` (tĩnh), `aug_bidirectional.csv` (subsampled trong trần token) + `data_card.md` *(bàn giao TV2 cuối Ngày 5)*; viết **`src/eval_metrics.py`** (Ngày 6–7) | Viết `src/train_qlora.py`, chạy **Run 1 (`LoRA Base`, 1 epoch, subsampled)** trên Ngày 4–5, chạy **Run 2 (`+ Glossary & Window Aug`, 1 epoch)** trên Ngày 6–7 bằng Kaggle #1 & #2 | Hoàn thiện hậu xử lý trong `chunker.py`, tối ưu `inference.py` 1 pha (token-budget batching, `left-padding`, `psutil` RSS, checkpoint tạm), tích hợp `eval_metrics.py` vào `src/eval.py` | **Mốc 2 (Cuối Ngày 7):** Có bảng kết quả Baseline NMT vs Zero-shot vs Run 1 vs Run 2 trên `val_fast` & full `val_split` (Kaggle `T4×2`), chọn checkpoint thắng cuộc |
| **GĐ 2: Merge HF, Submission sớm & Rubric** | **Ngày 8–9**<br>*(08–09/01)* | Hỗ trợ phân tích lỗi dữ liệu/thuật ngữ & chấm **Human Rubric** (đoạn trích 1–2k ký tự, 14–21 mẫu) | Merge FP16 trên base model (Ngày 8), kiểm định `≤ 3B`, đăng **HF Public**, chốt `config/inference_config.json`, chấm **Human Rubric** | Tải HF vào `./models/` bằng `download_models.py`, **sinh sớm `public_test_submission.csv` (Ngày 8–9)**, chạy 4 mock biên `private.csv`, chấm **Human Rubric** | **Mốc Freeze (Cuối Ngày 9):** Đóng băng HF, code, `requirements.txt` và đã có sẵn **`public_test_submission.csv` dự phòng hợp lệ** |
| **GĐ 3: Báo cáo, Clean-Machine Test & Nộp bài** | **Ngày 10–12**<br>*(10–12/01)* | Viết `report/part1_data_glossary.md` (cuối Ngày 10) + kiểm tra chéo `public_test_submission.csv` (Ngày 11) | Viết `report/part2_modeling_ablation.md` (cuối Ngày 10) + chạy **Clean-Machine Test** độc lập trên `.zip` cuối (Ngày 11–12) | Hoàn thiện `README.md`, `requirements.txt`, viết `report/part3_system_eval.md` (cuối Ngày 10), ghép `Final_Report.pdf` (Ngày 11), đóng gói `.zip` sạch | **Nộp Canvas (Trước `20:00` 12/01):** Hoàn tất checklist & nộp `.zip` (đệm 4 giờ trước hạn `23:59`) |
| **GĐ 4: Tập vấn đáp** | **Ngày 13–14**<br>*(13–14/01)* | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | **Bảo vệ vấn đáp (`14/01/2027`)** |

---

## 5. Phân công chi tiết theo 3 mảng cân bằng

### Mảng 1 — Thành viên 1: Dữ liệu, Alignment, Glossary tĩnh, Augmentation, Baseline NMT & Metric thuật ngữ

**Phạm vi tự chủ:** Chất lượng dữ liệu đầu vào, EDA đo token thật, căn chỉnh song song & subsampling, Glossary tĩnh 2 chiều, tăng cường dữ liệu nội tại, Baseline NMT và module chấm điểm thuật ngữ/pháp lý.

#### 5.1.1. Chia dữ liệu phân tầng & EDA đo token thật (`Sáng Ngày 2`)
- [ ] Viết `src/split_data.py`:
  * Đọc trực tiếp `en-vi-train.csv` và `en-vi-public_test.csv` (hỗ trợ tìm ở thư mục gốc hoặc `data/raw/`; **không cần `openpyxl`** vì public test đã là CSV 6 cột).
  * Chuẩn hóa **Unicode NFC** cho cả `english_markdown` và `vietnamese_markdown` ngay khi xuất split (xử lý dứt điểm `59/854` bài tiếng Việt NFD).
  * Dùng trực tiếp cột **`category`** làm `domain` (đủ 7 lĩnh vực), chia `en-vi-train.csv` tỷ lệ 90/10 (`seed=42`, phân tầng) → `train_split.csv` (~768 cặp), `val_split.csv` (~86 cặp), và trích `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**, ngắn–vừa–dài).
  * Xuất `data/splits/public_test.csv` chuẩn UTF-8 NFC (kiểm tra `len(pd.read_csv(...)) == 50`).
- [ ] Thực hiện EDA song ngữ trên `notebooks/eda_and_align.ipynb`:
  * Đo **số token thật** (`mean`, `median`, `P90`, `P95`, `P99`, `max`, **tổng token toàn tập train & public test**) theo tokenizer của `Qwen2.5-1.5B-Instruct` → gửi ngay cho TV2 & TV3 để tính ngân sách subsampling và ước lượng thời gian suy luận chính xác (thay cho ước lượng ký tự thô).
  * Tính tỷ lệ `vi_tokens / en_tokens` để TV3 chốt `length_ratio` động trong `inference_config.json`.

#### 5.1.2. Baseline NMT & Benchmark ứng viên Encoder-Decoder (`Ngày 2–3`, chuyển từ TV3)
- [ ] Trên **Kaggle #3**, viết `notebooks/baseline_nmt.ipynb` chạy **`vinai/vinai-translate-en2vi-v2` + `vinai/vinai-translate-vi2en-v2`** (~611M/chiều, `mBART-large-50`, hoặc `EnViT5-base` ~275M):
  * Unwrap các dòng ngắt cứng ~100 ký tự trong cùng đoạn văn (ngăn bởi `\n\s*\n`, trừ phần Quốc hiệu 2 cột), **sau đó tách thành từng đoạn ngắn/câu `≤ 256` tokens** để dịch theo batch rồi ghép lại theo `\n\n` gốc (không đưa nguyên chunk 1.024 tokens vào `vinai-translate-v2`).
  * Đo trên **10 bài của `val_fast.csv`** ngay Ngày 2–3 (cả SacreBLEU lẫn giây/tài liệu) để so sánh trực tiếp với `Qwen` của TV2 tại **Mốc 1 (Cuối Ngày 3)**, rồi chạy đủ `val_split.csv` làm Baseline NMT cho báo cáo.

#### 5.1.3. Căn chỉnh song song dùng chung tầng 1 `chunker.py` (`src/aligner.py` — `Ngày 3`)
> [!IMPORTANT]
> **Đường găng của dự án:** TV2 không thể chạy Run 1 nếu chưa có dữ liệu cắt song song vì văn bản quá dài. TV1 **import trực tiếp `split_structural_units()` (tầng 1 của `src/chunker.py` do TV3 bàn giao Ngày 2)** để xây `src/aligner.py` bản v1 xong ngay **cuối Ngày 3** mà không bị lệch ranh giới chunk EN–VI.

- [ ] Gọi `split_structural_units()` từ `src/chunker.py` cho cả phía EN và VI của `train_split.csv`, ghép cặp 1-1 theo `article_num` / Preamble / vị trí tương ứng; nếu cặp điều khoản nào vượt trần `3072` tokens thì tách nhỏ đồng thời cả 2 bên theo khoản (`1., 2.`).
- [ ] Lọc chất lượng: bỏ cặp rỗng, cặp chỉ có tiêu đề, cặp lệch chữ số/mã hiệu, cặp có tỷ lệ `vi_chars / en_chars` ngoài **`[0.62, 1.45]`** và cặp vượt **`src_tokens + tgt_tokens + 350 > 3072`**.
- [ ] **Xuất tập Run 1 thống nhất schema (`data/splits/train_aligned_base.csv`):** Dùng **đúng 7 cột y hệt `aug_bidirectional.csv`** (`aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text`, với `granularity` là `"clause"`/`"section"`), lấy mẫu con phân tầng đều 7 lĩnh vực (**~10–20% số chunk sạch**, khoảng 3.000–6.000 cặp/chiều ≈ 6–12M tokens/epoch) để TV2 chạy gọn **1 epoch trong 3–5 giờ trên Kaggle T4**. Manual spot-check ≥ 20 cặp (mục tiêu ≥ 95%).

#### 5.1.4. Glossary tĩnh 2 chiều, Augmentation nội tại & `src/eval_metrics.py` (`Ngày 4–7`)
- [ ] Xây dựng **Glossary pháp lý tĩnh 2 chiều** từ `train_split.csv` (150–400 mục chất lượng phân nhóm 7 lĩnh vực + bảng chuẩn hóa động từ tình thái/điều kiện/ngoại lệ) lưu tại `data/glossary/legal_glossary.json`.
- [ ] Viết `src/glossary.py` gọn sạch chỉ gồm **2 hàm contract** (`load_glossary`, `match_glossary_for_chunk`) — chuẩn hóa NFC đầu vào, tránh khớp nhầm `"may"` với tháng `"May"`, giới hạn `max_items=15`. *(Đã cắt bỏ Dynamic Per-Document Glossary.)*
- [ ] Tạo `data/augmented/aug_bidirectional.csv` (chỉ từ `train_split.csv`, giao rỗng với `val_split.csv`, giới hạn ngân sách token tổng cho Run 2 để 1 epoch vẫn chạy gọn trên Kaggle T4): kết hợp cặp ngắn nguyên văn (`doc`), cặp điều khoản từ `aligner.py` (`clause`/`section`) và cửa sổ gộp 2–3 điều khoản liên tiếp (`window`, thỏa `<= 3072` tokens). *(Đã cắt bỏ `backtrans`.)*
- [ ] Viết `data/augmented/data_card.md` (5 mục bắt buộc theo đề bài) và bàn giao TV2 cuối Ngày 5.
- [ ] **(Chuyển từ TV3, Ngày 6–7)** Viết `src/eval_metrics.py` cung cấp các hàm đo chuẩn hóa NFC:
  * `compute_terminology_correctness(sources, preds, glossary, direction)`
  * `compute_terminology_consistency(sources, preds, glossary, direction)` *(công thức tất định: lọc thuật ngữ nguồn lặp `c_src >= 2` trong tài liệu, tính `min(c_tgt, c_src) / c_src` trung bình macro, kèm tỷ lệ biến thể chiếm đa số `max_variant_count / total_variant_count` nếu có đồng nghĩa)*
  * `compute_legal_auto_accuracy(sources, preds, direction)` (bảo toàn modals/ngoại lệ, số liệu, ngày/thời hạn, ký hiệu văn bản, số tiêu đề/dòng bảng).
- [ ] Đồng chấm **Human Rubric** (đoạn trích 1–2k ký tự), viết `report/part1_data_glossary.md` (cuối Ngày 10) và kiểm tra chéo `public_test_submission.csv` (Ngày 11).

**Tiêu chí hoàn thành (DoD — TV1):**
* Đủ `data/splits/{train_split,val_split,val_fast,public_test}.csv` chuẩn NFC, phân tầng theo `category`.
* Đủ `notebooks/baseline_nmt.ipynb` + dự đoán Baseline NMT.
* Đủ `src/aligner.py` (dùng chung `chunker.py`), `data/glossary/legal_glossary.json`, `src/glossary.py` (2 hàm), `data/augmented/aug_bidirectional.csv` + `data_card.md`, `src/eval_metrics.py`.
* Hoàn tất phần chấm Rubric, `report/part1_data_glossary.md` và kiểm tra chéo submission.

---

### Mảng 2 — Thành viên 2: Benchmark SLM, Huấn luyện QLoRA 2 chiều (2 Run lõi), Merge FP16 & HF

**Phạm vi tự chủ:** Thiết kế Prompt dùng chung, benchmark SLM vs NMT, huấn luyện QLoRA theo ngân sách GPU thực tế (2 Run lõi), gộp trọng số FP16, phát hành Hugging Face Public và kiểm thử máy sạch.

#### 5.2.1. Chốt Prompt Contract, Benchmark tốc độ/chất lượng & Zero-shot (`Ngày 2–3`)
- [ ] Viết `src/prompt_builder.py` (3 hàm dùng chung train & inference: `build_messages`, `build_training_example`, `format_prompt` — bỏ hoàn toàn `doc_memory`; tự động tắt `enable_thinking=False` nếu dùng `Qwen3`).
- [ ] Xác nhận tham số `assert sum(p.numel() for p in model.parameters()) <= 3_000_000_000`.
- [ ] Phối hợp TV1 & TV3 chạy **benchmark nhanh trên 10 bài `val_fast.csv`** (`Qwen2.5-1.5B-Instruct`, `Qwen3-1.7B` vs `vinai-translate-v2` của TV1) → chốt backbone chính thức tại **Mốc 1 (Cuối Ngày 3)**.
- [ ] Chạy **Baseline SLM Zero-shot** trên `val_fast.csv` (và full `val_split.csv` trên Kaggle `T4×2`).

#### 5.2.2. Xây dựng Pipeline QLoRA & Chạy 2 vòng Ablation lõi (`Ngày 4–7`)
- [ ] Viết `src/train_qlora.py` (nhận config qua CLI, có tham số `--max_samples` / `--seed` hỗ trợ subsampling) và `notebooks/train_bidirectional.ipynb`:
  * **Cấu hình Kaggle T4/P100:** 4-bit NF4, **`fp16=True` / `bf16=False`**, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`, `save_total_limit=2`, **`max_seq_len=3072` (filter-drop mẫu vượt trần, cấm `truncation`)**.
  * **Completion-only loss masking** (`labels = -100` cho phần prompt + Glossary).
  * **Ngân sách train thực tế:** Mỗi Run huấn luyện **1 epoch** trên tập lấy mẫu con phân tầng (~6–12M tokens/epoch, chạy gọn 3–5 giờ trên Kaggle T4), cân bằng đều `en2vi` và `vi2en`.
- [ ] Chạy **2 vòng Ablation lõi** (nạp cùng 1 hàm loader 7 cột cho cả `train_aligned_base.csv` và `aug_bidirectional.csv`; dùng `val_fast.csv` để kiểm tra nhanh; dùng **Kaggle `T4×2` song song 2 GPU** để chấm full `val_split.csv` ở Mốc 2):
  1. **Run 1 (`LoRA Base` — Ngày 4–5):** Fine-tune 2 chiều trên `data/splits/train_aligned_base.csv` (subsampled, 1 epoch).
  2. **Run 2 (`LoRA + Glossary & Window Aug` — Ngày 6–7):** Fine-tune kết hợp `aug_bidirectional.csv` + **Static Glossary Prompting** (kèm **15–20% glossary dropout**, 1 epoch).
  3. **Đối chiếu tách tác động Glossary (0 phút train thêm):** Dùng chính checkpoint **Run 2** suy luận trên `val_fast.csv` (21 bài) ở 2 chế độ **`Run 2 (WITHOUT glossary)`** vs **`Run 2 (WITH glossary)`** để tách bạch đóng góp của Static Glossary vs Augmentation khi vấn đáp.
  *(Nếu kích hoạt nhánh dự phòng `vinai-translate-v2`, TV2 chuyển sang fine-tune Seq2Seq trên cặp đoạn ngắn cho cả 2 chiều, không dùng `prompt_builder.py` kiểu Causal LM.)*

#### 5.2.3. Merge FP16, Đăng Hugging Face Public & Clean-Machine Test (`Ngày 8–12`)
> [!CAUTION]
> **Không merge adapter trực tiếp lên mô hình 4-bit!** Nạp lại **mô hình gốc ở `torch.float16`**, gọi `merge_and_unload()`, rồi lưu `safetensors` + tokenizer.

- [ ] Merge FP16 checkpoint thắng cuộc (Ngày 8), chạy `assert total_params <= 3_000_000_000` và smoke test 2 chiều.
- [ ] Đăng lên **Hugging Face Public** (kiểm tra bằng trình duyệt ẩn danh), cập nhật `config/inference_config.json`.
- [ ] Đồng chấm **Human Rubric** (đoạn trích 1–2k ký tự, Ngày 8–9), viết `report/part2_modeling_ablation.md` (cuối Ngày 10).
- [ ] Chạy **Clean-Machine Test độc lập** trên tệp `.zip` cuối của TV3 (Ngày 11–12): giải nén → tạo venv → cài `requirements.txt` → `download_models.py` → chạy CLI `inference.py`.

**Tiêu chí hoàn thành (DoD — TV2):**
* Repo HF **Public** chứa checkpoint đã merge FP16 (`≤ 3.00B`), `config/inference_config.json`.
* Đủ `src/prompt_builder.py`, `src/train_qlora.py`, `notebooks/train_bidirectional.ipynb`, bảng Ablation (Zero-shot → Run 1 → Run 2).
* Hoàn tất Human Rubric, `report/part2_modeling_ablation.md` và biên bản Clean-Machine Test.

---

### Mảng 3 — Thành viên 3: Chunker lõi, `inference.py` 1 pha, Khung `eval.py`, Submission sớm & Đóng gói

**Phạm vi tự chủ:** Module cắt/ghép Markdown dùng chung, pipeline suy luận local 1 pha tối ưu tốc độ/VRAM, khung đánh giá `src/eval.py`, sinh `public_test_submission.csv` sớm, tài liệu `README.md`, ghép `Final_Report.pdf` và đóng gói `.zip`.

#### 5.3.1. Module cắt 2 tầng dùng chung & Hậu xử lý (`src/chunker.py` — `v1 Ngày 2 / Full Ngày 4–5`)
- [ ] **Hoàn thiện v1 ngay Ngày 2** gồm 2 tầng để TV1 import vào `src/aligner.py` không bị lệch ranh giới EN–VI:
  * **Tầng 1 — `split_structural_units(text)` (dùng chung cho `aligner.py`):** Tách thuần theo cấu trúc — phần mở đầu (Quốc hiệu – Tiêu ngữ 2 cột + Căn cứ), điều khoản tăng đơn điệu (`(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]` sau `\n\s*\n`, trả `article_num`), fallback `Chapter/Chương` → `I.` → `1.` → `a)` → `\n\s*\n` — **không gộp/cắt theo ngưỡng token**.
  * **Tầng 2 — `split_markdown_chunks(text, tokenizer, max_chunk_tokens=1024)` (dùng cho `inference.py`):** Gọi tầng 1 rồi gộp đơn vị ngắn / tách đơn vị vượt `max_chunk_tokens`, kèm dự phòng bảo toàn bảng pipe `|...|` và danh sách cho Private Test.
  * *(Bỏ cờ `is_definition_chunk` vì không còn suy luận 2 pha.)*
- [ ] Hoàn thiện `reconstruct_markdown` & `postprocess_translation` (cắt lời dẫn thừa, code fence ```markdown, `<think>...</think>`, cảnh báo lệch số liệu/ngày/mã văn bản/bảng).

#### 5.3.2. Tối ưu `inference.py` 1 pha & Đo tốc độ thực tế (`Ngày 2–8`)
- [ ] **Ngay Ngày 2–3:** Dựng `inference.py` v1 (chạy bằng base model trong `./models/`) và **đo tốc độ thực tế (tokens/giây & ước tính tổng thời gian cho 50 bài `public_test.csv`)** trên **RTX 3050 6GB** để cùng TV1 & TV2 chốt backbone tại Mốc 1.
- [ ] **Ngày 5–7:** Tối ưu `inference.py` 1 pha:
  * Chuẩn hóa NFC đầu vào & đầu ra; nạp 1 mô hình FP16 + `attn_implementation="sdpa"` (fallback 4-bit chỉ khi VRAM trống < 5 GB).
  * Gom chunk → gắn Static Glossary từ `src/glossary.py` → sắp xếp theo độ dài → **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072`, `logits_to_keep = 1`, **`padding_side = "left"`**), `max_new_tokens` động, `do_sample = False`, tự giảm batch khi OOM. **Cơ chế checkpoint tạm an toàn:** mặc định **TẮT resume** khi chạy lệnh chuẩn đề bài (chỉ kích hoạt khi có cờ `--resume`), file tạm gắn hash `<output>.<input_hash>.tmp.jsonl` và **tự xóa sạch ngay sau khi ghi xong `--output`**.
  * Xử lý đủ 4 kịch bản biên của `private.csv` (chỉ EN, chỉ VI, xen kẽ `NaN`, multiline Markdown có `,` và `"`).
- [ ] Viết `scripts/download_models.py` tải thẳng HF về `./models/` + in kiểm tra `total_params <= 3_000_000_000`.

#### 5.3.3. Khung `src/eval.py` gọn sạch (`Ngày 3–7`)
- [ ] `SacreBLEU` cho cả 2 chiều (`intl` cho Vi, `13a` cho En, in kèm signature).
- [ ] Import & gọi `src/eval_metrics.py` của TV1 (`Terminology Correctness`, `Terminology Consistency`, `Legal Auto Accuracy`).
- [ ] Đo **Inference Time** (giây/tài liệu) + **Peak GPU VRAM** (`max_memory_allocated` & `max_memory_reserved`) + **Peak CPU RAM** (`psutil.Process().memory_info().rss`).
- [ ] Cờ `--export_rubric_samples 21`: từ `val_fast.csv` (3 bài × 7 lĩnh vực), **tự động trích 1 đoạn đại diện ~1.000–2.000 ký tự** (2–3 điều khoản tiêu biểu chứa quyền/nghĩa vụ/ngoại lệ/số liệu) ra `rubric_sheet.csv` để 3 thành viên chấm thực tế trong 2–3 giờ (thay vì đọc 21 văn bản 29k ký tự).

#### 5.3.4. Sinh `public_test_submission.csv` sớm, `README.md`, PDF & Đóng gói `.zip` (`Ngày 8–12`)
- [ ] **Ngày 8–9 (Sinh sớm làm bài nộp dự phòng):** Tải checkpoint HF chính thức vào `./models/`, chạy kiểm thử 4 mock biên `private.csv` và chạy lệnh chính thức tạo `public_test_submission.csv` ở thư mục gốc:
  ```bash
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
- [ ] Kiểm định tự động `public_test_submission.csv` (`len == 50`, UTF-8, đúng cột `sample_id,vi_prediction,en_prediction`, không đảo cột, không `NaN`).
- [ ] Hoàn thiện `requirements.txt` (không cần `openpyxl`), `README.md`, viết `report/part3_system_eval.md` (cuối Ngày 10), ghép `report/Final_Report.pdf` (Ngày 11), đóng gói `.zip` sạch gửi TV2 chạy Clean-Machine Test và nộp Canvas **trước `20:00 ngày 12/01/2027`**.

**Tiêu chí hoàn thành (DoD — TV3):**
* `inference.py` chạy đúng lệnh đề bài không sửa code, pass 4 mock biên, đã đo tốc độ & Peak VRAM/RAM thật trên RTX 3050 6GB.
* `public_test_submission.csv` hoàn thành sớm từ Ngày 8–9 và hợp lệ 100%.
* Đủ `src/chunker.py`, `src/eval.py`, `scripts/download_models.py`, `README.md`, `requirements.txt`, `report/Final_Report.pdf` và tệp `.zip` sạch.

---

## 6. Checklist nghiệm thu, Quy cách đóng gói `.zip` & Vấn đáp

### 6.1. Checklist kiểm tra chéo trước khi nộp Canvas

- [ ] **Kiểm thử trên máy sạch (TV2 thực hiện):** Giải nén đúng file `.zip` ở thư mục mới → cài môi trường theo `README.md` → chạy `download_models.py` → chạy chính xác lệnh `python inference.py --input ... --model_dir ./models --output ...` thành công không sửa dòng code nào.
- [ ] **Kiểm thử 4 kịch bản biên của `private.csv`:** Chỉ `english_markdown`, chỉ `vietnamese_markdown`, xen kẽ `NaN`, multiline Markdown chứa `,`, `"` và `|...|`.
- [ ] **Kiểm tra ràng buộc mô hình & Hugging Face:** Repo **Public**, đã merge FP16 vào base model, `total_params <= 3_000_000_000`, ghi rõ đường dẫn & cấu hình từng chiều trong `README.md`.
- [ ] **Kiểm tra `public_test_submission.csv`:** UTF-8, ở thư mục gốc, `len(pd.read_csv(...)) == 50`, đúng thứ tự `sample_id`, đúng tiêu đề `sample_id,vi_prediction,en_prediction`, không `NaN`.
- [ ] **Kiểm tra dữ liệu tăng cường:** Có mặt `data/augmented/aug_bidirectional.csv` và `data/augmented/data_card.md`.
- [ ] **Kiểm tra `Final_Report.pdf`:** Đủ EDA token thật, benchmark chọn mô hình, Alignment/Chunking dùng chung, Static Glossary & Augmentation, Ablation (Baseline NMT vs Zero-shot vs Run 1 vs Run 2), 5 tiêu chí + Human Rubric đoạn trích 7 lĩnh vực + Peak VRAM/RAM, phân tích lỗi định tính, hạn chế & hướng phát triển.

### 6.2. Quy cách đóng gói tệp `.zip` nộp Canvas

* **BẮT BUỘC có trong `.zip`:**
  * `inference.py`, `public_test_submission.csv`, `README.md`, `requirements.txt`
  * `config/inference_config.json`, `scripts/download_models.py`
  * `src/` (`split_data.py`, `chunker.py`, `aligner.py`, `glossary.py`, `prompt_builder.py`, `train_qlora.py`, `eval_metrics.py`, `eval.py`)
  * `notebooks/` (`eda_and_align.ipynb`, `baseline_nmt.ipynb`, `train_bidirectional.ipynb`)
  * `data/splits/public_test.csv`, `data/glossary/legal_glossary.json`, `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md`
  * `report/Final_Report.pdf`
* **LOẠI TRỪ khỏi `.zip`:** `./models/` *(đã đăng Public trên HF)*, `.venv/`, `.git/`, `__pycache__/`, `.ipynb_checkpoints/`, file mock/temp/cache.

### 6.3. Phân công trọng tâm bảo vệ vấn đáp (`14/01/2027`)

| Chủ đề câu hỏi vấn đáp | Người trả lời chính | Nội dung bắt buộc nắm chắc |
| :--- | :--- | :--- |
| **Dữ liệu, Alignment dùng chung, Glossary tĩnh, Baseline NMT & Metric thuật ngữ** | **TV1** | Chia phân tầng theo `category` chống rò rỉ, lý do `aligner.py` gọi chung `chunker.py`, lọc `[0.62, 1.45]` & subsampling phân tầng, Glossary tĩnh + cách tính Terminology Correctness/Consistency & Legal Auto Accuracy |
| **Benchmark chọn Model `≤ 3B`, Prompt, QLoRA & Ablation** | **TV2** | Tiêu chí chọn backbone (BLEU vs tốc độ), loại `Qwen2.5-3B` (3.09B), subsampling 1 epoch cho Kaggle T4, completion-only loss, `fp16` trên T4/P100, merge FP16 đúng chuẩn và diễn giải Ablation Zero-shot → Run 1 → Run 2 |
| **Chunking, Hậu xử lý, `inference.py` 1 pha, `eval.py` & Hiệu năng local** | **TV3** | Thuật toán tách/ghép công văn pháp luật thực tế, tại sao cắt bỏ suy luận 2 pha để tối ưu độ ổn định & tốc độ, `left-padding` + Dynamic Token-Budget Batching trên RTX 3050 6GB, đo Peak VRAM/RAM (`psutil` RSS) và thiết kế Human Rubric đoạn trích 7 lĩnh vực |

> [!NOTE]
> Ngày **13/01/2027**, cả 3 thành viên dành 60–90 phút diễn tập vấn đáp chéo để mỗi người nắm tổng quan mảng của 2 bạn còn lại.
