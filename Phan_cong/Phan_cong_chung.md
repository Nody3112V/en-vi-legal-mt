# Kế Hoạch Phân Công Công Việc Chi Tiết — Dự Án Dịch Máy Văn Bản Pháp Luật Anh – Việt

> **Phiên bản v3.2 (Đã kiểm chứng trực tiếp trên dữ liệu thật & bịt lỗ hổng đối chiếu đề bài)** — đối chiếu đầy đủ yêu cầu đề bài (xem **Mục 7**), đã kiểm chứng trực tiếp trên `data/en-vi-train.csv` và `data/en-vi-public_test.csv` *(có phương án dự phòng `.xlsx`)*, ràng buộc `≤ 3.00B` tham số nghiêm ngặt, tối ưu cho **Windows, Python 3.12, GPU RTX 4050 6GB VRAM** và quỹ thời gian thực tế còn lại (**02/01/2027 → 12/01/2027**).

---

## 1. Tổng quan bài toán, Ràng buộc kỹ thuật & Phân vai

* **Bài toán:** Xây dựng hệ thống dịch máy **toàn bộ văn bản pháp luật** hai chiều (**Anh → Việt** và **Việt → Anh**) thuộc 7 lĩnh vực pháp luật.
* **Yêu cầu chất lượng:** Thể hiện chính xác quyền và nghĩa vụ của từng chủ thể, điều kiện và ngoại lệ; giữ nhất quán thuật ngữ pháp lý xuyên suốt toàn văn bản; bảo toàn nguyên vẹn số liệu, thời hạn, ký hiệu văn bản, tham chiếu giữa các điều khoản và cấu trúc Markdown gốc.
* **Dữ liệu thực tế:** 1.004 cặp tài liệu thuộc 7 lĩnh vực trong cột `category` (`Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`):
  * `en-vi-train.csv`: **854 cặp** (~96.7 MB, **6 cột**: `sample_id, category, english_path, vietnamese_path, english_markdown, vietnamese_markdown`).
  * `en-vi-public_test.csv`: **50 cặp** (~5.68 MB, **đã có sẵn dạng CSV 6 cột trong file zip**; `src/split_data.py` vẫn giữ phương án dự phòng đọc `en-vi-public_test.xlsx` bằng `openpyxl` rồi xuất sang CSV nếu thiếu file CSV).
  * **Private Test (ẩn):** Tệp `private.csv` mã hóa UTF-8, gồm `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`.
  * **Đặc thù & độ dài thực tế (cơ sở thiết kế hệ thống):**
    * **Văn bản rất dài:** Trung vị **29.166 ký tự EN / 26.208 ký tự VI** (~4.293 từ EN / 5.496 từ VI), P90 đạt **111k / 96k ký tự**, max lên tới **597k / 544k ký tự**. Chỉ khoảng **~58/854 bài** ngắn gọn đủ vừa trần `3072` tokens cho mức `granularity="doc"`.
    * **Hệ quả trực tiếp:** Toàn bộ tập train hai chiều ước tính **~40–50 triệu token/epoch** (quá sức chạy nhiều epoch trên Kaggle T4); riêng `public_test.csv` phải sinh **~1,4 triệu output tokens** (nếu không đo tốc độ sớm sẽ có rủi ro cao về tiêu chí *Inference Time* và thời gian chạy nộp bài).
    * **Cấu trúc & chất lượng dữ liệu đã kiểm chứng trực tiếp:**
      * Chủ yếu là công văn pháp luật **căn lề khoảng trắng** (Quốc hiệu – Tiêu ngữ 2 cột), **ngắt dòng cứng ~100 ký tự/dòng**, **`0/854` tiêu đề `#`** *(0/50 public test)*, **`0/854` bảng pipe `|...|`** *(0 bảng HTML/`+---+`; bảng thực tế là **bảng căn cột bằng khoảng trắng**)*, **`0/854` bài in đậm `**Điều X.**`** *(208/854 thực chất là dòng kẻ trang trí `*****` / `********` dưới Quốc hiệu; `**` dạng chú thích `(**)` chỉ có `3/854` bài)*.
      * **`105/854` bài** không chia `Điều/Article` theo regex chặt có `.`/`:` (`11/50` public test) hoặc **`59–72/854`** theo regex lỏng (`8/50` public test); **`34–35` bài** reset về `Điều 1`/`Article 1` (Quyết định ban hành kèm Quy chế).
      * **`59/854` bài tiếng Việt + `1/854` bài tiếng Anh** chứa **Unicode NFD** (`4/50` bài VI ở public test); **`573/854` bài VI có `NĐ-` ↔ `551/854` bài EN có `ND-`** (`31/50` trên public test).
      * **Trùng lặp nội bộ nghiêm trọng:** `854` dòng train chỉ có **`837` văn bản EN duy nhất / `836` văn bản VI duy nhất** (**18 cặp trùng nội dung**, chủ yếu trùng giữa 2 `category` khác nhau — phải khử trùng lặp trước khi chia train/val). Đã xác nhận **0 trùng lặp** giữa `en-vi-train.csv` và `en-vi-public_test.csv` (cả `sample_id` lẫn hash nội dung).
      * **Lệch tỷ lệ độ dài:** 10 bài train (1 bài public test) có tỷ lệ `vi/en` ngoài `[0.62, 1.45]` do lệch/thiếu phụ lục hoặc bảng căn khoảng trắng cuối bài (cần giữ bộ lọc `[0.62, 1.45]` cấp cặp/chunk trong `aligner.py`).
* **Ràng buộc bắt buộc từ đề bài:**
  * Mỗi mô hình có tối đa **3 tỷ tham số (`≤ 3.000.000.000` tham số)**.
  * Được phép dùng mô hình huấn luyện trước, tinh chỉnh (khuyến nghị LoRA trên Kaggle, gộp adapter vào mô hình gốc trước khi đăng công khai lên Hugging Face) và tăng cường dữ liệu (**nếu có augment phải nộp kèm dữ liệu đã tạo và mô tả rõ nguồn, phương pháp tạo, cách sử dụng khi huấn luyện**).
  * Hệ thống chạy hoàn toàn **local**, không gọi API bên ngoài.
* **Mốc thời gian cứng:**
  * **Hạn nộp bài (`.zip` trên Canvas):** `23:59 ngày 12/01/2027` *(mục tiêu nội bộ nộp trước `20:00` để có 4 giờ đệm)*.
  * **Bảo vệ vấn đáp:** `14/01/2027`.
* **Tài nguyên của nhóm:** 3 tài khoản Kaggle miễn phí (~30 giờ GPU T4×2 / P100 mỗi tuần/tài khoản, lưu ý **chỉ hỗ trợ `fp16`, không hỗ trợ `bf16` gốc**, giới hạn ổ đĩa ~20 GB) và máy cá nhân **Windows, Python 3.12, GPU RTX 4050 6GB VRAM**. *(Dùng `python -m venv .venv`, không dùng `conda`; ưu tiên Python 3.12, hoặc kiểm tra wheel PyTorch CUDA `cu124` tương thích nếu dùng Python 3.13.)*

### Bảng phân vai 3 mảng cân bằng (đã điều chuyển Baseline NMT & metric thuật ngữ sang TV1)

| Vai trò | Họ và tên | Mảng phụ trách chính | Tài nguyên GPU chính |
| :--- | :--- | :--- | :--- |
| **Thành viên 1 (TV1)** | `[Điền tên]` | **Dữ liệu, Alignment, Glossary tĩnh, Augmentation, Baseline NMT & Metric thuật ngữ**: `src/split_data.py`, EDA đo token thật, `src/aligner.py` *(gọi chung logic cắt từ `chunker.py`)*, `legal_glossary.json` + `src/glossary.py` (chỉ Glossary tĩnh), `aug_bidirectional.csv` + `data_card.md`, **`notebooks/baseline_nmt.ipynb`** *(chuyển từ TV3)*, **`src/eval_metrics.py`** *(Terminology & Legal Auto Accuracy — chuyển từ TV3)*, đồng chấm Human Rubric & viết `report/part1_data_glossary.md` | Local CPU + Kaggle #3 (chạy Baseline NMT & benchmark `vinai-translate`) |
| **Thành viên 2 (TV2)** | `[Điền tên]` | **Benchmark SLM, Huấn luyện QLoRA 2 chiều (2 Run lõi), Merge FP16 & Checkpoint HF**: `src/prompt_builder.py`, benchmark tốc độ/chất lượng `Qwen` (Ngày 2–3), Baseline SLM Zero-shot, `src/train_qlora.py` (lấy mẫu con phân tầng, 1 epoch/Run), chạy **2 vòng Ablation lõi** trên Kaggle, merge LoRA trên base FP16, kiểm định `≤ 3.00B`, đăng Hugging Face Public, `config/inference_config.json`, đồng chấm Human Rubric, viết `report/part2_modeling_ablation.md` & **Clean-Machine Test** trên `.zip` cuối | Kaggle #1 & Kaggle #2 |
| **Thành viên 3 (TV3)** | `[Điền tên]` | **Chunker lõi, `inference.py` tối ưu 1 pha, Khung `eval.py`, Sinh Submission sớm & Đóng gói**: `src/chunker.py` *(hoàn thiện v1 sớm Ngày 2 để TV1 dùng chung)* + hậu xử lý, `inference.py` (1 pha batching tối ưu cho RTX 4050 6GB), `src/eval.py` (SacreBLEU + gọi `eval_metrics.py` của TV1 + Time/Peak VRAM/RAM + xuất Rubric đoạn trích), `scripts/download_models.py`, **sinh `public_test_submission.csv` sớm (Ngày 8–9)**, `README.md`, `requirements.txt`, ghép `Final_Report.pdf` & đóng gói `.zip` | GPU local RTX 4050 6GB VRAM |

> [!TIP]
> **Vì sao điều chuyển Baseline NMT & `src/eval_metrics.py` sang TV1?**
> Ở bản cũ, TV1 rảnh sau Ngày 4 trong khi TV3 ôm cả pipeline suy luận, toàn bộ 5 metric, Baseline NMT, README, PDF lẫn đóng gói. Chuyển Baseline NMT (phục vụ luôn vòng benchmark mô hình Ngày 2–3) và phần metric thuật ngữ/pháp lý (gắn trực tiếp với `legal_glossary.json` do TV1 tạo) sang TV1 giúp tải 3 người cân bằng suốt 11 ngày.

---

## 2. Chiến lược chọn Mô hình (Benchmark trước khi khóa) & Đáp ứng 5 tiêu chí

Thay vì khóa cứng mô hình ngay khi chưa đo tốc độ thực tế trên **RTX 4050 6GB** (với ~1,4 triệu output tokens trên `public_test.csv`), nhóm dành **Ngày 2–3** để chạy benchmark nhanh trên **~10 bài đại diện trích từ `val_fast.csv`** và quyết định theo **cả SacreBLEU lẫn tốc độ (giây/tài liệu)**:

* **Phương án mặc định (Ưu tiên #1 — 1 mô hình SLM 2 chiều):** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số) hoặc `Qwen/Qwen3-1.7B` (~**1.7B theo model card**, lưu ý `sum(p.numel())` thực tế có thể ~2.0B do embedding chưa tie; vẫn `≤ 3.00B`, xác nhận bằng `assert`; bắt buộc `enable_thinking=False`).
  * Trọng số FP16 chỉ ~3.1–3.5 GB VRAM → chạy mượt trên RTX 4050 6GB không cần 4-bit; tận dụng tín hiệu song ngữ hai chiều; nạp 1 lần duy nhất trong `inference.py`.
  * **Điều kiện chốt:** Tốc độ batching thực tế trên RTX 4050 6GB cho phép chạy xong 50 bài `public_test.csv` trong ngưỡng chấp nhận được (mục tiêu ≤ 3–4 giờ).
* **Phương án dự phòng tốc độ cao (Encoder-Decoder NMT chuyên dụng):** `vinai/vinai-translate-en2vi-v2` + `vinai/vinai-translate-vi2en-v2` (~**611M/mô hình**, kiến trúc `mBART-large-50`, mỗi chiều 1 mô hình — hoàn toàn hợp lệ vì đề quy định *"mỗi mô hình ≤ 3B"*).
  * Nhanh hơn LLM tự hồi quy nhiều lần, ít bị lặp chữ hay thêm lời dẫn, fine-tune trên Kaggle rất rẻ; đồng thời dùng làm **Baseline NMT** so sánh trong báo cáo. *(Lưu ý bắt buộc: mô hình dịch câu/đoạn ngắn nên sau khi unwrap hard-wrap phải tách đoạn/câu `≤ 256` tokens, không đưa chunk 1.024 tokens.)*
  * **Điều kiện kích hoạt:** Nếu benchmark Ngày 2–3 cho thấy họ `Qwen` chạy quá chậm trên RTX 4050 6GB (hoặc chất lượng kém hơn rõ so với `vinai-translate-v2`), chuyển sang fine-tune Seq2Seq `vinai-translate-v2` trên cặp đoạn ngắn (không dùng `prompt_builder.py` kiểu Causal LM; lưu 2 thư mục `./models/en2vi` và `./models/vi2en`, nạp tuần tự theo cột để giữ Peak VRAM rất thấp).
* **Các lựa chọn CHỦ ĐỘNG LOẠI BỎ để tránh quá sức:**
  * Loại `Qwen2.5-3B-Instruct` (~3.09B > 3.00B — vi phạm trần tham số).
  * Loại `Gemma-2-2B-it`, `Run 2b`, `Back-translation` (không đủ quỹ GPU Kaggle và không tạo thêm giá trị cốt lõi).
  * Loại **Dynamic Per-Document Glossary & Suy luận 2 Pha** (trích cặp dịch từ đầu ra LLM bằng regex quá mong manh và phình độ phức tạp ở 4 module; **Static Glossary** + dịch theo chunk lớn đã đủ đảm bảo cả Terminology Correctness lẫn Consistency).

### Ánh xạ 5 tiêu chí đánh giá (+ Peak Memory) sang giải pháp gọn, thực chiến

| Tiêu chí đánh giá | Giải pháp kỹ thuật & Cách đo lường | Phụ trách |
| :--- | :--- | :--- |
| **1. Translation Quality (`SacreBLEU`)** | Fine-tune LoRA/QLoRA 2 chiều (lấy mẫu con phân tầng, 1 epoch/Run, 2 Run lõi). Đo bằng `sacrebleu` trên `val_fast.csv` (vòng trung gian), full `val_split.csv` (mốc chốt, chạy song song Kaggle `T4×2`) và **chấm thêm `public_test_submission.csv` → `eval_public.json` (chỉ để báo cáo, CẤM dùng chọn checkpoint hay chỉnh tham số)**. Thay `\n` bằng dấu cách trước khi chấm; dùng tokenizer **`13a` (mặc định của `sacrebleu`) làm chỉ số chính cho cả hai chiều**, kèm **`intl` cho Vi và `chrF++` làm chỉ số phụ**, luôn in signature. | TV2 & TV3 |
| **2. Terminology Correctness** | Xây dựng **Glossary pháp lý tĩnh 2 chiều** (`legal_glossary.json`, 150–400 mục chất lượng theo 7 lĩnh vực + modals) từ `train_split.csv`, bơm top-K mục xuất hiện trong chunk vào prompt khi train & inference. Đo trong `src/eval_metrics.py` kèm tham số tùy chọn `refs`: báo cáo cả tỷ lệ khớp tổng thể lẫn **`ref_aware`** *(chỉ tính thuật ngữ mà bản dịch đích mong đợi thực sự có trong bản tham chiếu)* để tránh vòng lặp với Glossary. | TV1 & TV2 |
| **3. Terminology Consistency** | Dùng **Glossary tĩnh thống nhất** (mọi chunk trong cùng tài liệu cùng nhận 1 ánh xạ duy nhất cho thuật ngữ xuất hiện) kết hợp kích thước chunk lớn bảo toàn trọn điều khoản/cụm điều khoản. Đo độ nhất quán ánh xạ 1-1 cho các thuật ngữ lặp ≥ 2 lần trong cùng tài liệu (`src/eval_metrics.py`, báo cáo kèm `ref_aware` khi có `refs`). | TV1 & TV3 |
| **4. Legal Translation Accuracy** | **(a)** Bảng chuẩn hóa động từ tình thái & điều kiện/ngoại lệ trong Glossary (*shall/must/may/shall not/unless/notwithstanding/provided that*); **(b)** Đo tự động tỷ lệ bảo toàn số liệu, ngày/thời hạn *(chuẩn hóa xuyên ngôn ngữ, chỉ so phần số)*, ký hiệu văn bản (`.../NĐ-CP`), **tham chiếu giữa điều khoản (`cross_references`)**, modals/ngoại lệ và cấu trúc Markdown (`src/eval_metrics.py`); **(c)** **Human Rubric chấm mù** so sánh **Baseline vs Final** (trộn ngẫu nhiên thứ tự, giấu tên hệ thống) trên **14 đoạn trích × 2 hệ thống** (~1.000–2.000 ký tự/đoạn, đủ 7 lĩnh vực, thang 1–5; báo cáo trung bình ± SD và mức đồng thuận giữa 3 người chấm). | TV1, TV2 & TV3 |
| **5. Inference Time & Peak Memory** | Chạy **offline tuyệt đối** (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`); nạp 1 mô hình FP16 + SDPA khi có CUDA (fallback **CPU `float32`** nếu máy chấm không có GPU, hoặc 2 model NMT tuần tự nếu kích hoạt dự phòng); **suy luận 1 pha** với length-sorted **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072`, `logits_to_keep = 1`, `padding_side = "left"`), `max_new_tokens` động, `do_sample = False`, **cơ chế chống lặp** (nếu chạm `max_new_tokens` hoặc lặp 8-gram ≥ 4 lần → dịch lại với `repetition_penalty=1.1`, vẫn lỗi → chia đôi chunk). Đo giây/tài liệu, **Peak GPU VRAM** (`max_memory_allocated` & `max_memory_reserved`) và **Peak CPU RAM** (`psutil` RSS — không dùng `tracemalloc`). | TV3 |

---

## 3. Giao ước chung bắt buộc (Interface Contract)

Cả 3 thành viên chốt thống nhất 5 quy ước dưới đây tại **Mốc 1 (Cuối Ngày 3 — `03/01/2027`)**:

### 3.1. Cấu trúc thư mục dự án (thống nhất duy nhất)

```text
en-vi-legal-mt/
├── inference.py                     # Đặt ở thư mục gốc, chạy trực tiếp theo CLI đề bài
├── public_test_submission.csv       # Đặt ở thư mục gốc (sinh sớm ở Ngày 8–9)
├── requirements.txt                 # Khóa rõ phiên bản thư viện (gồm openpyxl chỉ để dự phòng .xlsx)
├── README.md                        # Hướng dẫn cài đặt, link HF, cấu hình từng chiều, lệnh chạy
├── config/
│   └── inference_config.json        # Siêu tham số suy luận riêng cho từng chiều (en2vi, vi2en)
├── scripts/
│   └── download_models.py           # Tải checkpoint HF công khai thẳng vào ./models/
├── data/
│   ├── en-vi-train.csv              # 854 dòng gốc (~96.7 MB; thực tế đặt trực tiếp tại data/)
│   ├── en-vi-public_test.csv        # 50 dòng gốc (~5.68 MB; split_data.py tìm ưu tiên data/ → data/raw/ → gốc)
│   ├── splits/                      # train_split.csv, val_split.csv, val_fast.csv (21 bài), public_test.csv, train_aligned_base.csv (Run 1 — nộp kèm zip)
│   ├── augmented/                   # aug_bidirectional.csv + data_card.md (bắt buộc nếu augment; bao quát cả train_aligned_base.csv)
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
├── models/                          # Chứa trực tiếp checkpoint đã merge FP16 + inference_config.json (hoặc /en2vi, /vi2en nếu dùng NMT)
└── report/
    ├── part1_data_glossary.md       # Phần viết của TV1
    ├── part2_modeling_ablation.md   # Phần viết của TV2
    ├── part3_system_eval.md         # Phần viết của TV3
    └── Final_Report.pdf             # Báo cáo tổng hợp cuối cùng xuất PDF
```

### 3.2. Quy ước chống rò rỉ dữ liệu & đồng bộ Train–Inference

* **Tập Validation cố định (chống rò rỉ trùng lặp nội dung):** Sau chuẩn hóa NFC, **khử trùng lặp theo thành phần liên thông của hash nội dung chuẩn hóa khoảng trắng `(en_hash, vi_hash)`** để loại 18 cặp trùng trong `en-vi-train.csv` → **836 tài liệu duy nhất** (ghi log 18 `sample_id` bị loại). Sau đó chia **90/10** (`seed=42`, phân tầng trực tiếp theo cột `category`) thành `train_split.csv` (**~752 cặp**) và `val_split.csv` (**~84 cặp**); bắt buộc `assert` giao rỗng **cả `sample_id` lẫn hash nội dung EN & VI** giữa train và val. Trích thêm `val_fast.csv` (**21 tài liệu = 3 bài × 7 lĩnh vực**, ngắn–vừa–dài) bên trong `val_split.csv` để chạy benchmark/đánh giá nhanh và trích đoạn chấm Human Rubric.
  * **Chuẩn hóa Unicode NFC ở cả 4 điểm:** `split_data.py`, `glossary.py`, `inference.py` (đầu vào & đầu ra), và `eval.py`.
  * **Cấm tuyệt đối** đưa bất kỳ mẫu nào từ `val_split.csv` hoặc `public_test.csv` vào Glossary hay Augmentation.
* **Một nguồn sự thật cho Logic cắt (`src/chunker.py` — 2 tầng):**
  * **Tầng 1 (`split_structural_units`):** Chỉ tách thuần theo cấu trúc văn bản (Preamble Quốc hiệu, `Article|Điều` kèm khóa kép **`(subdoc_idx, article_num)`**, **bỏ điều kiện bắt buộc `\n\s*\n`** để không mất các điều khoản viết liền dòng, hỗ trợ biến thể `.-`/`:`/cuối dòng, cho phép reset về `Điều 1`/`Article 1` ở 34–35 bài Quyết định kèm Quy chế đồng thời lọc trích dẫn lạc thứ tự; fallback `Chương/I./1./a)/\n\s*\n`) — **không gộp/tách theo ngưỡng token**. `src/aligner.py` (TV1) gọi tầng 1 cho cả EN & VI để tránh lệch ranh giới chunk do chênh lệch số token giữa hai ngôn ngữ.
  * **Tầng 2 (`split_markdown_chunks`):** Gọi tầng 1 rồi mới gộp đơn vị ngắn / tách đơn vị vượt `max_chunk_tokens=1024` cho `inference.py` (TV3).
* **Một nguồn sự thật cho Prompt (`src/prompt_builder.py`):** Cả `src/train_qlora.py` (TV2) và `inference.py` (TV3) bắt buộc import cùng hàm dựng prompt từ `src/prompt_builder.py`.

### 3.3. Quy ước CLI, cấu hình `./models` & CSV Markdown nhiều dòng

* **Lệnh CLI bắt buộc của `inference.py` (không sửa mã nguồn khi chấm):**
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
* **Chuẩn cấu trúc `./models/` & tự động dò config/đường dẫn:**
  * `./models/` chứa trực tiếp toàn bộ file mô hình đã gộp (`config.json`, `model*.safetensors`, `tokenizer*.json`, `generation_config.json`, và **`inference_config.json`** do TV2 upload lên gốc repo HF) nếu dùng 1 model Qwen (hoặc `./models/en2vi` & `./models/vi2en` nếu kích hoạt nhánh dự phòng NMT). `download_models.py` tự tải đúng cấu trúc vào `./models/`.
  * **Thứ tự tìm config:** `<model_dir>/inference_config.json` → `config/inference_config.json` → giá trị mặc định cài sẵn trong code. Mọi đường dẫn `config` và `glossary` phải resolve theo **`Path(__file__).resolve().parent`** (không phụ thuộc thư mục làm việc hiện tại `cwd`).
  * **Chạy offline & tự nhận thiết bị:** Đặt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` và truyền **`local_files_only=True`** khi nạp model/tokenizer trong `inference.py` để tuyệt đối không gọi mạng/API. Tự chọn thiết bị: có CUDA → `torch.float16` + `sdpa`; không có CUDA → fallback **CPU `torch.float32`**.
* **Quy chuẩn mã hóa UTF-8, bảo toàn `sample_id` & Multiline Markdown CSV:**
  * Đọc CSV bằng `encoding="utf-8-sig"`, **`dtype={"sample_id": str}`**, **`keep_default_na=False`** (kết hợp `.fillna("")`/`.strip()` để phát hiện ô rỗng; tránh làm mất số `0` đầu của mã kiểu `001`, `002` và tránh biến chuỗi `"NA"` thành `NaN`). Bỏ qua mọi cột thừa (như `category`, `english_path`, `vietnamese_path`) và không phụ thuộc thứ tự cột.
  * Ghi CSV bằng `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`).
  * Kiểm tra số bản ghi bằng `len(pd.read_csv(..., dtype={"sample_id": str}, keep_default_na=False)) == 50`, không dùng `wc -l`.
* **Xử lý an toàn mọi kịch bản cột của `private.csv`:**
  * Luôn giữ nguyên thứ tự và giá trị `sample_id`, đúng 3 cột: `sample_id,vi_prediction,en_prediction` (`vi_prediction` = Anh → Việt, `en_prediction` = Việt → Anh).
  * Chỉ có `english_markdown` → dịch `vi_prediction`, `en_prediction = ""`; chỉ có `vietnamese_markdown` → dịch `en_prediction`, `vi_prediction = ""`; có ô rỗng/`NaN` → dịch độc lập từng ô có nội dung, ô trống trả `""`.

---

## 4. Lộ trình thực hiện thực tế (Ngày 2 → Ngày 14: `02/01 → 14/01/2027`)

*(Ghi chú: Đã hết Ngày 01/01 nên toàn bộ nhịp làm việc bắt đầu tính từ sáng Ngày 2 — dời Mốc 1 sang Cuối Ngày 3, sinh sớm `public_test_submission.csv` ở Ngày 8–9.)*

| Giai đoạn | Thời gian | TV1 (Data / Align / Glossary / NMT / Metrics) | TV2 (Prompt / Benchmark SLM / QLoRA / HF) | TV3 (Chunker / Inference / Eval / Đóng gói) | Mốc đồng bộ (Sync Gate) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GĐ 0: Thông pipeline & Benchmark chốt Model** | **Ngày 2–3**<br>*(02–03/01)* | Chạy `split_data.py` (sáng Ngày 2), EDA đo token thật, chạy **Baseline NMT (`vinai-translate-v2` / `EnViT5`)** trên Kaggle #3, viết **`src/aligner.py` v1** *(gọi `chunker.py` của TV3)* xong cuối Ngày 3 | Chốt `src/prompt_builder.py`, kiểm tra `≤ 3.00B`, chạy **benchmark tốc độ & BLEU** (`Qwen2.5-1.5B` vs `Qwen3-1.7B` vs NMT của TV1) trên 10 bài `val_fast` + Baseline Zero-shot | Hoàn thiện **`src/chunker.py` v1 ngay Ngày 2** (để TV1 import vào `aligner.py`), dựng `inference.py` v1 + khung `src/eval.py` v1, **đo tốc độ token/giây thật trên RTX 4050 6GB** | **Mốc 1 (Cuối Ngày 3):** Chốt splits, **chốt backbone chính thức** (theo cả BLEU lẫn tốc độ), `chunker.py` + `aligner.py` v1 + `inference.py` v1 chạy thông |
| **GĐ 1: Dữ liệu, Metric & 2 Run Ablation lõi** | **Ngày 4–7**<br>*(04–07/01)* | Hoàn thiện `legal_glossary.json`, `src/glossary.py` (tĩnh), `aug_bidirectional.csv` (subsampled trong trần token) + `data_card.md` *(bàn giao TV2 cuối Ngày 5)*; viết **`src/eval_metrics.py`** (Ngày 6–7) | Viết `src/train_qlora.py`, chạy **Run 1 (`LoRA Base`, 1 epoch, subsampled)** trên Ngày 4–5, chạy **Run 2 (`+ Glossary & Window Aug`, 1 epoch)** trên Ngày 6–7 bằng Kaggle #1 & #2 | Hoàn thiện hậu xử lý trong `chunker.py`, tối ưu `inference.py` 1 pha (token-budget batching, `left-padding`, `psutil` RSS, checkpoint tạm), tích hợp `eval_metrics.py` vào `src/eval.py` | **Mốc 2 (Cuối Ngày 7):** Có bảng kết quả Baseline NMT vs Zero-shot vs Run 1 vs Run 2 trên `val_fast` & full `val_split` (Kaggle `T4×2`), chọn checkpoint thắng cuộc |
| **GĐ 2: Merge HF, Submission sớm & Rubric** | **Ngày 8–9**<br>*(08–09/01)* | Hỗ trợ phân tích lỗi dữ liệu/thuật ngữ & chấm mù **Human Rubric** (14 đoạn × 2 hệ thống) | Merge FP16 trên base model (Ngày 8), kiểm định `≤ 3B`, đăng **HF Public** (kèm `inference_config.json` & Model Card từng chiều), chấm mù **Human Rubric** | Tải HF vào `./models/` bằng `download_models.py`, **sinh sớm `public_test_submission.csv` (Ngày 8–9)** + chấm **`eval_public.json`** *(chỉ báo cáo)*, chạy **6 mock biên `private.csv` + test offline**, xuất & chấm mù **Human Rubric** | **Mốc Freeze (Cuối Ngày 9):** Đóng băng HF, code, `requirements.txt`, đã có sẵn **`public_test_submission.csv`** hợp lệ & pass test offline |
| **GĐ 3: Báo cáo, Clean-Machine Test & Nộp bài** | **Ngày 10–12**<br>*(10–12/01)* | Viết `report/part1_data_glossary.md` (cuối Ngày 10) + kiểm tra chéo `public_test_submission.csv` (Ngày 11) | Viết `report/part2_modeling_ablation.md` (cuối Ngày 10) + chạy **Clean-Machine Test** độc lập trên `.zip` cuối (Ngày 11–12) | Hoàn thiện `README.md`, `requirements.txt`, viết `report/part3_system_eval.md` (cuối Ngày 10), ghép `Final_Report.pdf` (Ngày 11), đóng gói `.zip` sạch | **Nộp Canvas (Trước `20:00` 12/01):** Hoàn tất checklist & nộp `.zip` (đệm 4 giờ trước hạn `23:59`) |
| **GĐ 4: Tập vấn đáp** | **Ngày 13–14**<br>*(13–14/01)* | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | **Bảo vệ vấn đáp (`14/01/2027`)** |

---

## 5. Phân công chi tiết theo 3 mảng cân bằng

### Mảng 1 — Thành viên 1: Dữ liệu, Alignment, Glossary tĩnh, Augmentation, Baseline NMT & Metric thuật ngữ

**Phạm vi tự chủ:** Chất lượng dữ liệu đầu vào, EDA đo token thật, căn chỉnh song song & subsampling, Glossary tĩnh 2 chiều, tăng cường dữ liệu nội tại, Baseline NMT và module chấm điểm thuật ngữ/pháp lý.

#### 5.1.1. Chia dữ liệu phân tầng & EDA đo token thật (`Sáng Ngày 2`)
- [ ] Viết `src/split_data.py`:
  * Đọc trực tiếp `en-vi-train.csv` và `en-vi-public_test.csv` (ưu tiên tìm tại **`data/`** → `data/raw/` → thư mục gốc, **`dtype={"sample_id": str}`** & `keep_default_na=False`; nếu thiếu file CSV thì **dự phòng đọc `en-vi-public_test.xlsx` bằng `openpyxl`** rồi xuất CSV).
  * Chuẩn hóa **Unicode NFC** cho cả `english_markdown` và `vietnamese_markdown` ngay khi xuất split (xử lý dứt điểm `59/854` bài VI + `1/854` bài EN NFD và `4/50` bài VI ở public test).
  * **Khử trùng lặp nội bộ trước khi chia split:** Gom nhóm theo thành phần liên thông của hash nội dung chuẩn hóa khoảng trắng `(en_hash, vi_hash)` để loại **18 cặp trùng** trong `en-vi-train.csv` → **836 tài liệu duy nhất** (ghi log 18 `sample_id` bị loại). Dùng cột **`category`** làm `domain` (đủ 7 lĩnh vực), chia tỷ lệ 90/10 (`seed=42`, phân tầng) → `train_split.csv` (**~752 cặp**), `val_split.csv` (**~84 cặp**), `assert` giao rỗng cả `sample_id` lẫn hash EN & VI, và trích `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**, ngắn–vừa–dài).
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

- [ ] Gọi `split_structural_units()` từ `src/chunker.py` cho cả phía EN và VI của `train_split.csv`, ghép cặp 1-1 theo khóa kép **`(subdoc_idx, article_num)`** / Preamble / vị trí tương ứng *(xử lý đúng 34–35 bài reset `Điều 1`/`Article 1` ở Quyết định kèm Quy chế)*; nếu cặp điều khoản nào vượt trần `3072` tokens thì tách nhỏ đồng thời cả 2 bên theo khoản (`1., 2.`).
- [ ] Lọc chất lượng: bỏ cặp rỗng, cặp chỉ có tiêu đề, cặp lệch chữ số/mã hiệu, cặp có tỷ lệ `vi_chars / en_chars` ngoài **`[0.62, 1.45]`** và cặp vượt **`src_tokens + tgt_tokens + 350 > 3072`**.
- [ ] **Xuất tập Run 1 thống nhất schema (`data/splits/train_aligned_base.csv`):** Dùng **đúng 7 cột y hệt `aug_bidirectional.csv`** (`aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text`, với `granularity` là `"clause"`/`"section"`), lấy mẫu con phân tầng đều 7 lĩnh vực (**~10–20% số chunk sạch**, khoảng 3.000–6.000 cặp/chiều ≈ 6–12M tokens/epoch) để TV2 chạy gọn **1 epoch trong 3–5 giờ trên Kaggle T4**. Manual spot-check ≥ 20 cặp (mục tiêu ≥ 95%).

#### 5.1.4. Glossary tĩnh 2 chiều, Augmentation nội tại & `src/eval_metrics.py` (`Ngày 4–7`)
- [ ] Xây dựng **Glossary pháp lý tĩnh 2 chiều** từ `train_split.csv` (150–400 mục chất lượng phân nhóm 7 lĩnh vực + bảng chuẩn hóa động từ tình thái/điều kiện/ngoại lệ) lưu tại `data/glossary/legal_glossary.json`.
- [ ] Viết `src/glossary.py` gọn sạch chỉ gồm **2 hàm contract** (`load_glossary`, `match_glossary_for_chunk`) — chuẩn hóa NFC đầu vào, tránh khớp nhầm `"may"` với tháng `"May"`, giới hạn `max_items=15`. *(Đã cắt bỏ Dynamic Per-Document Glossary.)*
- [ ] Tạo `data/augmented/aug_bidirectional.csv` (chỉ từ `train_split.csv`, giao rỗng với `val_split.csv`, giới hạn ngân sách token tổng cho Run 2 để 1 epoch vẫn chạy gọn trên Kaggle T4): kết hợp cặp ngắn nguyên văn (`doc`), cặp điều khoản từ `aligner.py` (`clause`/`section`) và cửa sổ gộp 2–3 điều khoản liên tiếp (`window`, thỏa `<= 3072` tokens). *(Đã cắt bỏ `backtrans`.)*
- [ ] Viết `data/augmented/data_card.md` (5 mục bắt buộc theo đề bài, **bao quát cả `train_aligned_base.csv` lẫn `aug_bidirectional.csv`**) và bàn giao TV2 cuối Ngày 5.
- [ ] **(Chuyển từ TV3, Ngày 6–7)** Viết `src/eval_metrics.py` cung cấp các hàm đo chuẩn hóa NFC:
  * `compute_terminology_correctness(sources, preds, glossary, direction, refs=None)` *(khi có `refs`, trả thêm khóa `ref_aware` để tránh vòng lặp với Glossary)*
  * `compute_terminology_consistency(sources, preds, glossary, direction, refs=None)` *(công thức tất định: lọc thuật ngữ nguồn lặp `c_src >= 2` trong tài liệu, tính `min(c_tgt, c_src) / c_src` trung bình macro, kèm tỷ lệ biến thể chiếm đa số `max_variant_count / total_variant_count`; trả thêm `ref_aware` khi có `refs`)*
  * `compute_legal_auto_accuracy(sources, preds, direction)` (bảo toàn modals/ngoại lệ, số liệu, ngày/thời hạn *chuẩn hóa xuyên ngôn ngữ theo phần số*, ký hiệu văn bản *chuẩn hóa bỏ dấu tiếng Việt `Đ→D`/NFKD + in hoa để khớp `NĐ-CP` ↔ `ND-CP`*, **`cross_references` tham chiếu điều khoản** và `markdown_structure` bám cấu trúc thực tế: số đoạn, điều/chương/khoản, Quốc hiệu & dòng kẻ trang trí `-----`/`*****`, kèm dự phòng `#` và bảng pipe `|...|` cho Private Test).
- [ ] Đồng chấm mù **Human Rubric** (14 đoạn trích × 2 hệ thống Baseline vs Final), viết `report/part1_data_glossary.md` (cuối Ngày 10) và kiểm tra chéo `public_test_submission.csv` (Ngày 11).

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
  2. **Run 2 (`LoRA + Glossary & Window Aug` — Ngày 6–7):** Fine-tune **chỉ trên `data/augmented/aug_bidirectional.csv`** *(tập cha đã gồm `clause`/`section` + `doc` + `window`)* kết hợp **Static Glossary Prompting** (kèm **15–20% glossary dropout**, 1 epoch).
  3. **Đối chiếu tách tác động Glossary (0 phút train thêm):** Dùng chính checkpoint **Run 2** suy luận trên `val_fast.csv` (21 bài) ở 2 chế độ **`Run 2 (WITHOUT glossary)`** vs **`Run 2 (WITH glossary)`** để tách bạch đóng góp của Static Glossary vs Augmentation khi vấn đáp.
  *(Nếu kích hoạt nhánh dự phòng `vinai-translate-v2`, TV2 chuyển sang fine-tune Seq2Seq trên cặp đoạn ngắn cho cả 2 chiều, không dùng `prompt_builder.py` kiểu Causal LM.)*

#### 5.2.3. Merge FP16, Đăng Hugging Face Public & Clean-Machine Test (`Ngày 8–12`)
> [!CAUTION]
> **Không merge adapter trực tiếp lên mô hình 4-bit!** Nạp lại **mô hình gốc ở `torch.float16`**, gọi `merge_and_unload()`, rồi lưu `safetensors` + tokenizer.

- [ ] Merge FP16 checkpoint thắng cuộc (Ngày 8), chạy `assert total_params <= 3_000_000_000` và smoke test 2 chiều.
- [ ] Đăng lên **Hugging Face Public** (kèm **`inference_config.json` ở gốc repo HF** và Model Card ghi rõ **cấu hình/hướng dẫn cho từng chiều `en2vi`/`vi2en`**; kiểm tra bằng trình duyệt ẩn danh), cập nhật `config/inference_config.json`.
- [ ] Đồng chấm mù **Human Rubric** (14 đoạn trích × 2 hệ thống, Ngày 8–9), viết `report/part2_modeling_ablation.md` (cuối Ngày 10).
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
  * **Tầng 1 — `split_structural_units(text)` (dùng chung cho `aligner.py`):** Tách thuần theo cấu trúc — phần mở đầu (Quốc hiệu – Tiêu ngữ 2 cột + Căn cứ), điều khoản dùng regex `(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)(?:\s*[\.:]-?|\s*$)` (**không bắt buộc `\n\s*\n` phía trước**, hỗ trợ biến thể `.-`/`:`/cuối dòng), trả thêm **`subdoc_idx`** để hỗ trợ reset về `Điều 1`/`Article 1` ở 34–35 bài kèm Quy chế trong khi vẫn lọc trích dẫn lạc thứ tự; fallback `Chapter/Chương` → `I.` → `1.` → `a)` → `\n\s*\n` — **không gộp/cắt theo ngưỡng token**.
  * **Tầng 2 — `split_markdown_chunks(text, tokenizer, max_chunk_tokens=1024)` (dùng cho `inference.py`):** Gọi tầng 1 rồi gộp đơn vị ngắn / tách đơn vị vượt `max_chunk_tokens`, kèm dự phòng bảo toàn bảng pipe `|...|` và danh sách cho Private Test.
  * *(Bỏ cờ `is_definition_chunk` vì không còn suy luận 2 pha.)*
- [ ] Hoàn thiện `reconstruct_markdown` & `postprocess_translation` (cắt lời dẫn thừa, code fence ```markdown, `<think>...</think>`, cảnh báo lệch số liệu/ngày/mã văn bản *đã chuẩn hóa bỏ dấu `NĐ-CP` ↔ `ND-CP` + in hoa*/bảng).

#### 5.3.2. Tối ưu `inference.py` 1 pha & Đo tốc độ thực tế (`Ngày 2–8`)
- [ ] **Ngay Ngày 2–3:** Dựng `inference.py` v1 (chạy bằng base model trong `./models/`) và **đo tốc độ thực tế (tokens/giây & ước tính tổng thời gian cho 50 bài `public_test.csv`)** trên **RTX 4050 6GB** để cùng TV1 & TV2 chốt backbone tại Mốc 1.
- [ ] **Ngày 5–7:** Tối ưu `inference.py` 1 pha:
  * Chuẩn hóa NFC đầu vào & đầu ra; đặt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, **`local_files_only=True`** (tuyệt đối không gọi mạng). Tìm config theo thứ tự `<model_dir>/inference_config.json` → `config/inference_config.json` → mặc định trong code (resolve theo `Path(__file__).resolve().parent`). Tự nhận thiết bị: có CUDA nạp FP16 + `attn_implementation="sdpa"` (fallback 4-bit chỉ khi VRAM trống < 5 GB); không có CUDA fallback **CPU `float32`**.
  * Gom chunk → gắn Static Glossary từ `src/glossary.py` → sắp xếp theo độ dài → **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072`, `logits_to_keep = 1`, **`padding_side = "left"`**), `max_new_tokens` động, `do_sample = False`, tự giảm batch khi OOM. **Cơ chế chống lặp:** nếu output chạm `max_new_tokens` hoặc lặp cụm 8-gram ≥ 4 lần → dịch lại chunk với `repetition_penalty=1.1` (cấu hình qua `repetition_retry_penalty`), nếu vẫn lỗi → chia đôi chunk. **Cơ chế checkpoint tạm an toàn:** mặc định **TẮT resume** khi chạy lệnh chuẩn đề bài (chỉ kích hoạt khi có cờ `--resume`), file tạm gắn hash `<output>.<input_hash>.tmp.jsonl` và **tự xóa sạch ngay sau khi ghi xong `--output`**.
  * Đọc CSV với `dtype={"sample_id": str}`, `keep_default_na=False`, bỏ qua cột thừa và không phụ thuộc thứ tự cột; xử lý đủ **6 kịch bản biên** của `private.csv` (chỉ EN, chỉ VI, xen kẽ `NaN`/rỗng, multiline Markdown có `,` và `"`, dư cột public 6 cột đảo thứ tự, `sample_id` số giữ số `0` đầu).
- [ ] Viết `scripts/download_models.py` tải thẳng HF về `./models/` (gồm cả `inference_config.json`) + in kiểm tra `total_params <= 3_000_000_000`.

#### 5.3.3. Khung `src/eval.py` gọn sạch (`Ngày 3–7`)
- [ ] `SacreBLEU` cho cả 2 chiều (thay `\n` bằng dấu cách; **`13a` làm chỉ số chính cho cả 2 chiều**, `intl` cho Vi và `chrF++` làm chỉ số phụ; luôn in signature).
- [ ] Import & gọi `src/eval_metrics.py` của TV1 (`Terminology Correctness`, `Terminology Consistency` truyền kèm `refs` để có `ref_aware`, `Legal Auto Accuracy` gồm `cross_references`).
- [ ] Đo **Inference Time** (giây/tài liệu) + **Peak GPU VRAM** (`max_memory_allocated` & `max_memory_reserved`) + **Peak CPU RAM** (`psutil.Process().memory_info().rss`).
- [ ] Cờ `--export_rubric_samples 14 --excerpt_chars 1500 --pred_b <baseline.csv>`: từ `val_fast.csv`, tự động trích **14 đoạn đại diện ~1.000–2.000 ký tự** (đủ 7 lĩnh vực) và **trộn mù ngẫu nhiên 2 hệ thống Baseline vs Final** (`14 × 2 = 28` mẫu) ra `rubric_sheet.csv` để 3 thành viên chấm mù độc lập.

#### 5.3.4. Sinh `public_test_submission.csv` sớm, `README.md`, PDF & Đóng gói `.zip` (`Ngày 8–12`)
- [ ] **Ngày 8–9 (Sinh sớm làm bài nộp dự phòng):** Tải checkpoint HF chính thức vào `./models/`, chạy kiểm thử **6 mock biên `private.csv` + 1 lượt test offline** (`HF_HUB_OFFLINE=1`, ngắt mạng), và chạy lệnh chính thức tạo `public_test_submission.csv` ở thư mục gốc:
  ```bash
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
- [ ] Kiểm định tự động `public_test_submission.csv` (`dtype=str`, `len == 50`, UTF-8, đúng cột `sample_id,vi_prediction,en_prediction`, không đảo cột, không `NaN`/rỗng). Chạy thêm `src/eval.py` đối chiếu `public_test_submission.csv` với `data/splits/public_test.csv` → **`eval_public.json`** *(chỉ dùng để báo cáo, CẤM dùng để chọn checkpoint hay chỉnh tham số)*.
- [ ] Hoàn thiện `requirements.txt` (khóa phiên bản, gồm `openpyxl` chỉ cho dự phòng `.xlsx`), **`README.md`** (đủ 10 mục bắt buộc: phiên bản Python, lệnh cài `torch` CUDA `cu124` + `requirements.txt`, bảng phiên bản thư viện, link HF Public + cấu hình từng chiều `en2vi`/`vi2en`, lệnh `download_models.py`, lệnh `inference.py` chuẩn đề, chuỗi lệnh tái lập `split → align → aug → train → merge`, mô tả dữ liệu tăng cường trỏ tới `data_card.md`, phần cứng đã test + thời gian/Peak VRAM, ghi chú chạy được cả Windows/Linux), viết `report/part3_system_eval.md` (cuối Ngày 10), ghép `report/Final_Report.pdf` *(gồm kết quả Public Test, hạn chế metric tự xây & bảng đóng góp thành viên)* (Ngày 11), đóng gói `.zip` sạch *(kiểm tra dung lượng + giải nén thử)* gửi TV2 chạy Clean-Machine Test và nộp Canvas **trước `20:00 ngày 12/01/2027`**.

**Tiêu chí hoàn thành (DoD — TV3):**
* `inference.py` chạy đúng lệnh đề bài không sửa code, chạy **offline** (`local_files_only=True`), pass **6 mock biên**, đã đo tốc độ & Peak VRAM/RAM thật trên RTX 4050 6GB.
* `public_test_submission.csv` hoàn thành sớm từ Ngày 8–9, hợp lệ 100% và đã xuất `eval_public.json`.
* Đủ `src/chunker.py`, `src/eval.py`, `scripts/download_models.py`, `README.md`, `requirements.txt`, `report/Final_Report.pdf` và tệp `.zip` sạch đã kiểm tra giải nén & dung lượng.

---

## 6. Checklist nghiệm thu, Quy cách đóng gói `.zip` & Vấn đáp

### 6.1. Checklist kiểm tra chéo trước khi nộp Canvas

- [ ] **Kiểm thử trên máy sạch (TV2 thực hiện):** Giải nén đúng file `.zip` ở thư mục mới → cài môi trường theo `README.md` → chạy `download_models.py` → chạy chính xác lệnh `python inference.py --input ... --model_dir ./models --output ...` thành công không sửa dòng code nào.
- [ ] **Kiểm thử offline tuyệt đối (TV3 & TV2):** Ngắt mạng / bật `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`, chạy lại `inference.py` thành công không phát sinh request mạng (`local_files_only=True`).
- [ ] **Kiểm thử 6 kịch bản biên của `private.csv`:** Chỉ `english_markdown`, chỉ `vietnamese_markdown`, xen kẽ `NaN`/rỗng, multiline Markdown chứa `,`, `"` và `|...|`, định dạng 6 cột dư & đảo thứ tự cột, `sample_id` số giữ số `0` đầu (`001`, `002`).
- [ ] **Kiểm tra ràng buộc mô hình & Hugging Face:** Repo **Public**, đã merge FP16 vào base model, có `inference_config.json` ở gốc repo HF, `total_params <= 3_000_000_000`, ghi rõ đường dẫn & cấu hình từng chiều trong `README.md` và Model Card.
- [ ] **Kiểm tra `README.md` đầy đủ 10 mục bắt buộc:** Phiên bản Python, lệnh cài `torch` CUDA (`cu124`) + `requirements.txt`, bảng phiên bản thư viện, link HF Public + cấu hình từng chiều (`en2vi`/`vi2en`), lệnh `download_models.py`, lệnh `inference.py`, chuỗi lệnh tái lập huấn luyện (`split → align → aug → train → merge`), mô tả dữ liệu tăng cường (`data_card.md`), phần cứng/thời gian/Peak VRAM, ghi chú Windows/Linux.
- [ ] **Kiểm tra `public_test_submission.csv` & điểm Public Test:** UTF-8, ở thư mục gốc, `len(pd.read_csv(..., dtype={"sample_id": str}, keep_default_na=False)) == 50`, đúng thứ tự `sample_id`, đúng tiêu đề `sample_id,vi_prediction,en_prediction`, không `NaN`/rỗng; đã xuất `eval_public.json` (chỉ để báo cáo).
- [ ] **Kiểm tra dữ liệu tạo ra / tăng cường:** Có mặt `data/splits/train_aligned_base.csv`, `data/augmented/aug_bidirectional.csv` và `data/augmented/data_card.md` (mô tả đủ cả 2 tệp).
- [ ] **Kiểm tra `Final_Report.pdf`:** Đủ EDA token thật, benchmark chọn mô hình, Alignment/Chunking dùng chung, Static Glossary & Augmentation, Ablation (Baseline NMT vs Zero-shot vs Run 1 vs Run 2), kết quả **Public Test**, 5 tiêu chí + **Human Rubric chấm mù** (14 đoạn × 2 hệ thống, trung bình ± SD & độ đồng thuận) + Peak VRAM/RAM, **hạn chế của metric tự xây**, phân tích lỗi định tính, hạn chế & hướng phát triển, **bảng đóng góp thành viên**.
- [ ] **Kiểm tra tệp `.zip` cuối:** Dung lượng nhỏ hơn giới hạn upload Canvas, giải nén thử ra thư mục tạm & liệt kê kiểm tra đủ file bắt buộc (không lọt `./models/`, `.venv/`, `.git/`, `__pycache__/`).

### 6.2. Quy cách đóng gói tệp `.zip` nộp Canvas

* **BẮT BUỘC có trong `.zip`:**
  * `inference.py`, `public_test_submission.csv`, `README.md`, `requirements.txt`
  * `config/inference_config.json`, `scripts/download_models.py`
  * `src/` (`split_data.py`, `chunker.py`, `aligner.py`, `glossary.py`, `prompt_builder.py`, `train_qlora.py`, `eval_metrics.py`, `eval.py`)
  * `notebooks/` (`eda_and_align.ipynb`, `baseline_nmt.ipynb`, `train_bidirectional.ipynb`)
  * `data/splits/public_test.csv`, **`data/splits/train_aligned_base.csv`**, `data/glossary/legal_glossary.json`, `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md`
  * `report/Final_Report.pdf`
* **LOẠI TRỪ khỏi `.zip`:** `./models/` *(đã đăng Public trên HF)*, `.venv/`, `.git/`, `__pycache__/`, `.ipynb_checkpoints/`, file mock/temp/cache.

### 6.3. Phân công trọng tâm bảo vệ vấn đáp (`14/01/2027`)

| Chủ đề câu hỏi vấn đáp | Người trả lời chính | Nội dung bắt buộc nắm chắc |
| :--- | :--- | :--- |
| **Dữ liệu, Alignment dùng chung, Glossary tĩnh, Baseline NMT & Metric thuật ngữ** | **TV1** | Chia phân tầng theo `category` chống rò rỉ, lý do `aligner.py` gọi chung `chunker.py`, lọc `[0.62, 1.45]` & subsampling phân tầng, Glossary tĩnh + cách tính Terminology Correctness/Consistency & Legal Auto Accuracy |
| **Benchmark chọn Model `≤ 3B`, Prompt, QLoRA & Ablation** | **TV2** | Tiêu chí chọn backbone (BLEU vs tốc độ), loại `Qwen2.5-3B` (3.09B), subsampling 1 epoch cho Kaggle T4, completion-only loss, `fp16` trên T4/P100, merge FP16 đúng chuẩn và diễn giải Ablation Zero-shot → Run 1 → Run 2 |
| **Chunking, Hậu xử lý, `inference.py` 1 pha, `eval.py` & Hiệu năng local** | **TV3** | Thuật toán tách/ghép công văn pháp luật thực tế, tại sao cắt bỏ suy luận 2 pha để tối ưu độ ổn định & tốc độ, `left-padding` + Dynamic Token-Budget Batching trên RTX 4050 6GB, đo Peak VRAM/RAM (`psutil` RSS) và thiết kế Human Rubric đoạn trích 7 lĩnh vực |

> [!NOTE]
> Ngày **13/01/2027**, cả 3 thành viên dành 60–90 phút diễn tập vấn đáp chéo để mỗi người nắm tổng quan mảng của 2 bạn còn lại.

---

## 7. Ma trận đối chiếu yêu cầu đề bài & Nhật ký thay đổi (v3.1 → v3.2)

### 7.1. Ma trận đối chiếu yêu cầu đề bài PDF

| Mục đề | Yêu cầu của đề bài | Hạng mục đáp ứng trong kế hoạch v3.2 | Phụ trách | Cách kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| **Mục 1** | Dịch **toàn bộ** văn bản pháp luật **hai chiều** Anh ↔ Việt | `src/chunker.py` (tầng 2), `inference.py` xử lý trọn tài liệu cho cả `en2vi` & `vi2en` | TV2, TV3 | Chạy full `val_split.csv` & `public_test.csv` đủ 2 chiều |
| **Mục 1** | Thể hiện chính xác **quyền, nghĩa vụ, điều kiện, ngoại lệ** | Bảng `modals_and_conditions` trong `legal_glossary.json`, prompt quy tắc rõ, Human Rubric chấm mù | TV1, TV2, TV3 | `compute_legal_auto_accuracy` + `rubric_sheet.csv` |
| **Mục 1** | Sử dụng **thuật ngữ nhất quán** toàn văn bản | Static Glossary thống nhất cho mọi chunk + chunk lớn bảo toàn điều khoản | TV1, TV2, TV3 | `compute_terminology_consistency` (kèm `ref_aware`) |
| **Mục 1** | Giữ nguyên **số liệu, thời hạn, ký hiệu, tham chiếu điều khoản, cấu trúc Markdown** | `postprocess_translation` cảnh báo + `compute_legal_auto_accuracy` (bỏ dấu `doc_codes`, `cross_references`, chuẩn hóa ngày, `markdown_structure` sát dữ liệu thật) + `reconstruct_markdown` | TV1, TV3 | Unit test chunker + báo cáo `eval_metrics.py` |
| **Mục 2** | 1.004 cặp (7 lĩnh vực): Train 854 `.csv`, Public Test 50 `.xlsx`/`.csv`, Private Test | `src/split_data.py` ưu tiên `data/` → `data/raw/` → gốc (dự phòng `.xlsx` bằng `openpyxl`), khử 18 cặp trùng → 836 bài duy nhất, phân tầng `category` | TV1 | Assert `len(train)+len(val)==836` & giao rỗng hash, `len(public_test)==50` |
| **Mục 3** | Mỗi mô hình **`≤ 3B` tham số** | `Qwen2.5-1.5B-Instruct` (~1.54B) / `Qwen3-1.7B` (~1.7B card, có thể ~2.0B thực tế) / dự phòng `vinai-translate-v2` (~611M/chiều); loại `Qwen2.5-3B` (3.09B) | TV2 | `assert sum(p.numel()) <= 3_000_000_000` khi chọn & sau merge |
| **Mục 3** | Được phép dùng pretrained, fine-tune, augment dữ liệu | QLoRA 2 Run lõi + `aug_bidirectional.csv` nội tại | TV1, TV2 | Bảng Ablation + `data_card.md` |
| **Mục 3** | Hệ thống chạy **local, không gọi API bên ngoài** | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True` trong `inference.py` + fallback CPU `float32` | TV3 | Chạy thử `inference.py` khi ngắt mạng |
| **Mục 4** | Đánh giá đủ **6 tiêu chí** (SacreBLEU, Term Correctness, Term Consistency, Legal Accuracy, Inference Time, Peak Memory) cho cả 2 chiều | `src/eval.py` (`13a` chính, `intl`/`chrF++` phụ, signature) + `src/eval_metrics.py` (kèm `ref_aware` & `cross_references`) + Human Rubric mù + VRAM/`psutil` RSS | TV1, TV2, TV3 | `eval_run*.json`, `eval_public.json`, `rubric_sheet.csv` |
| **Mục 5** | Nộp mã nguồn xử lý dữ liệu, huấn luyện, `inference.py` + **`README.md`** | Đầy đủ `src/`, `notebooks/`, `inference.py`, `requirements.txt`, `README.md` đủ 10 mục bắt buộc | TV1, TV2, TV3 | Clean-Machine Test của TV2 |
| **Mục 5** | Nộp **`public_test_submission.csv`** do hệ thống tạo cho cả 2 chiều | Sinh sớm Ngày 8–9 ở thư mục gốc bằng CLI chuẩn + kiểm định + chấm `eval_public.json` | TV3 (TV1 kiểm chéo) | Script assert `len == 50`, đúng cột/thứ tự/UTF-8 |
| **Mục 5** | Nộp kèm **dữ liệu tăng cường** + nguồn, phương pháp tạo, cách dùng | Đưa cả `data/splits/train_aligned_base.csv` & `data/augmented/aug_bidirectional.csv` + `data_card.md` vào `.zip` | TV1 | Kiểm tra danh sách file trong `.zip` sau giải nén |
| **Mục 5** | Checkpoint **Hugging Face Public** + link & **cấu hình từng chiều** trong `README.md` | Repo HF Public (kèm `inference_config.json` & Model Card từng chiều) + ghi đầy đủ trong `README.md` | TV2, TV3 | Mở link bằng trình duyệt ẩn danh |
| **Mục 5** | Viết **report PDF** & đóng tất cả thành **`.zip` nộp Canvas** | Ghép `part1` + `part2` + `part3` (kèm Public Test, hạn chế metric, bảng đóng góp) → `report/Final_Report.pdf` → `.zip` | TV3 (+ TV1, TV2) | Kiểm tra font PDF, dung lượng `.zip`, giải nén thử |
| **Mục 6** | *(Khuyến nghị)* LoRA trên Kaggle & gộp adapter trước khi đăng HF | QLoRA 4-bit NF4 `fp16` trên Kaggle #1/#2; merge lên base model `torch.float16` | TV2 | Smoke test sau merge + kiểm định 3B |
| **Mục 7** | `inference.py` ở gốc, chạy đúng CLI với `./models` không sửa code | `python inference.py --input private.csv --model_dir ./models --output predictions.csv`; tự dò config theo `<model_dir>` → `config/` → default, resolve theo `__file__` | TV3 | Clean-Machine Test (TV2) chạy nguyên lệnh gốc |
| **Mục 7** | `private.csv` UTF-8 có `sample_id` và **≥ 1 trong 2 cột**; dịch **độc lập** từng cột có nội dung | Đọc `utf-8-sig`, `dtype={"sample_id": str}`, `keep_default_na=False`, bỏ cột thừa; xử lý `en`/`vi` độc lập | TV3 | Pass đủ 6 file mock biên |
| **Mục 7** | Public Test: xuất từ Excel sang CSV trước khi chạy | Đã có `en-vi-public_test.csv` + dự phòng chuyển từ `.xlsx` bằng `openpyxl` trong `src/split_data.py` | TV1 | Kiểm tra `data/splits/public_test.csv` (50 dòng) |
| **Mục 8** | Kết quả UTF-8, **giữ nguyên thứ tự & mã tài liệu**, 50 bản ghi, đúng cột `sample_id,vi_prediction,en_prediction` (En→Vi, Vi→En) | `dtype={"sample_id": str}`, ghi `utf-8` + `lineterminator="\n"`, kiểm tra bằng `pandas.read_csv()` | TV3, TV1 | Script assert schema/thứ tự/ID/số lượng |
| **Mục 9** | Nộp trước **`23:59 12/01/2027`**; vấn đáp **`14/01/2027`** | Mục tiêu nội bộ nộp trước `20:00 12/01/2027` (đệm 4h); diễn tập mock Q&A Ngày 13/01 | Cả nhóm | Nộp Canvas đúng hạn & hoàn thành Q&A |

### 7.2. Nhật ký thay đổi từ v3 lên v3.1

1. **Offline tuyệt đối:** Thêm `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True` trong `inference.py` và bước kiểm thử khi ngắt mạng.
2. **Độc lập thư mục làm việc & thiết bị:** Thứ tự tìm config `<model_dir>/inference_config.json` → `config/inference_config.json` → default; resolve đường dẫn theo `Path(__file__).resolve().parent`; TV2 upload `inference_config.json` lên gốc HF; fallback CPU `float32` nếu máy chấm không có CUDA.
3. **Bảo toàn `sample_id` & cột thừa:** Đọc CSV với `dtype={"sample_id": str}` và `keep_default_na=False`, bỏ qua cột thừa và không phụ thuộc thứ tự cột.
4. **Dự phòng `.xlsx`:** `src/split_data.py` ưu tiên `.csv`, fallback `.xlsx` bằng `openpyxl`; thêm `openpyxl` vào `requirements.txt`.
5. **Tham chiếu điều khoản & ngày tháng:** `compute_legal_auto_accuracy` bổ sung `cross_references` và chuẩn hóa ngày tháng xuyên ngôn ngữ (chỉ so phần số).
6. **Chống vòng lặp metric thuật ngữ:** Thêm `refs: list[str] | None = None` và khóa `ref_aware` vào `compute_terminology_correctness` & `compute_terminology_consistency`.
7. **Chuẩn hóa SacreBLEU:** Dùng `13a` làm chỉ số chính cho cả 2 chiều; `intl` (Vi) và `chrF++` là chỉ số phụ; thay `\n` bằng dấu cách trước khi chấm; luôn in signature.
8. **Chấm thêm Public Test:** Xuất `eval_public.json` chỉ để báo cáo (CẤM dùng để chọn checkpoint hay chỉnh tham số).
9. **Chống lặp khi sinh LLM:** Chạm `max_new_tokens` hoặc lặp 8-gram ≥ 4 lần → retry với `repetition_penalty=1.1` (`repetition_retry_penalty`), vẫn lỗi → chia đôi chunk.
10. **Mở rộng test biên:** Tăng từ 4 lên **6 mock** (thêm `mock_extra_cols.csv` & `mock_numeric_ids.csv`) + 1 lượt test offline.
11. **Checklist `README.md`:** Liệt kê đủ 10 mục bắt buộc (gồm lệnh cài `torch` CUDA `cu124`, cấu hình từng chiều, chuỗi lệnh tái lập, ghi chú Windows/Linux).
12. **Nộp đủ dữ liệu tự tạo:** Đưa `train_aligned_base.csv` vào `.zip` và mô tả trong `data_card.md`; làm rõ Run 2 chỉ train trên `aug_bidirectional.csv`; kiểm tra dung lượng & giải nén `.zip`.
13. **Human Rubric chấm mù:** So sánh mù Baseline vs Final (`14 đoạn × 2 hệ thống`), báo cáo trung bình ± SD & mức đồng thuận; thêm cờ `--pred_b` cho `src/eval.py`.
14. **Bổ sung báo cáo:** Thêm kết quả Public Test, hạn chế của metric tự xây và bảng đóng góp thành viên.
15. **Đính chính tham số `Qwen3-1.7B`:** Ghi rõ ~1.7B theo model card (`sum(p.numel())` có thể ~2.0B do embedding, vẫn ≤ 3B, xác nhận bằng `assert`).
16. **Đồng bộ mốc nhỏ:** Thống nhất Baseline NMT full val là "Ngày 4–5" và Rubric là "14 đoạn × 2 hệ thống" trên cả 5 file.

### 7.3. Nhật ký thay đổi từ v3.1 lên v3.2 (kiểm chứng trực tiếp dữ liệu thật)

1. **Đường dẫn dữ liệu thô:** Dữ liệu thực tế đặt trực tiếp tại `data/en-vi-train.csv` và `data/en-vi-public_test.csv`; `split_data.py` tìm theo thứ tự `data/` → `data/raw/` → thư mục gốc.
2. **Khử 18 cặp trùng nội dung trong `en-vi-train.csv`:** 854 dòng train chỉ có `837` văn bản EN / `836` văn bản VI duy nhất (chủ yếu trùng giữa 2 `category` khác nhau); đã xác nhận `0` trùng giữa train và public test. `split_data.py` khử trùng theo thành phần liên thông `(en_hash, vi_hash)` → **836 tài liệu duy nhất** → chia 90/10 thành **`~752` train / `~84` val** kèm `assert` giao rỗng cả `sample_id` lẫn hash nội dung EN & VI.
3. **Đính chính đặc thù cấu trúc dữ liệu thật:** `0/854` tiêu đề `#` (thay cho `3/854`), `0/854` in đậm `**Điều X.**` (thay cho `208/854` vốn là dòng kẻ `*****`/`********`; `**` chú thích chỉ `3/854` bài), `0/854` bảng pipe `|...|` (bảng thực tế căn bằng khoảng trắng), `105/854` bài không chia Điều chặt / `59–72/854` lỏng (thay cho `81/854`), `59/854` bài VI + `1/854` EN chứa NFD (`4/50` bài VI ở public test), chỉ **~58/854 bài** vừa `3072` tokens cho mức `doc`.
4. **Sửa `chunker.py` tầng 1 & `aligner.py`:** Bỏ bắt buộc `\n\s*\n` trước `Article|Điều` (tránh tụt bài khớp từ `627/854` xuống `504/854`), hỗ trợ biến thể `.-`/`:`/cuối dòng, và dùng khóa kép **`(subdoc_idx, article_num)`** để hỗ trợ `34–35` bài reset `Điều 1`/`Article 1` trong khi vẫn lọc trích dẫn lạc thứ tự.
5. **Chuẩn hóa `doc_codes` & `markdown_structure`:** Bỏ dấu tiếng Việt (`Đ→D`/NFKD) + in hoa khi so `doc_codes` (vì `573/854` bài VI có `NĐ-` ↔ `551/854` bài EN có `ND-`); `markdown_structure` bám cấu trúc thật (số đoạn, điều/chương/khoản, Quốc hiệu, dòng kẻ `-----`/`*****`, kèm dự phòng `#` và bảng pipe).
6. **Môi trường Python & venv:** Dùng `python -m venv .venv` (không dùng `conda`), ưu tiên Python 3.12 và PyTorch CUDA `cu124` *(hoặc kiểm tra wheel tương thích nếu dùng Python 3.13)*.
