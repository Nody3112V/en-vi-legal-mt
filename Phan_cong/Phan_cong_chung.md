# Kế Hoạch Phân Công Công Việc Chi Tiết — Dự Án Dịch Máy Văn Bản Pháp Luật Anh – Việt

> **Phiên bản đã tối ưu & kiểm định trên dữ liệu thực tế** (đối chiếu đầy đủ yêu cầu đề bài, ràng buộc `≤ 3.00B` tham số nghiêm ngặt, dữ liệu thật `en-vi-train.csv` / `en-vi-public_test.csv`, tối ưu cho **Windows, Python 3.12, GPU RTX 3050 6GB VRAM** và lộ trình 12 ngày: **01/01/2027 → 12/01/2027**).

---

## 1. Tổng quan bài toán, Ràng buộc kỹ thuật & Phân vai

* **Bài toán:** Xây dựng hệ thống dịch máy **toàn bộ văn bản pháp luật** hai chiều (**Anh → Việt** và **Việt → Anh**) thuộc 7 lĩnh vực pháp luật.
* **Yêu cầu chất lượng:** Thể hiện chính xác quyền và nghĩa vụ của từng chủ thể, điều kiện và ngoại lệ; giữ nhất quán thuật ngữ pháp lý xuyên suốt toàn văn bản; bảo toàn nguyên vẹn số liệu, thời hạn, ký hiệu văn bản, tham chiếu giữa các điều khoản và cấu trúc Markdown gốc.
* **Dữ liệu:** 1.004 cặp tài liệu thuộc 7 lĩnh vực pháp luật (`Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`):
  * `en-vi-train.csv`: **854 cặp** tài liệu huấn luyện (~96.7 MB, thực tế có **6 cột**: `sample_id, category, english_path, vietnamese_path, english_markdown, vietnamese_markdown`).
  * `en-vi-public_test.csv` *(xuất từ `.xlsx` trong đề)*: **50 cặp** tài liệu kiểm thử công khai (~5.68 MB, cũng có **6 cột** như trên; `split_data.py` hỗ trợ đọc cả `.csv` sẵn có ở thư mục gốc hoặc `data/raw/` lẫn `.xlsx`).
  * **Private Test (ẩn):** Tệp `private.csv` mã hóa UTF-8, gồm `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`.
  * **Đặc thù văn bản thực tế:** Nội dung `*_markdown` chủ yếu là công văn pháp luật **căn lề bằng khoảng trắng** (Quốc hiệu – Tiêu ngữ 2 cột), **ngắt dòng cứng ~100 ký tự/dòng**, rất ít tiêu đề `#` (`3/854` bài), **`0/854` bài có bảng pipe `|...|`**, có `208/854` bài tiếng Việt in đậm `**Điều X.**`, `81/854` bài không chia `Điều/Article`, và `59/854` bài tiếng Việt chứa ký tự tổ hợp **Unicode NFD**. Trung vị mỗi bài rất dài (**4.302 từ EN / 5.512 từ VI**).
* **Ràng buộc bắt buộc từ đề bài:**
  * Mỗi mô hình có tối đa **3 tỷ tham số (`≤ 3.000.000.000` tham số)**.
  * Được phép dùng mô hình huấn luyện trước, tinh chỉnh (khuyến nghị LoRA trên Kaggle, gộp adapter vào mô hình gốc trước khi đăng công khai lên Hugging Face) và tăng cường dữ liệu (**nếu có augment phải nộp kèm dữ liệu đã tạo và mô tả rõ nguồn, phương pháp tạo, cách sử dụng khi huấn luyện**).
  * Hệ thống chạy hoàn toàn **local**, không gọi API bên ngoài.
* **Mốc thời gian cứng:**
  * **Hạn nộp bài (`.zip` trên Canvas):** `23:59 ngày 12/01/2027` *(mục tiêu nội bộ nộp trước `20:00` để có 4 giờ đệm)*.
  * **Bảo vệ vấn đáp:** `14/01/2027`.
* **Tài nguyên của nhóm:** 3 tài khoản Kaggle miễn phí (~30 giờ GPU T4×2 / P100 mỗi tuần/tài khoản, lưu ý **chỉ hỗ trợ `fp16`, không hỗ trợ `bf16` gốc**, giới hạn ổ đĩa ~20 GB) và máy cá nhân **Windows, Python 3.12, GPU RTX 3050 6GB VRAM** để kiểm thử & chạy suy luận.

### Bảng phân vai 3 mảng cân bằng, không trùng lặp

| Vai trò | Họ và tên | Mảng phụ trách chính | Tài nguyên GPU chính |
| :--- | :--- | :--- | :--- |
| **Thành viên 1 (TV1)** | `[Điền tên]` | **Dữ liệu, Parallel Alignment, Glossary & Augmentation**: Split phân tầng 7 lĩnh vực, EDA song ngữ Anh–Việt, `src/aligner.py`, `src/glossary.py` (tĩnh + động theo văn bản), tăng cường dữ liệu nội tại + `data_card.md`, đồng chấm Human Rubric & viết `report/part1_data_glossary.md` | Local CPU + dùng chung Kaggle #1 (sau Ngày 4 nhường TV2 chạy Ablation) |
| **Thành viên 2 (TV2)** | `[Điền tên]` | **Huấn luyện QLoRA 2 chiều, Ablation & Checkpoint HF**: Chốt `src/prompt_builder.py`, Baseline SLM Zero-shot, `src/train_qlora.py`, chạy 3 vòng Ablation trên Kaggle, merge LoRA đúng chuẩn trên base FP16, kiểm tra `≤ 3.00B` tham số, đăng Hugging Face Public, đồng chấm Human Rubric & viết `report/part2_modeling_ablation.md` | Kaggle #2 (+ Kaggle #1 từ Ngày 5 trở đi để chạy song song các Run) |
| **Thành viên 3 (TV3)** | `[Điền tên]` | **Chunker, Inference tối ưu, Đánh giá 5 tiêu chí, Baseline NMT & Đóng gói**: `src/chunker.py` + hậu xử lý, `src/eval.py` (đủ 5 tiêu chí + Peak VRAM/RAM), Baseline NMT (`EnViT5`/`NLLB`), `inference.py`, `scripts/download_models.py`, sinh `public_test_submission.csv`, `README.md`, `requirements.txt`, biên tập `Final_Report.pdf` & đóng gói `.zip` | Kaggle #3 (chạy Baseline NMT) + GPU local 6–8 GB VRAM |

> [!TIP]
> **Vì sao phân vai theo trục *Data — Modeling — System/Eval* thay vì tách *En→Vi / Vi→En*?**
> Vì dữ liệu huấn luyện là **cặp song song** nên tách 2 người tự làm EDA/Glossary/Alignment sẽ trùng lặp 100%, dễ lệch thuật ngữ giữa 2 chiều và làm TV3 thành nút cổ chai ở cả đầu lẫn cuối dự án. Cách phân vai mới giúp 3 người chạy **song song ngay từ Ngày 1**, không trùng việc và chia đều tải viết báo cáo/chấm rubric.

---

## 2. Kiến trúc hệ thống & Chiến lược đáp ứng 5 tiêu chí đánh giá

Nhóm áp dụng thiết kế **1 mô hình SLM 2 chiều thống nhất (`≤ 3.00B` tham số)** đặt trực tiếp trong `./models/`, sử dụng **instruction + direction tag** riêng biệt để thực hiện cả hai chiều **Anh → Việt** và **Việt → Anh**.

* **Ưu tiên #1 (Mô hình chính):** `Qwen2.5-1.5B-Instruct` (~**1.54B** tham số) hoặc `Qwen3-1.7B` (~**1.72B** tham số — **bắt buộc tắt chế độ suy luận `enable_thinking=False`** khi train và inference để tránh sinh chuỗi `<think>` thừa làm chậm tốc độ và hỏng đầu ra).
  * Trọng số FP16 chỉ khoảng **3.1–3.5 GB VRAM** → chạy mượt trên GPU 6–8 GB VRAM **không cần 4-bit `bitsandbytes`**, vừa tránh OOM vừa giữ tốc độ suy luận nhanh.
  * Tận dụng gấp đôi lượng mẫu huấn luyện (tín hiệu song ngữ hai chiều) giúp cải thiện khả năng căn chỉnh khái niệm pháp lý giữa Anh và Việt.
  * **Nạp 1 lần duy nhất** trong `inference.py` khi dịch cả hai chiều → giảm gần một nửa thời gian khởi tạo/nạp mô hình và giữ Peak VRAM thấp.
* **Phương án đối chiếu (nếu còn dư ngân sách GPU Kaggle):** `Gemma-2-2B-it` (~**2.61B** tham số) để so sánh trade-off chất lượng vs tốc độ/VRAM trên `val_split.csv`.
* **Vì sao LOẠI `Qwen2.5-3B-Instruct`:** Thực tế mô hình này có **~3.09B tham số** (`3,085,938,688` > `3,000,000,000`), tiềm ẩn rủi ro vi phạm trực tiếp ràng buộc `≤ 3B` nếu kiểm tra tự động nghiêm ngặt, đồng thời bản FP16 (~6.2 GB chỉ riêng trọng số) rất dễ OOM hoặc buộc phải lượng tử hóa 4-bit (chậm) trên GPU 6–8 GB VRAM.
* **Cặp Baseline đối chiếu (`≤ 3B`):**
  1. **Baseline NMT truyền thống:** `EnViT5-base` (~275M) hoặc `NLLB-200-distilled-600M` (TV3 chạy trên Kaggle #3).
  2. **Baseline SLM Zero-shot:** Mô hình chính (`Qwen2.5-1.5B-Instruct` hoặc `Qwen3-1.7B`) chưa fine-tune (TV2 chạy).

### Ánh xạ 5 tiêu chí đánh giá (+ Peak Memory) sang giải pháp kỹ thuật

| Tiêu chí đánh giá | Giải pháp kỹ thuật & Cách đo lường | Phụ trách |
| :--- | :--- | :--- |
| **1. Translation Quality (`SacreBLEU`)** | Fine-tune QLoRA 2 chiều trên dữ liệu căn chỉnh cấp điều khoản + Augmentation nội tại chất lượng cao. Đo bằng `sacrebleu` trên `val_split.csv` với **tokenizer và signature ghi rõ** trong bảng kết quả (`intl`/`13a` cho Vi và `13a` cho En — hoặc `chrf++` bổ sung để đối chiếu). | TV1, TV2 & TV3 |
| **2. Terminology Correctness** | Xây dựng **Glossary pháp lý 2 chiều** từ `train_split.csv` theo 7 lĩnh vực, bơm các thuật ngữ xuất hiện trong chunk vào prompt khi train & inference. Đo tỷ lệ khớp thuật ngữ kỳ vọng trong `src/eval.py`. | TV1 & TV2 |
| **3. Terminology Consistency** | Kết hợp **(a)** Glossary tĩnh từ tập train + **(b)** **Dynamic Per-Document Glossary** (bắt cả mẫu ngoặc đơn `sau đây gọi là...` / `hereinafter referred to as...` lẫn `Điều 2. Giải thích từ ngữ` / `Article 2. Definitions`) bằng **suy luận 2 pha**: Pha 1 dịch batch các chunk chứa định nghĩa trước để trích cặp `doc_memory[sample_id] = [(src, tgt), ...]`; Pha 2 gắn cố định vào mọi chunk còn lại. Đo độ nhất quán ánh xạ 1-1 trong cùng một tài liệu. | TV1, TV2 & TV3 |
| **4. Legal Translation Accuracy** | **(a)** Chuẩn hóa ánh xạ động từ tình thái & điều kiện/ngoại lệ (*shall / must / may / shall not / unless / notwithstanding / provided that* ↔ *phải / có nghĩa vụ / có quyền / không được / trừ trường hợp / bất kể / với điều kiện là*); **(b)** Hậu kiểm tự động số liệu, ngày/thời hạn, ký hiệu văn bản, tham chiếu chéo & cấu trúc Markdown; **(c)** **Human Rubric** chấm thủ công trên mẫu phân tầng **đủ 7 lĩnh vực** (14–21 tài liệu, thang 1–5 về quyền, nghĩa vụ, điều kiện, ngoại lệ). | TV1, TV2 & TV3 |
| **5. Inference Time & Peak Memory** | Nạp **1 mô hình FP16 duy nhất** cho cả 2 chiều; **suy luận 2 pha** + **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072` an toàn cho RTX 3050 6GB với `vocab_size = 151,936`, `logits_to_keep = 1` nếu hỗ trợ, **left-padding**, sắp xếp theo chiều dài); `max_new_tokens` động theo độ dài chunk đầu vào; greedy decoding (`do_sample=False`, `use_cache=True`). Đo thời gian trung bình (giây/tài liệu), **Peak VRAM** (`torch.cuda.max_memory_allocated()` & `max_memory_reserved()`), **Peak CPU RAM** (`psutil` RSS — **không** dùng `tracemalloc` vì bỏ sót tensor C++ của PyTorch). | TV3 |

---

## 3. Giao ước chung bắt buộc (Interface Contract)

Cả 3 thành viên chốt thống nhất 5 quy ước dưới đây trong **Ngày 1** trước khi tách nhánh làm việc song song:

### 3.1. Cấu trúc thư mục dự án (thống nhất duy nhất)

```text
en-vi-legal-mt/
├── inference.py                     # Đặt ở thư mục gốc, chạy trực tiếp theo CLI đề bài
├── public_test_submission.csv       # Đặt ở thư mục gốc (tránh mâu thuẫn với README/DoD)
├── requirements.txt                 # Khóa rõ phiên bản thư viện đã kiểm thử
├── README.md                        # Hướng dẫn cài đặt, link HF, cấu hình từng chiều, lệnh chạy
├── config/
│   └── inference_config.json        # Siêu tham số suy luận riêng cho từng chiều (En→Vi, Vi→En)
├── scripts/
│   └── download_models.py           # Tải checkpoint HF công khai thẳng vào ./models/
├── data/
│   ├── raw/                         # en-vi-train.csv, en-vi-public_test.csv (hoặc .xlsx; có thể đặt ở gốc)
│   ├── splits/                      # train_split.csv (90%), val_split.csv (10%), val_fast.csv (21 bài), public_test.csv
│   ├── augmented/                   # aug_bidirectional.csv + data_card.md (bắt buộc nếu augment)
│   └── glossary/                    # legal_glossary.json (bảng ánh xạ 2 chiều theo 7 lĩnh vực)
├── src/
│   ├── split_data.py                # Chia train/val phân tầng seed=42 + chuyển Excel→CSV UTF-8
│   ├── aligner.py                   # Căn chỉnh song song Markdown En↔Vi cho dữ liệu huấn luyện
│   ├── glossary.py                  # Tra cứu Glossary tĩnh + trích xuất định nghĩa cục bộ theo văn bản
│   ├── prompt_builder.py            # Module dựng prompt DUY NHẤT dùng chung cả train & inference
│   ├── chunker.py                   # Chunking đơn ngữ bảo toàn Markdown + ghép nối + hậu xử lý
│   ├── train_qlora.py               # Pipeline fine-tune QLoRA nhận config qua tham số (không copy code)
│   └── eval.py                      # Bộ đo tự động đủ 5 tiêu chí + Peak VRAM/RAM + xuất file Rubric
├── notebooks/
│   ├── eda_and_align.ipynb          # EDA song ngữ, kiểm tra chất lượng căn chỉnh & augmentation (TV1)
│   ├── train_bidirectional.ipynb    # Notebook Kaggle gọi src/train_qlora.py (TV2)
│   └── baseline_nmt.ipynb           # Notebook Baseline NMT truyền thống (TV3)
├── models/                          # Chứa trực tiếp checkpoint đã merge FP16 (config.json, safetensors, tokenizer)
└── report/
    ├── part1_data_glossary.md       # Phần viết của TV1
    ├── part2_modeling_ablation.md   # Phần viết của TV2
    ├── part3_system_eval.md         # Phần viết của TV3
    └── Final_Report.pdf             # Báo cáo tổng hợp cuối cùng xuất PDF
```

### 3.2. Quy ước chống rò rỉ dữ liệu & chống lệch Prompt

* **Tập Validation cố định (chống rò rỉ & tiết kiệm GPU):** Chia 854 cặp trong `en-vi-train.csv` tỷ lệ **90/10** (`seed=42`, phân tầng theo cột `category` gồm đúng 7 lĩnh vực) thành `train_split.csv` (~768 cặp) và `val_split.csv` (~86 cặp, **~2,0–2,2 triệu output tokens** cho cả 2 chiều).
  * Tạo thêm tập con phân tầng **`data/splits/val_fast.csv` (~21 tài liệu = 3 bài × 7 lĩnh vực, đủ ngắn–vừa–dài, ~20–25% tổng token)** bên trong `val_split.csv` để chạy nhanh các vòng tinh chỉnh/thử nghiệm và **dùng lại chính 21 tài liệu này cho chấm Human Rubric**. Chỉ chạy full 86 bài `val_split.csv` (song song trên **Kaggle `T4×2`**) ở các mốc chốt chính.
  * **Chuẩn hóa Unicode NFC bắt buộc ở cả 4 điểm:** ngay trong `src/split_data.py`, đầu vào `src/glossary.py`, đầu vào/đầu ra `inference.py`, và trước khi tính điểm trong `src/eval.py`.
  * **Cấm tuyệt đối** đưa bất kỳ mẫu nào từ `val_split.csv` hoặc `public_test` vào quá trình trích xuất Glossary tĩnh hay Augmentation.
* **Một nguồn sự thật cho Prompt (`src/prompt_builder.py`):** Cả `src/train_qlora.py` (TV2) và `inference.py` (TV3) **bắt buộc import cùng hàm dựng prompt** từ `src/prompt_builder.py` — tuyệt đối không viết lại prompt thủ công ở hai nơi để tránh train/inference mismatch.
* **Cơ chế làm việc không phụ thuộc (Unblocking):** Ngay Ngày 1–2, TV3 dùng trực tiếp checkpoint gốc chưa tinh chỉnh (`Qwen2.5-1.5B-Instruct` hoặc `Qwen3-1.7B`) tải vào `./models/` để phát triển, kiểm thử và benchmark `inference.py` + `src/eval.py` mà không cần chờ TV2 hoàn thành huấn luyện.

### 3.3. Quy ước CLI, cấu hình `./models` & CSV Markdown nhiều dòng

* **Lệnh CLI bắt buộc của `inference.py` (không sửa mã nguồn khi chấm):**
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
* **Chuẩn cấu trúc `./models/`:** Chứa trực tiếp toàn bộ file mô hình đã gộp (`config.json`, `model*.safetensors`, `tokenizer*.json`, `generation_config.json`). Hàm `download_models.py` tự động tải đúng về `./models/` (nếu `--model_dir` trỏ tới thư mục khác vẫn hoạt động đúng).
* **Quy chuẩn mã hóa UTF-8 & Multiline Markdown CSV:**
  * Đọc CSV đầu vào bằng `encoding="utf-8-sig"` (an toàn với file có hoặc không có BOM từ Excel/Windows).
  * Ghi CSV đầu ra bằng `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`) để **không vỡ cấu trúc CSV** khi văn bản Markdown chứa nhiều dấu xuống dòng `\n`, dấu phẩy `,` và dấu ngoặc kép `"`.
  * **Kiểm tra số bản ghi bằng `pandas.read_csv()`** (`len(df) == 50` với `public_test_submission.csv`), **không** dùng `wc -l` / đếm dòng văn bản vì nội dung Markdown chứa nhiều ký tự xuống dòng.
* **Xử lý an toàn mọi kịch bản cột của `private.csv`:**
  * Đầu ra luôn giữ nguyên thứ tự và giá trị `sample_id`, đúng 3 cột: `sample_id,vi_prediction,en_prediction` (trong đó `vi_prediction` = bản dịch **Anh → Việt**, `en_prediction` = bản dịch **Việt → Anh**).
  * Nếu chỉ có `english_markdown` → dịch `vi_prediction`, để `en_prediction` rỗng `""`.
  * Nếu chỉ có `vietnamese_markdown` → dịch `en_prediction`, để `vi_prediction` rỗng `""`.
  * Nếu có cả hai cột nhưng một số ô rỗng/`NaN` → dịch độc lập từng ô có nội dung, ô trống trả về `""`, không dừng chương trình.

---

## 4. Lộ trình thực hiện 12 ngày (Sprint Timeline & Milestones)

| Giai đoạn | Thời gian | TV1 (Data / Glossary / Aug) | TV2 (Train / Ablation / HF) | TV3 (Chunker / Inference / Eval) | Mốc đồng bộ (Sync Gate) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GĐ 0: Khởi động & Thông pipeline** | **Ngày 1–2**<br>*(01–02/01)* | Chạy `split_data.py` (train/val/public), EDA song ngữ & kiểm tra chuẩn Unicode NFC/NFD | Chốt `src/prompt_builder.py` (v1), xác nhận model chính (`≤ 3.00B`), chạy Baseline SLM Zero-shot | Dựng `src/chunker.py` (v1), `inference.py` (v1), `src/eval.py` khung cơ bản & chạy Baseline NMT (Kaggle #3) | **Mốc 1 (Cuối Ngày 2):** Khóa Interface Contract, chốt `train_split`/`val_split`, `inference.py` v1 chạy thông trên `public_test.csv` bằng base model |
| **GĐ 1: Dữ liệu & Ablation lõi** | **Ngày 3–6**<br>*(03–06/01)* | Hoàn tất `src/aligner.py`, `legal_glossary.json`, `src/glossary.py` (tĩnh + động), `aug_bidirectional.csv` + `data_card.md` *(bàn giao TV2 cuối Ngày 4)* | Viết `src/train_qlora.py`, chạy **Run 1** (LoRA Base) trên Ngày 3–4, chạy **Run 2** (+ Intrinsic Aug) trên Ngày 5–6 bằng Kaggle #1 & #2 | Hoàn thiện hậu xử lý trong `chunker.py`, đầy đủ 5 tiêu chí trong `src/eval.py`, tối ưu batching/left-padding/`psutil` trong `inference.py` | **Mốc 2 (Cuối Ngày 6):** Đã có dữ liệu Aug + Glossary chốt, kết quả Run 1 & Run 2 trên `val_split.csv`, bộ `eval.py` chạy tự động ổn định |
| **GĐ 2: Hoàn thiện model & Kiểm thử** | **Ngày 7–9**<br>*(07–09/01)* | Hỗ trợ phân tích lỗi dữ liệu/thuật ngữ & chấm Human Rubric (phần lĩnh vực phụ trách) | Chạy **Run 3** (+ Static & Dynamic Glossary), so sánh đối chiếu (thử `Gemma-2-2B-it` nếu dư giờ GPU), merge FP16, kiểm tra `≤ 3B`, đăng HF Public, chấm Human Rubric | Tích hợp checkpoint HF thật vào `./models/`, đo tổng hợp 5 tiêu chí + Peak VRAM/RAM local, kiểm thử kịch bản biên `private.csv`, chấm Human Rubric | **Mốc Freeze (Cuối Ngày 9):** Đóng băng checkpoint HF, code, prompt & `requirements.txt` *(chỉ sửa bug nghiêm trọng sau mốc này)* |
| **GĐ 3: Báo cáo, Đóng gói & Nộp bài** | **Ngày 10–12**<br>*(10–12/01)* | Viết `report/part1_data_glossary.md` + kiểm tra chéo `public_test_submission.csv` | Viết `report/part2_modeling_ablation.md` + kiểm tra độc lập clone/cài đặt/tải HF trên máy sạch | Sinh `public_test_submission.csv` cuối, hoàn thiện `README.md`, viết `report/part3_system_eval.md`, ghép `Final_Report.pdf`, đóng gói `.zip` | **Nộp Canvas (Trước `20:00` 12/01):** Hoàn tất kiểm tra checklist & nộp `.zip` (đệm 4 giờ trước hạn `23:59`) |
| **GĐ 4: Tập vấn đáp** | **Ngày 13–14**<br>*(13–14/01)* | Ôn toàn bộ câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn toàn bộ câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | Ôn toàn bộ câu hỏi chuyên sâu + diễn tập chung (mock Q&A) | **Bảo vệ vấn đáp (`14/01/2027`)** |

---

## 5. Phân công chi tiết theo 3 mảng cân bằng

### Mảng 1 — Thành viên 1: Dữ liệu, Parallel Alignment, Glossary & Augmentation

**Phạm vi tự chủ:** Toàn bộ chất lượng dữ liệu đầu vào, căn chỉnh song song cho huấn luyện, hệ thống từ điển thuật ngữ tĩnh/động và bộ dữ liệu tăng cường nội tại.

#### 5.1.1. Chia dữ liệu phân tầng & EDA song ngữ (`Ngày 1–2`)
- [ ] Viết `src/split_data.py`:
  * Tự tìm file đầu vào ở cả `data/raw/` lẫn thư mục gốc, hỗ trợ đọc cả `en-vi-public_test.csv` (6 cột thực tế) lẫn `.xlsx`.
  * Chuẩn hóa **Unicode NFC** cho cả 2 cột văn bản ngay khi xuất split (xử lý dứt điểm `59/854` bài tiếng Việt NFD).
  * Lấy cột `category` làm `domain` (fallback tách tiền tố trước `/` của `sample_id`), chia `en-vi-train.csv` tỷ lệ 90/10 (`seed=42`, phân tầng 7 lĩnh vực) → `train_split.csv`, `val_split.csv`, và trích thêm `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**, ngắn–vừa–dài) phục vụ đánh giá nhanh & Human Rubric.
  * Xuất `data/splits/public_test.csv` chuẩn UTF-8 (kiểm tra đủ **50 bản ghi** bằng `pandas.read_csv`).
- [ ] Thực hiện EDA song ngữ trên `notebooks/eda_and_align.ipynb`:
  * Phân bố độ dài token (mean, median, P95, P99, max) của cả `english_markdown` và `vietnamese_markdown` theo tokenizer mô hình chính.
  * Tần suất 7 lĩnh vực pháp luật và cấu trúc Markdown đặc trưng: tiêu đề (`#`, `##`), phân cấp (*Chương – Mục – Điều – Khoản – Điểm* ↔ *Chapter – Section – Article – Clause – Point*), bảng (`|...|`), số hiệu văn bản (`.../NĐ-CP`, `.../TT-...`), tham chiếu chéo, ngày tháng và tiền tệ.
  * Chuẩn hóa Unicode **NFC** cho tiếng Việt (tránh lỗi tách dấu NFD gây phân mảnh token) và kiểm tra lỗi mã hóa ký tự (không làm hỏng cú pháp Markdown).

#### 5.1.2. Căn chỉnh song song cho huấn luyện (`src/aligner.py` — `Ngày 3–4`)
> [!IMPORTANT]
> **Phân biệt rõ với `src/chunker.py` của TV3:** `aligner.py` dùng để **ghép cặp song song En↔Vi** ở cấp điều khoản/tiểu mục khi tạo dữ liệu huấn luyện (cả 2 bên phải khớp nội dung 1-1); còn `chunker.py` dùng để **tách văn bản đơn ngữ** khi suy luận.

- [ ] Xây dựng thuật toán căn chỉnh cấu trúc văn bản pháp luật song song từ `train_split.csv`:
  * Tách riêng phần mở đầu (Quốc hiệu – Tiêu ngữ 2 cột + Căn cứ) trước `Chapter I / Chương I` hoặc `Article 1 / Điều 1`.
  * Nhận diện điều khoản thực bằng regex `(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]` đứng đầu đoạn (sau `\n\s*\n`) **kèm kiểm tra chuỗi số điều tăng đơn điệu** (tránh nhầm tham chiếu chéo rớt dòng do ngắt dòng cứng ~100 ký tự).
  * Bổ sung phân cấp phụ cho `81/854` bài không có `Điều` và `988` `Điều` quá dài: `Chapter/Chương` → mục La Mã (`I.`, `II.`) → khoản (`1.`) → điểm (`a)`) → đoạn văn cách dòng trống (`\n\s*\n`). Vẫn giữ bảo toàn bảng `|...|` và `#` làm dự phòng cho Private Test.
- [ ] Lọc chất lượng cặp căn chỉnh: loại bỏ cặp lệch cấu trúc/số hiệu, cặp rỗng hoặc tỷ lệ độ dài `vi_chars / en_chars` ngoài khoảng **`[0.62, 1.45]`** (dựa trên số liệu thật: trung vị `0.89`, P01 `0.70`, P99 `1.30`); lưu mẫu kiểm tra ngẫu nhiên (manual spot-check ≥ 20 cặp).

#### 5.1.3. Glossary 2 chiều (Tĩnh + Động) & Tăng cường dữ liệu nội tại (`Ngày 3–4`)
- [ ] Trích xuất **Glossary pháp lý 2 chiều** từ `train_split.csv` (tuyệt đối không dùng `val_split.csv`) lưu tại `data/glossary/legal_glossary.json`, gồm:
  * Thuật ngữ chuyên ngành phân nhóm theo 7 lĩnh vực.
  * Bảng chuẩn hóa động từ tình thái, điều kiện & ngoại lệ: *shall / must* ↔ *phải / có nghĩa vụ*; *may / is entitled to* ↔ *có quyền / được phép*; *shall not / is prohibited from* ↔ *không được / nghiêm cấm*; *unless otherwise provided / except where* ↔ *trừ trường hợp*; *notwithstanding* ↔ *bất kể / mặc dù*; *provided that / subject to* ↔ *với điều kiện là / tùy thuộc vào*.
- [ ] Viết `src/glossary.py` cung cấp 3 chức năng dùng chung cho cả train & inference (luôn chuẩn hóa Unicode NFC đầu vào):
  1. Tra cứu nhanh các mục Glossary tĩnh có xuất hiện trong chunk đầu vào (giới hạn top-K mục liên quan để tiết kiệm context window).
  2. **Dynamic Per-Document Term Extractor:** Tự phát hiện cả mẫu ngoặc đơn (*"hereinafter referred to as..."*, *"(sau đây gọi là...)"*) lẫn định nghĩa đầu khoản tại **`Điều 2. Giải thích từ ngữ` / `Article 2. Definitions`** (`^\s*\d+\.\s+([^,\n]{3,60}?)\s+(?:là|means|is defined as)\b`).
  3. **`extract_doc_memory_from_translation(src_chunk, tgt_chunk, direction)`:** Trích cặp ánh xạ `(src_term, tgt_term)` sau Pha 1 của `inference.py` để truyền cố định sang Pha 2.
- [ ] Thực hiện **Data Augmentation nội tại** hoàn toàn từ `train_split.csv` (không API ngoài, không rò rỉ `val_split.csv`), **bắt buộc kiểm tra `src_tokens + tgt_tokens + 350 <= 3072`** bằng tokenizer `Qwen2.5-1.5B-Instruct` trước khi giữ mẫu (tuyệt đối không để `truncation` cắt mất đuôi bản dịch đích):
  1. **Đa mức độ cắt (Multi-granularity parallel slicing):** cặp toàn văn bản ngắn (`<= 3072` tổng tokens) + cặp cấp mục/điều khoản song ngữ từ `aligner.py`.
  2. **Cửa sổ gộp đa điều khoản (Multi-clause windows):** gộp 2–4 điều khoản liên tiếp (tự hạ số điều nếu vượt `3072` tokens) để mô hình học ngữ cảnh liên kết và nhất quán thuật ngữ xuyên đoạn.
  3. **Tùy chọn (nếu kịp tiến độ):** Back-translation / lọc lại mẫu bằng mô hình local `≤ 3B`, chỉ giữ mẫu qua bộ lọc tỷ lệ độ dài `[0.62, 1.45]` + bảo toàn số liệu/cấu trúc.
- [ ] Lưu kết quả tại `data/augmented/aug_bidirectional.csv` và viết đầy đủ `data/augmented/data_card.md` mô tả **nguồn dữ liệu, phương pháp tạo, bộ lọc chất lượng và cách đưa vào huấn luyện** (yêu cầu bắt buộc của đề bài nếu có augment).

#### 5.1.4. Kiểm thử chất lượng & Viết báo cáo phần 1 (`Ngày 7–11`)
- [ ] Đồng chấm **Human Rubric** (phân công 1 phần trong 14–21 mẫu phân tầng đủ 7 lĩnh vực) cùng TV2 & TV3.
- [ ] Phân tích lỗi định tính gắn với dữ liệu, Glossary và trường hợp biên căn chỉnh/nhất quán thuật ngữ.
- [ ] Viết hoàn chỉnh `report/part1_data_glossary.md` và kiểm tra chéo `public_test_submission.csv`.

**Tiêu chí hoàn thành (DoD — TV1):**
* Đủ `data/splits/{train_split,val_split,public_test}.csv`, không rò rỉ dữ liệu.
* Đủ `src/aligner.py`, `src/glossary.py`, `data/glossary/legal_glossary.json`.
* Đủ `data/augmented/aug_bidirectional.csv` + `data/augmented/data_card.md` rõ ràng, tái lập được.
* Hoàn tất phần chấm Rubric và `report/part1_data_glossary.md`.

---

### Mảng 2 — Thành viên 2: Huấn luyện QLoRA 2 chiều, Ablation & Đóng gói Checkpoint

**Phạm vi tự chủ:** Toàn bộ thiết kế Prompt, quy trình huấn luyện QLoRA tái sử dụng, thực nghiệm Ablation, gộp trọng số đúng chuẩn và phát hành checkpoint công khai lên Hugging Face.

#### 5.2.1. Chốt Prompt Contract & Baseline SLM Zero-shot (`Ngày 1–2`)
- [ ] Phối hợp TV1 & TV3 khóa giao diện `src/prompt_builder.py` (dùng chung cả train lẫn inference):
  * Hỗ trợ rõ 2 tag chiều dịch `en2vi` và `vi2en`, tùy chọn chèn `glossary_entries` (tĩnh + động).
  * Nhắc rõ các quy tắc bảo toàn: cấu trúc Markdown, số liệu, ngày/thời hạn, ký hiệu văn bản, tham chiếu chéo, quyền/nghĩa vụ/ngoại lệ; **chỉ xuất bản dịch, không thêm lời mở đầu hay giải thích**.
  * Nếu dùng `Qwen3-1.7B`, bắt buộc đặt **`enable_thinking=False`** trong chat template.
- [ ] Xác nhận số tham số chính xác của mô hình gốc bằng code: `assert sum(p.numel() for p in model.parameters()) <= 3_000_000_000`.
- [ ] Chạy **Baseline SLM Zero-shot** trên `val_split.csv` (lưu file dự đoán để TV3 chấm bằng `src/eval.py`).

#### 5.2.2. Xây dựng Pipeline QLoRA tái sử dụng & Chạy Ablation (`Ngày 3–8`)
- [ ] Viết `src/train_qlora.py` nhận cấu hình qua CLI/YAML (tránh nhân bản nhiều notebook khác nhau) và notebook `notebooks/train_bidirectional.ipynb` chạy trên Kaggle:
  * **Lưu ý kỹ thuật Kaggle T4/P100:** Dùng **`fp16=True` (tuyệt đối KHÔNG bật `bf16=True` vì GPU T4/P100 không hỗ trợ gốc)**; bật `gradient_checkpointing=True`; đặt `save_total_limit=2` để không vượt giới hạn ổ đĩa ~20 GB trên Kaggle; đặt **`max_seq_len = 3072` và `filter drop` mẫu vượt trần (tuyệt đối không `truncate` làm mất đuôi bản dịch đích & token `EOS`)**.
  * Áp dụng **Completion-only loss masking** (chỉ tính loss trên phần bản dịch đầu ra, không tính loss trên system/user prompt & Glossary).
  * LoRA config khuyến nghị: `r=16` hoặc `r=32`, `lora_alpha=32/64`, target `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`; cân bằng tỷ lệ mẫu hai chiều `En→Vi` và `Vi→En` trong mỗi epoch.
- [ ] Thực hiện **3 vòng Ablation trọng tâm** (dùng `val_fast.csv` 21 bài cho vòng tinh chỉnh nhanh; chạy full `val_split.csv` 86 bài song song trên **Kaggle `T4×2`** — `CUDA_VISIBLE_DEVICES=0` dịch `en2vi`, `1` dịch `vi2en` — ở các mốc chốt chính):
  1. **Run 1 (`LoRA Base`):** Fine-tune 2 chiều trên `train_split.csv` gốc (cắt song song cơ bản).
  2. **Run 2 (`LoRA + Intrinsic Aug`):** Fine-tune 2 chiều kết hợp `aug_bidirectional.csv` của TV1.
  3. **Run 3 (`LoRA + Aug + Glossary Prompting`):** Fine-tune kết hợp dữ liệu tăng cường + Glossary tĩnh & động (đảm bảo tỷ lệ dropout glossary hợp lý để mô hình không sụp khi chunk không có glossary).
- [ ] *(Tùy chọn nếu còn dư giờ GPU sau Ngày 7)* Chạy đối chiếu **1 mô hình thứ hai** (`Gemma-2-2B-it` ~2.61B hoặc `Qwen3-1.7B` vs `Qwen2.5-1.5B-Instruct`) để thêm chiều sâu so sánh trong báo cáo.
- [ ] Lưu lại log loss, siêu tham số, thời gian train và file dự đoán tốt nhất trên `val_split.csv` cho từng Run.

#### 5.2.3. Merge FP16, Kiểm định & Đăng tải Hugging Face Public (`Ngày 8–9`)
> [!CAUTION]
> **Không merge adapter trực tiếp lên mô hình 4-bit!** Phải nạp lại **mô hình gốc ở FP16** rồi mới gọi `PeftModel.from_pretrained(...).merge_and_unload()`, sau đó lưu checkpoint `safetensors` + tokenizer.

- [ ] Gộp trọng số LoRA của Run tốt nhất vào mô hình gốc FP16.
- [ ] Chạy script kiểm định tự động trước khi đẩy lên HF:
  * Xác nhận `total_params <= 3_000_000_000`.
  * Xác nhận nạp lại sạch bằng `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float16)` và sinh thử 1 mẫu En→Vi + 1 mẫu Vi→En không lỗi.
- [ ] Đăng checkpoint đã merge lên **Hugging Face ở chế độ Public**, ghi rõ repo ID, model card, phiên bản base model và cấu hình suy luận từng chiều trong `config/inference_config.json`.
- [ ] Phối hợp TV1 & TV3 đồng chấm Human Rubric, viết `report/part2_modeling_ablation.md` (phân tích trade-off giữa các Run, lỗi định tính trước/sau Ablation) và chạy kiểm thử sạch (clone → cài đặt → tải HF → chạy `inference.py`) ở Ngày 11–12.

**Tiêu chí hoàn thành (DoD — TV2):**
* Repo Hugging Face **Public** chứa 1 checkpoint 2 chiều đã merge FP16, `total_params <= 3_000_000_000`, tải chạy chuẩn bằng `transformers`.
* Đủ `src/prompt_builder.py`, `src/train_qlora.py`, `notebooks/train_bidirectional.ipynb`, `config/inference_config.json`.
* Đủ bảng số liệu Ablation 3 Run trên `val_split.csv`, phần chấm Rubric và `report/part2_modeling_ablation.md`.

---

### Mảng 3 — Thành viên 3: Chunker, Inference tối ưu, Eval 5 tiêu chí, Baseline NMT & Đóng gói

**Phạm vi tự chủ:** Toàn bộ hệ thống suy luận chạy local tối ưu tốc độ & bộ nhớ, bộ đo tự động đủ 5 tiêu chí đề bài, Baseline NMT, tài liệu `README.md`, ghép báo cáo PDF và đóng gói `.zip` cuối cùng.

#### 5.3.1. Markdown Chunker, Reconstruction & Hậu xử lý (`src/chunker.py` — `Ngày 1–4`)
- [ ] Tách văn bản đơn ngữ dài ưu tiên bố cục văn bản pháp luật Việt Nam thực tế:
  * Tách riêng phần mở đầu (Quốc hiệu – Tiêu ngữ 2 cột căn bằng khoảng trắng + Căn cứ) để bảo toàn căn cột.
  * Nhận diện điều khoản bằng regex `(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]` sau dòng trống `\n\s*\n` kèm kiểm tra chuỗi số điều tăng đơn điệu.
  * Fallback phân cấp phụ cho `81/854` bài không có `Điều` và `988` `Điều` dài (> `1024` tokens): `Chapter/Chương` → `I.` → `1.` → `a)` → `\n\s*\n`.
  * Đánh dấu `is_definition_chunk=True` cho các chunk chứa `Điều 2. Giải thích từ ngữ` / `Article 2. Definitions` hoặc mẫu `(sau đây gọi là...)` để chạy Pha 1 của suy luận.
- [ ] **Bảo toàn khối nguyên tử & dự phòng Markdown Private Test:** Vẫn giữ logic không cắt ngang bảng pipe (`|...|`) hoặc danh sách liền mạch; nếu 1 bảng quá dài, tách theo nhóm dòng và lặp lại header bảng.
- [ ] Ghép nối lại các chunk đã dịch giữ nguyên thứ tự, cấp tiêu đề, ngắt dòng trống và thụt lề Markdown gốc.
- [ ] **Hậu xử lý tất định (Deterministic Post-processing):**
  * Cắt bỏ mọi lời dẫn/giải thích thừa của LLM (ví dụ *"Dưới đây là bản dịch:"*, *"Here is the translation:"*), khối code fence bao ngoài thừa (` ```markdown `) và thẻ `<think>...</think>` nếu còn sót.
  * Kiểm tra bảo toàn số liệu, ngày tháng/thời hạn, ký hiệu văn bản (`.../NĐ-CP`), tham chiếu điều khoản và cân bằng dòng bảng Markdown; ghi cờ cảnh báo vào log để phục vụ phân tích lỗi.

#### 5.3.2. Bộ công cụ Đánh giá đủ 5 tiêu chí (`src/eval.py` — `Ngày 2–6`)
- [ ] **Translation Quality (`SacreBLEU`):** Tính cho cả hai chiều En→Vi và Vi→En; in rõ **signature & tokenizer của SacreBLEU** (có thể thêm `chrF++` làm chỉ số phụ trợ).
- [ ] **Terminology Correctness:** Đo tỷ lệ xuất hiện đúng các thuật ngữ đích từ `data/glossary/legal_glossary.json` khi thuật ngữ nguồn xuất hiện trong tài liệu.
- [ ] **Terminology Consistency:** Đo tỷ lệ các thuật ngữ pháp lý lặp lại ≥ 2 lần trong cùng một văn bản (gồm cả thuật ngữ tĩnh lẫn định nghĩa động) được dịch **nhất quán** xuyên suốt các chunk.
- [ ] **Legal Translation Accuracy:**
  * *Đo tự động:* Tỷ lệ bảo toàn **động từ tình thái & mệnh đề điều kiện/ngoại lệ** (*shall/must/may/shall not/unless/except* ↔ *phải/có nghĩa vụ/có quyền/không được/trừ trường hợp*) + tỷ lệ bảo toàn số liệu, ngày/thời hạn, ký hiệu văn bản, số lượng tiêu đề & bảng Markdown.
  * *Hỗ trợ chấm thủ công:* Xuất bảng CSV mẫu phân tầng **14–21 tài liệu (2–3 mẫu/lĩnh vực × 7 lĩnh vực)** kèm biểu mẫu **Human Rubric (thang 1–5)** để cả 3 thành viên cùng chấm độc lập rồi tổng hợp điểm trung bình.
- [ ] **Inference Time & Peak Memory:**
  * Thời gian suy luận trung bình mỗi tài liệu (giây/tài liệu) và tổng thời gian chạy trên 50 mẫu `public_test.csv`.
  * **Peak GPU VRAM:** `torch.cuda.reset_peak_memory_stats()` trước khi chạy, ghi nhận cả `max_memory_allocated()` và `max_memory_reserved()`.
  * **Peak CPU RAM:** Đo tiến trình qua **`psutil.Process().memory_info().rss`** (lấy đỉnh theo chu kỳ/mốc) — **không** dùng `tracemalloc` vì bỏ sót bộ nhớ tensor C++ của PyTorch.

#### 5.3.3. Baseline NMT & Tối ưu `inference.py` (`Ngày 2–8`)
- [ ] Chạy **Baseline NMT truyền thống (`≤ 3B`)** (`EnViT5-base` hoặc `NLLB-200-distilled-600M`) trên `val_split.csv` qua `notebooks/baseline_nmt.ipynb` trên Kaggle #3 **(lưu ý nối các dòng ngắt cứng ~100 ký tự trong cùng đoạn văn ngăn bởi `\n\s*\n`, trừ phần Quốc hiệu 2 cột, trước khi đưa vào mô hình dịch câu)**.
- [ ] Viết `scripts/download_models.py` tải checkpoint HF công khai của TV2 trực tiếp vào `./models/` và in xác nhận `total_params <= 3_000_000_000`.
- [ ] Viết `inference.py` tại thư mục gốc, nhận đúng 3 tham số: `--input`, `--model_dir`, `--output`:
  * Chuẩn hóa **Unicode NFC** ở cả đầu vào lẫn đầu ra (và trong `src/eval.py` trước khi chấm điểm).
  * **Nạp 1 mô hình FP16 duy nhất** cho cả hai chiều (có tùy chọn cấu hình `4-bit` tự động dự phòng chỉ khi VRAM trống < 5 GB).
  * **Suy luận 2 pha & Tối ưu tốc độ/VRAM trên Windows RTX 3050 6GB:**
    * **Pha 1:** Dịch batch các chunk định nghĩa (`is_definition_chunk=True`) trước → gọi `extract_doc_memory_from_translation()` để tạo `doc_memory[sample_id] = [(src, tgt), ...]`.
    * **Pha 2:** Đính kèm `doc_memory[sample_id]` vào toàn bộ chunk còn lại → **sắp xếp theo độ dài gần nhau**, dùng **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072` an toàn cho prefill logits `vocab_size = 151,936`, `logits_to_keep = 1` nếu hỗ trợ) với **`padding_side="left"`**.
    * Đặt `max_new_tokens` **động theo độ dài chunk nguồn** (ví dụ `min(max_cap, int(input_tokens * 1.6) + 64)`) để tránh sinh lặp dài vô ích.
    * Giải mã tất định `do_sample=False`, `use_cache=True`.
  * Import trực tiếp `src/prompt_builder.py`, `src/glossary.py` và `src/chunker.py`.
  * Đọc CSV `utf-8-sig`, ghi CSV `utf-8` chuẩn multiline Markdown, giữ nguyên thứ tự `sample_id`, xử lý đầy đủ mọi kịch bản thiếu cột / ô rỗng.
- [ ] Kiểm thử trên máy local **Windows RTX 3050 6GB VRAM**, ghi nhận thực tế tốc độ và Peak VRAM/RAM (so sánh batch tĩnh vs Dynamic Token-Budget Batching).

#### 5.3.4. Tích hợp cuối, `README.md`, `Final_Report.pdf` & Đóng gói `.zip` (`Ngày 9–12`)
- [ ] Tải checkpoint chính thức của TV2 vào `./models/` và chạy `src/eval.py` xuất bảng tổng hợp: `Baseline NMT` vs `Zero-shot SLM` vs `Run 1` vs `Run 2` vs `Run 3 (Final)` trên đủ 5 tiêu chí + Peak Memory.
- [ ] Chạy lệnh chính thức tạo `public_test_submission.csv` ở thư mục gốc:
  ```bash
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
- [ ] Kiểm định tự động & soi thủ công `public_test_submission.csv` (UTF-8, `len(pd.read_csv(...)) == 50`, đúng tiêu đề `sample_id,vi_prediction,en_prediction`, không đảo cột, không `NaN`, không vỡ Markdown/CSV).
- [ ] Hoàn thiện `requirements.txt` (khóa phiên bản `torch`, `transformers`, `peft`, `accelerate`, `sacrebleu`, `pandas`, `openpyxl`, `psutil`...) và `README.md` (cài đặt, link HF công khai, cấu hình từng chiều dịch, lệnh tải model & lệnh chạy suy luận).
- [ ] Viết `report/part3_system_eval.md`, ghép với `part1_data_glossary.md` (TV1) và `part2_modeling_ablation.md` (TV2) → xuất `report/Final_Report.pdf`.
- [ ] Đóng gói `.zip` sạch đúng quy cách nộp Canvas trước `20:00 ngày 12/01/2027`.

**Tiêu chí hoàn thành (DoD — TV3):**
* Lệnh `python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv` chạy thành công từ đầu đến cuối không sửa code.
* Tệp `public_test_submission.csv` ở thư mục gốc hợp lệ 100% theo quy chuẩn định dạng.
* Đủ `src/chunker.py`, `src/eval.py`, `scripts/download_models.py`, `README.md`, `requirements.txt`, `report/Final_Report.pdf` và tệp `.zip` sạch.

---

## 6. Checklist nghiệm thu, Quy cách đóng gói `.zip` & Vấn đáp

### 6.1. Checklist kiểm tra chéo trước khi nộp Canvas

- [ ] **Kiểm thử trên máy sạch (TV2 thực hiện):** Giải nén đúng file `.zip` ở thư mục mới → cài môi trường theo `README.md` → chạy `download_models.py` tải model vào `./models/` → chạy chính xác lệnh `python inference.py --input ... --model_dir ./models --output ...` thành công không sửa dòng code nào.
- [ ] **Kiểm thử 4 kịch bản biên của `private.csv`:**
  1. File chỉ có cột `english_markdown`.
  2. File chỉ có cột `vietnamese_markdown`.
  3. File có cả 2 cột xen kẽ ô trống / `NaN`.
  4. File có văn bản Markdown nhiều dòng chứa dấu phẩy `,`, dấu ngoặc kép `"` và bảng biểu `|...|` — xác nhận mở lại bằng `pandas.read_csv()` không mất/lệch dòng.
- [ ] **Kiểm tra ràng buộc mô hình & Hugging Face:** Repo **Public**, đã merge FP16 vào base model (không phải adapter 4-bit), xác nhận `total_params <= 3_000_000_000`, ghi rõ đường dẫn & cấu hình từng chiều trong `README.md`.
- [ ] **Kiểm tra `public_test_submission.csv`:** Mã hóa UTF-8, đặt ở thư mục gốc, `pandas.read_csv` trả về đúng **50 dòng** + đúng thứ tự `sample_id`, đúng tiêu đề `sample_id,vi_prediction,en_prediction` (không đảo 2 cột dự đoán), không giá trị rỗng/`NaN`.
- [ ] **Kiểm tra dữ liệu tăng cường:** Có mặt `data/augmented/aug_bidirectional.csv` và `data/augmented/data_card.md` mô tả đầy đủ nguồn, phương pháp tạo và cách sử dụng khi huấn luyện.
- [ ] **Kiểm tra `Final_Report.pdf`:** Đủ các phần (Bài toán & EDA song ngữ, Kiến trúc 1 mô hình 2 chiều `≤ 3B`, Alignment/Chunking/Glossary tĩnh & động, Augmentation & Ablation QLoRA, Kết quả đủ 5 tiêu chí + Human Rubric 7 lĩnh vực + Peak VRAM/RAM, Phân tích lỗi định tính, Hạn chế & Hướng phát triển).

### 6.2. Quy cách đóng gói tệp `.zip` nộp Canvas

* **BẮT BUỘC có trong `.zip`:**
  * `inference.py`, `public_test_submission.csv`, `README.md`, `requirements.txt`
  * `config/inference_config.json`, `scripts/download_models.py`
  * `src/` (`split_data.py`, `aligner.py`, `glossary.py`, `prompt_builder.py`, `chunker.py`, `train_qlora.py`, `eval.py`)
  * `notebooks/` (`eda_and_align.ipynb`, `train_bidirectional.ipynb`, `baseline_nmt.ipynb`)
  * `data/splits/public_test.csv` (~5.6 MB — bắt buộc kèm để bài Clean-Machine Test chạy ngay sau khi giải nén không gặp `FileNotFoundError`), `data/glossary/legal_glossary.json`, `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md`
  * `report/Final_Report.pdf`
* **LOẠI TRỪ khỏi `.zip` (giữ gói nộp gọn nhẹ):**
  * Trọng số mô hình nặng trong `./models/` *(đã đăng công khai trên Hugging Face)*
  * `.git/`, `__pycache__/`, `.ipynb_checkpoints/`, file tạm/cache và các bản checkpoint trung gian lúc train.

### 6.3. Phân công trọng tâm bảo vệ vấn đáp (`14/01/2027`)

| Chủ đề câu hỏi vấn đáp | Người trả lời chính | Nội dung bắt buộc nắm chắc |
| :--- | :--- | :--- |
| **Dữ liệu, Alignment, Glossary & Augmentation** | **TV1** | Cách chia phân tầng chống rò rỉ dữ liệu, khác biệt giữa `aligner.py` (song song) và `chunker.py` (đơn ngữ), cách trích xuất Glossary tĩnh & động theo văn bản, phương pháp và bộ lọc Augmentation nội tại |
| **Mô hình `≤ 3B`, Prompt, QLoRA & Ablation** | **TV2** | Lý do chọn 1 mô hình 2 chiều `≤ 3.00B` (và loại `Qwen2.5-3B` 3.09B), completion-only loss, xử lý `fp16` trên Kaggle T4/P100, quy trình merge FP16 đúng chuẩn và diễn giải kết quả Ablation Run 1 → 2 → 3 |
| **Chunking, Hậu xử lý, `inference.py`, Đánh giá 5 tiêu chí & Hiệu năng** | **TV3** | Thuật toán tách/ghép Markdown không vỡ bảng, cách đo đủ 5 tiêu chí (đặc biệt `Legal Translation Accuracy` + Human Rubric 7 lĩnh vực), cách đo Peak VRAM/RAM (`psutil` RSS) và tối ưu tốc độ suy luận trên GPU 6–8 GB |

> [!NOTE]
> Trong ngày **13/01/2027**, cả 3 thành viên dành 60–90 phút diễn tập vấn đáp chéo (mỗi người đều trả lời được ở mức tổng quan mảng của 2 bạn còn lại) để phòng trường hợp giảng viên hỏi xoay vòng bất kỳ thành viên nào.
