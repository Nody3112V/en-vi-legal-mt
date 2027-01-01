# Tổng Hợp Các Lựa Chọn Ngoài Yêu Cầu Đề Bài Trong Bộ Kế Hoạch Phân Công (v3)

> **Phạm vi đối chiếu:** Tài liệu này liệt kê **tất cả các quyết định, giả định, quy ước, siêu tham số, ngưỡng lọc và quy trình** không có trong đề bài PDF nhưng đã được đưa vào 4 file kế hoạch bản v3 của nhóm:
> - [Phan_cong_chung.md](Phan_cong_chung.md)
> - [ke_hoach_tv1_data_glossary.md](ke_hoach_tv1_data_glossary.md)
> - [ke_hoach_tv2_train_ablation.md](ke_hoach_tv2_train_ablation.md)
> - [ke_hoach_tv3_system_eval.md](ke_hoach_tv3_system_eval.md)
>
> **Mục đích:** Giúp nhóm phân biệt rạch ròi giữa **(1) yêu cầu cứng bắt buộc của đề bài** và **(2) các lựa chọn thiết kế có thể tùy chỉnh** trong quá trình thực hiện thực tế.

---

## 1. Mốc đối chiếu: Những yêu cầu thực sự CÓ trong đề bài PDF

* **Bài toán & dữ liệu:** Dịch toàn bộ văn bản pháp luật hai chiều (**Anh → Việt** và **Việt → Anh**); giữ chính xác quyền/nghĩa vụ, điều kiện/ngoại lệ, thuật ngữ nhất quán, số liệu, thời hạn, ký hiệu văn bản, tham chiếu giữa các điều khoản và cấu trúc Markdown. Bộ dữ liệu gồm 1.004 cặp thuộc 7 lĩnh vực: `en-vi-train.csv` (854 cặp), `en-vi-public_test.xlsx` *(trong file zip thực tế đã xuất sẵn thành `en-vi-public_test.csv` 50 cặp)*, và Private Test (ẩn). Các cột đầu vào đề nêu: `sample_id`, `english_markdown`, `vietnamese_markdown`.
* **Ràng buộc mô hình:** Mỗi mô hình `≤ 3B` tham số; được phép dùng mô hình huấn luyện trước, tinh chỉnh, tăng cường dữ liệu; hệ thống phải chạy **local**, không gọi API bên ngoài.
* **Tiêu chí đánh giá:** Đánh giá cả 2 chiều theo **Translation Quality (`SacreBLEU`)**, **Terminology Correctness**, **Terminology Consistency**, **Legal Translation Accuracy**, **Inference Time** (trung bình) và **mức sử dụng bộ nhớ cao nhất (Peak Memory)**.
* **Yêu cầu nộp bài:** Mã nguồn xử lý dữ liệu, huấn luyện/tinh chỉnh (nếu có), `inference.py` đặt ở thư mục gốc; `README.md` (cách cài đặt, phiên bản thư viện, các lệnh cần chạy, link Hugging Face công khai và cấu hình từng chiều); `public_test_submission.csv` (UTF-8, giữ nguyên thứ tự & mã tài liệu, đúng 50 bản ghi không tính dòng tiêu đề `sample_id,vi_prediction,en_prediction`, trong đó `vi_prediction` = En→Vi và `en_prediction` = Vi→En); dữ liệu tăng cường kèm mô tả nguồn/phương pháp/cách sử dụng *(nếu có augment)*; checkpoint **Public** trên Hugging Face; report **PDF**; đóng tất cả vào `.zip` nộp trên Canvas.
* **Chạy suy luận bắt buộc:** Tải mô hình vào `./models` rồi chạy không sửa mã nguồn:
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
  Tệp `private.csv` UTF-8 có `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`; dịch độc lập từng cột có nội dung.
* **Khuyến nghị (không bắt buộc):** Dùng LoRA trên Kaggle; gộp adapter vào mô hình gốc trước khi đăng Hugging Face (nếu nộp adapter riêng thì ghi rõ phiên bản base model, cách tải và cách nạp).
* **Mốc thời gian cứng:** Nộp bài trước **`23:59 ngày 12/01/2027`**; vấn đáp ngày **`14/01/2027`**.

---

## 2. Nhóm A — Các lựa chọn kiến trúc & tổ chức chính của nhóm (v3)

| # | Hạng mục | Đề bài quy định gì? | Lựa chọn đã chốt trong 4 file (v3) | Lý do kỹ thuật |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Kiến trúc & Chiến lược chọn mô hình** | Chỉ ghi *"Mỗi mô hình ≤ 3B"* và *"cấu hình cho từng chiều dịch"*. | **Benchmark trước khi khóa (Ngày 2–3)** trên 10 bài `val_fast.csv` & RTX 3050 6GB:<br>• **Mặc định:** 1 mô hình 2 chiều `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B) hoặc `Qwen/Qwen3-1.7B` (`enable_thinking=False`).<br>• **Dự phòng tốc độ cao:** 2 mô hình Encoder-Decoder `vinai/vinai-translate-en2vi-v2` + `vi2en-v2` (~611M/chiều, `mBART-large-50`, tách đoạn/câu `≤ 256` tokens).<br>• **Loại bỏ:** `Qwen2.5-3B-Instruct` (~3.09B > 3B) và `Gemma-2-2B-it`. | Văn bản rất dài (~1,4M output tokens trên `public_test.csv`), nên bắt buộc đo thực tế cả **BLEU lẫn tốc độ (giây/tài liệu)** trước khi chốt thay vì đoán mò. |
| 2 | **Cấu trúc phân vai cân bằng** | Không quy định số thành viên hay cách chia việc. | Chia 3 vai theo chức năng (đã giảm tải cho TV3):<br>• **TV1:** Data, Alignment, Glossary tĩnh, Aug, **Baseline NMT (`baseline_nmt.ipynb`)**, **Metric thuật ngữ/pháp lý (`eval_metrics.py`)**.<br>• **TV2:** Prompt, Benchmark SLM, QLoRA 2 Run lõi, Merge FP16, HF Public, Clean-Machine Test.<br>• **TV3:** Chunker lõi (giao Ngày 2), `inference.py` 1 pha, khung `eval.py`, sinh submission sớm, README/PDF/Zip. | Cân bằng tải suốt 11 ngày, loại nút cổ chai TV3 và giúp TV1 giữ vai trò xuyên suốt sau Ngày 4. |
| 3 | **Chiến lược dữ liệu & ngân sách huấn luyện** | Chỉ ghi *"có thể augment dữ liệu"*; nếu có thì phải nộp kèm + mô tả. | **Augmentation nội tại** (chỉ từ `train_split.csv`, bỏ `backtrans`) + **Subsampling phân tầng** (~10–20% số chunk sạch ≈ 6–12M tokens/epoch), mỗi Run **1 epoch**, chỉ **2 Run lõi**. | Toàn bộ train hai chiều ~40–50M tokens/epoch vượt xa giới hạn 30h GPU/tuần trên Kaggle T4 nếu chạy nhiều Run × nhiều epoch. |
| 4 | **Chiến lược thuật ngữ & suy luận** | Đánh giá *Terminology Correctness* & *Consistency*, không quy định cơ chế. | Chỉ dùng **Glossary tĩnh 2 chiều** (`legal_glossary.json`) + **suy luận 1 pha** *(cắt bỏ Dynamic Per-Document Glossary & suy luận 2 pha)*. | Tránh regex mong manh trên đầu ra LLM, giảm độ phức tạp ở 4 module và giữ tốc độ suy luận ổn định. |
| 5 | **Khung thời gian & môi trường chạy** | Chốt hạn nộp `12/01/2027` và chạy local. | Lộ trình thực tế **Ngày 2 → Ngày 12** (`02/01 → 12/01/2027`, **Mốc 1 cuối Ngày 3**, **sinh `public_test_submission.csv` sớm ở Ngày 8–9**), môi trường **Windows, Python 3.12, GPU RTX 3050 6GB** + 3 tài khoản Kaggle miễn phí. | Sát quỹ thời gian thực tế và đảm bảo luôn có sẵn bài nộp dự phòng trước hạn 3 ngày. |

---

## 3. Nhóm B — Toàn bộ lựa chọn kỹ thuật, quy ước & công cụ tự quyết định

### 3.1. Dữ liệu, Split, Alignment, Glossary tĩnh & Augmentation (TV1)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Tỷ lệ & cách chia Train/Val/ValFast** | Không | Chia **`90/10`**, **`seed=42`**, phân tầng theo cột **`category`** có sẵn (7 lĩnh vực) → `train_split.csv` (~768), `val_split.csv` (~86), `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**). Đọc thẳng `en-vi-public_test.csv` (bỏ `openpyxl`). | Master, TV1, TV2, TV3 |
| **Chuẩn hóa Unicode NFC toàn tuyến** | Không | Chuẩn hóa Unicode **NFC** ở cả **4 điểm**: `split_data.py`, `glossary.py`, `inference.py` (đầu vào & đầu ra), và `eval.py` (xử lý `59/854` bài tiếng Việt gốc NFD). | Master, TV1, TV3 |
| **Dùng chung logic cắt 2 tầng (`chunker.py` → `aligner.py`)** | Không | `src/chunker.py` (TV3) tách 2 tầng: **`split_structural_units(text)`** (tầng 1, cắt thuần cấu trúc, không gộp/cắt theo token) để `src/aligner.py` (TV1) dùng chung tránh lệch ranh giới EN–VI; **`split_markdown_chunks()`** (tầng 2) gọi tầng 1 rồi gộp/cắt theo ngưỡng token cho `inference.py`. | Master, TV1, TV3 |
| **Đầu vào Run 1 (`train_aligned_base.csv`), Lọc & Subsampling** | Không | Chốt file `data/splits/train_aligned_base.csv` dùng **đúng 7 cột y hệt `aug_bidirectional.csv`** (`granularity` = `clause`/`section`); lọc tỷ lệ `[0.62, 1.45]`, `<= 3072` tokens; **subsampling phân tầng ~10–20%**; **manual spot-check ≥ 20 cặp**. | Master, TV1, TV2 |
| **Glossary tĩnh 2 chiều (`legal_glossary.json` & `src/glossary.py`)** | Không | 150–400 mục chất lượng (`modals_and_conditions` + `terms` theo 7 `category`). `src/glossary.py` chỉ có **2 hàm** (`load_glossary`, `match_glossary_for_chunk`, `max_items=15`, bỏ qua `"May <năm/ngày>"`). | Master, TV1, TV2, TV3 |
| **Augmentation nội tại (`aug_bidirectional.csv`)** | Không | 4 mức `granularity` (`doc`, `section`, `clause`, `window` gộp **2–3 điều khoản liên tiếp** trong trần `3072` tokens; **bỏ `backtrans`**), subsampling ngân sách ~8–14M tokens cho Run 2, assertion zero-leakage + `data_card.md` 5 mục. | Master, TV1, TV2 |
| **Baseline NMT (`notebooks/baseline_nmt.ipynb`)** | Không | Chuyển sang **TV1** (Kaggle #3): chạy `vinai/vinai-translate-en2vi-v2` + `vi2en-v2` (~611M/chiều, `mBART-large-50`, hoặc `EnViT5-base`) **có unwrap dòng ngắt cứng + tách câu/đoạn ngắn `≤ 256` tokens**, vừa benchmark Mốc 1 vừa làm Baseline NMT full `val_split`. | Master, TV1, TV2 |
| **Module `src/eval_metrics.py`** | Không | Chuyển sang **TV1**: 3 hàm `compute_terminology_correctness`, `compute_terminology_consistency` (công thức tất định cho thuật ngữ lặp `c_src >= 2`: `min(c_tgt, c_src)/c_src` + tỷ lệ biến thể đa số), `compute_legal_auto_accuracy`. | Master, TV1, TV3 |

### 3.2. Mô hình, Prompt, Huấn luyện QLoRA & Ablation (TV2)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Thiết kế 2 vòng Ablation lõi + Tách tác động Glossary** | Không | **Baseline NMT** (TV1) vs **Zero-shot SLM** vs **`Run 1` (`LoRA Base` trên `train_aligned_base.csv`)** vs **`Run 2` (`+ Glossary & Window Aug`)** — **1 epoch/Run** *(cắt bỏ Run 3 riêng, Run 2b và Gemma-2-2B-it)*; bổ sung đối chiếu **Run 2 tắt vs bật Glossary trên `val_fast.csv`** (0 phút train thêm) để tách bạch đóng góp Glossary. | Master, TV2, TV3 |
| **Cấu hình QLoRA & Kaggle** | Đề chỉ khuyến nghị LoRA Kaggle | 4-bit **NF4**, `double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, **`fp16=True` / `bf16=False`**, `optim="paged_adamw_8bit"`, `gradient_checkpointing=True`, `save_strategy="steps"` (`save_steps=200`), **`save_total_limit=2`**. | Master, TV2 |
| **Siêu tham số LoRA & Training** | Không | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 7 `target_modules` (`q/k/v/o/gate/up/down_proj`), `lr=2e-4`, `cosine`, `warmup_ratio=0.05`, **`max_seq_len=3072` (filter-drop, cấm truncation)**, **1 epoch**, glossary dropout **15–20%** ở Run 2. | TV2 |
| **Completion-only loss masking** | Không | Gán `labels = -100` cho toàn bộ token `system` + `user` prompt (kể cả Glossary), chỉ tính loss trên token bản dịch `assistant` + EOS. | Master, TV2 |
| **Quy trình Merge FP16 & kiểm định 3B** | Đề khuyến nghị *gộp adapter* | Nạp lại **base model ở `torch.float16`** (cấm merge trực tiếp lên 4-bit), `merge_and_unload()`, lưu `safetensors` (`max_shard_size="2GB"`) + tokenizer, `assert total_params <= 3_000_000_000`, smoke test và kiểm tra HF bằng trình duyệt ẩn danh. | Master, TV2, TV3 |
| **Module `src/prompt_builder.py`** | Không | 3 hàm dùng chung train & inference: `build_messages` *(bỏ `doc_memory`)*, `build_training_example`, `format_prompt` (tự động `enable_thinking=False` nếu gặp `Qwen3`). | Master, TV2, TV3 |
| **Bố trí `./models/`, `download_models.py` & `inference_config.json`** | Đề chỉ ghi *tải model vào `./models`* | Đặt trực tiếp checkpoint trong `./models/` (hoặc `/en2vi`, `/vi2en` nếu kích hoạt nhánh dự phòng NMT); `scripts/download_models.py` dùng `snapshot_download`; `config/inference_config.json` có trường `architecture` + siêu tham số từng chiều. | Master, TV2, TV3 |

### 3.3. Chunker lõi, Suy luận 1 pha local Windows & Bộ đánh giá `src/eval.py` (TV3)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Thuật toán & API `src/chunker.py` (2 tầng)** | Không *(đề chỉ yêu cầu giữ Markdown)* | 4 hàm: `split_structural_units(text)` (tầng 1 cho `aligner.py`), `split_markdown_chunks(text, tokenizer, max_chunk_tokens=1024)` (tầng 2 cho `inference.py`, trả `article_num`, bỏ `is_definition_chunk`), `reconstruct_markdown`, `postprocess_translation`. | Master, TV1, TV3 |
| **Suy luận 1 Pha, Batching & Checkpoint tạm an toàn** | Không | `torch.float16` + `attn_implementation="sdpa"` (fallback 4-bit khi VRAM `< 5 GB`), **1 pha duy nhất**, Dynamic Token-Budget Batching (`max_batch_tokens=2048–3072`, `logits_to_keep=1`, **`padding_side="left"`**), `max_new_tokens` động, `do_sample=False`, tự giảm batch khi OOM. **Mặc định TẮT `--resume`**, file tạm gắn hash `<output>.<input_hash>.tmp.jsonl` và tự xóa ngay sau khi ghi `--output`. | Master, TV2, TV3 |
| **Quy chuẩn CSV Windows & 4 Mock biên** | Đề yêu cầu *UTF-8 & dịch độc lập* | `$env:PYTHONUTF8 = "1"`, đọc `utf-8-sig`, ghi `utf-8` + `lineterminator="\n"`, kiểm tra bằng `pandas.read_csv()`. Tự tạo 4 file mock: `mock_en_only`, `mock_vi_only`, `mock_mixed_nan`, `mock_multiline_md`. | Master, TV3 |
| **Tokenizer `SacreBLEU` & Peak Memory** | Đề chỉ ghi *SacreBLEU* & *bộ nhớ cao nhất* | `tokenize="13a"` cho `vi2en`, `tokenize="intl"` cho `en2vi` (kèm signature). GPU VRAM: `reset_peak_memory_stats` + `max_memory_allocated`/`reserved` (MB). CPU RAM: **`psutil.Process().memory_info().rss`** (loại `tracemalloc`). | Master, TV3 |
| **Human Rubric trên đoạn trích 1–2k ký tự** | Không | `--export_rubric_samples 21 --excerpt_chars 1500` trích đoạn tiêu biểu (~1.000–2.000 ký tự, 2–3 điều khoản có quyền/nghĩa vụ/ngoại lệ/số liệu) từ `val_fast.csv` để 3 người chấm độc lập thang 1–5 (thay vì đọc 21 văn bản 29k ký tự). | Master, TV1, TV2, TV3 |

### 3.4. Tổ chức dự án, Lộ trình, Báo cáo & Vấn đáp

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) |
| :--- | :---: | :--- |
| **Lịch thực tế & Mốc đệm** | Chỉ chốt `23:59 12/01` & `14/01` | **Mốc 1 (Cuối Ngày 3):** Chốt splits, benchmark & khóa backbone, `chunker.py` + `aligner.py` v1. **Mốc 2 (Cuối Ngày 7):** Chốt kết quả 2 Run lõi. **Ngày 8–9:** Merge HF & **sinh sớm `public_test_submission.csv`**. **Mốc Freeze (Cuối Ngày 9).** Nộp sớm trước `20:00 12/01`. |
| **Clean-Machine Test & Đóng `.zip`** | Không | TV2 giải nén `.zip` cuối sang thư mục mới, tạo venv sạch, cài `requirements.txt`, tải HF và chạy lại CLI đề bài. Script PowerShell gom qua staging (kèm `data/splits/public_test.csv`, loại `./models/`, `.venv/`, `.git/`, `__pycache__/`). |
| **Báo cáo & Mock Q&A** | Đề chỉ ghi *report PDF* & *vấn đáp 14/01* | Chia viết `part1/2/3` → ghép `report/Final_Report.pdf`; 18 câu hỏi vấn đáp dự đoán (6 câu/thành viên) + diễn tập chéo 60–90 phút Ngày 13. |

---

## 4. Phân loại nhanh khi nhóm muốn chỉnh sửa

| Mức độ ảnh hưởng | Các mục có thể đổi ngay không ảnh hưởng người khác | Các mục *Interface Contract* (cần cả 3 người thống nhất lại nếu đổi) |
| :--- | :--- | :--- |
| **Cục bộ (1 thành viên tự chỉnh)** | Quy mô Glossary (150–400), ngưỡng lọc `[0.62, 1.45]`, tỷ lệ subsampling (10–20%), `r`/`alpha`/`lr`, `glossary dropout`, `max_batch_tokens`, `length_ratio`, `excerpt_chars`, tên file `.zip`. | — |
| **Liên nhóm (phải đồng bộ cả 5 file)** | — | Kết quả chốt backbone tại Mốc 1 (`Qwen` 1 model vs `vinai-translate` 2 model), tỷ lệ/seed split `train_split`/`val_split`/`val_fast`, chữ ký hàm trong `chunker.py` / `glossary.py` / `prompt_builder.py` / `eval_metrics.py`, cấu trúc `./models/` & `inference_config.json`, mốc Freeze. |
