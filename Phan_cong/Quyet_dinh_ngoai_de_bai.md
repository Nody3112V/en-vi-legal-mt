# Tổng Hợp Các Lựa Chọn Ngoài Yêu Cầu Đề Bài Trong Bộ Kế Hoạch Phân Công (v3.2)

> **Phạm vi đối chiếu:** Tài liệu này liệt kê **tất cả các quyết định, giả định, quy ước, siêu tham số, ngưỡng lọc và quy trình** không có trong đề bài PDF nhưng đã được đưa vào 4 file kế hoạch bản v3.2 của nhóm *(đã kiểm chứng trực tiếp trên `data/en-vi-train.csv` và `data/en-vi-public_test.csv`)*:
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
* **Public Test:** *"Với Public Test, xuất các cột trên từ Excel sang CSV trước khi chạy."*
* **Khuyến nghị (không bắt buộc):** Dùng LoRA trên Kaggle; gộp adapter vào mô hình gốc trước khi đăng Hugging Face (nếu nộp adapter riêng thì ghi rõ phiên bản base model, cách tải và cách nạp).
* **Mốc thời gian cứng:** Nộp bài trước **`23:59 ngày 12/01/2027`**; vấn đáp ngày **`14/01/2027`**.

---

## 2. Nhóm A — Các lựa chọn kiến trúc & tổ chức chính của nhóm (v3)

| # | Hạng mục | Đề bài quy định gì? | Lựa chọn đã chốt trong 4 file (v3) | Lý do kỹ thuật |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Kiến trúc & Chiến lược chọn mô hình** | Chỉ ghi *"Mỗi mô hình ≤ 3B"* và *"cấu hình cho từng chiều dịch"*. | **Benchmark trước khi khóa (Ngày 2–3)** trên 10 bài `val_fast.csv` & RTX 4050 6GB:<br>• **Mặc định:** 1 mô hình 2 chiều `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B) hoặc `Qwen/Qwen3-1.7B` (~1.7B theo model card; `sum(p.numel())` thực tế có thể ~2.0B do embedding, xác nhận bằng `assert`; `enable_thinking=False`).<br>• **Dự phòng tốc độ cao:** 2 mô hình Encoder-Decoder `vinai/vinai-translate-en2vi-v2` + `vi2en-v2` (~611M/chiều, `mBART-large-50`, tách đoạn/câu `≤ 256` tokens).<br>• **Loại bỏ:** `Qwen2.5-3B-Instruct` (~3.09B > 3B) và `Gemma-2-2B-it`. | Văn bản rất dài (~1,4M output tokens trên `public_test.csv`), nên bắt buộc đo thực tế cả **BLEU lẫn tốc độ (giây/tài liệu)** trước khi chốt thay vì đoán mò. |
| 2 | **Cấu trúc phân vai cân bằng** | Không quy định số thành viên hay cách chia việc. | Chia 3 vai theo chức năng (đã giảm tải cho TV3):<br>• **TV1:** Data, Alignment, Glossary tĩnh, Aug, **Baseline NMT (`baseline_nmt.ipynb`)**, **Metric thuật ngữ/pháp lý (`eval_metrics.py`)**.<br>• **TV2:** Prompt, Benchmark SLM, QLoRA 2 Run lõi, Merge FP16, HF Public, Clean-Machine Test.<br>• **TV3:** Chunker lõi (giao Ngày 2), `inference.py` 1 pha, khung `eval.py`, sinh submission sớm, README/PDF/Zip. | Cân bằng tải suốt 11 ngày, loại nút cổ chai TV3 và giúp TV1 giữ vai trò xuyên suốt sau Ngày 4. |
| 3 | **Chiến lược dữ liệu & ngân sách huấn luyện** | Chỉ ghi *"có thể augment dữ liệu"*; nếu có thì phải nộp kèm + mô tả. | **Augmentation nội tại** (chỉ từ `train_split.csv`, bỏ `backtrans`) + **Subsampling phân tầng** (~10–20% số chunk sạch ≈ 6–12M tokens/epoch), mỗi Run **1 epoch**, chỉ **2 Run lõi**. | Toàn bộ train hai chiều ~40–50M tokens/epoch vượt xa giới hạn 30h GPU/tuần trên Kaggle T4 nếu chạy nhiều Run × nhiều epoch. |
| 4 | **Chiến lược thuật ngữ & suy luận** | Đánh giá *Terminology Correctness* & *Consistency*, không quy định cơ chế. | Chỉ dùng **Glossary tĩnh 2 chiều** (`legal_glossary.json`) + **suy luận 1 pha** *(cắt bỏ Dynamic Per-Document Glossary & suy luận 2 pha)*. | Tránh regex mong manh trên đầu ra LLM, giảm độ phức tạp ở 4 module và giữ tốc độ suy luận ổn định. |
| 5 | **Khung thời gian & môi trường chạy** | Chốt hạn nộp `12/01/2027` và chạy local. | Lộ trình thực tế **Ngày 2 → Ngày 12** (`02/01 → 12/01/2027`, **Mốc 1 cuối Ngày 3**, **sinh `public_test_submission.csv` sớm ở Ngày 8–9**), môi trường **Windows, Python 3.12, GPU RTX 4050 6GB** + 3 tài khoản Kaggle miễn phí. | Sát quỹ thời gian thực tế và đảm bảo luôn có sẵn bài nộp dự phòng trước hạn 3 ngày. |

---

## 3. Nhóm B — Toàn bộ lựa chọn kỹ thuật, quy ước & công cụ tự quyết định

### 3.1. Dữ liệu, Split, Alignment, Glossary tĩnh & Augmentation (TV1)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Tỷ lệ & cách chia Train/Val/ValFast** | Không | Khử **18 cặp trùng nội dung** (`(en_hash, vi_hash)`) từ 854 dòng → **836 tài liệu duy nhất**, rồi chia **`90/10`**, **`seed=42`**, phân tầng theo **`category`** → `train_split.csv` (**~752**), `val_split.csv` (**~84**), `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**). Đọc ưu tiên `data/en-vi-public_test.csv` → `data/raw/` → gốc (dự phòng `.xlsx` bằng `openpyxl`). | Master, TV1, TV2, TV3 |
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
| **Quy chuẩn CSV Windows & 6 Mock biên** | Đề yêu cầu *UTF-8, giữ mã tài liệu & dịch độc lập* | `$env:PYTHONUTF8 = "1"`, đọc `utf-8-sig` (`dtype={"sample_id": str}`, `keep_default_na=False`), ghi `utf-8` + `lineterminator="\n"`, kiểm tra bằng `pandas.read_csv()`. Tự tạo **6 file mock**: `mock_en_only`, `mock_vi_only`, `mock_mixed_nan`, `mock_multiline_md`, `mock_extra_cols`, `mock_numeric_ids`. | Master, TV3 |
| **Tokenizer `SacreBLEU` & Peak Memory** | Đề chỉ ghi *SacreBLEU* & *bộ nhớ cao nhất* | Thay `\n` bằng dấu cách; **`13a` (mặc định `sacrebleu`) làm chỉ số chính cho cả 2 chiều**, `intl` (Vi) và `chrF++` là phụ (luôn in signature). GPU VRAM: `reset_peak_memory_stats` + `max_memory_allocated`/`reserved` (MB). CPU RAM: **`psutil.Process().memory_info().rss`** (loại `tracemalloc`). | Master, TV3 |
| **Human Rubric chấm mù trên đoạn trích** | Không | `--export_rubric_samples 14 --excerpt_chars 1500 --pred_b <baseline.csv>` trích **14 đoạn × 2 hệ thống** (Baseline vs Final, trộn mù ngẫu nhiên, giấu tên) để 3 người chấm độc lập thang 1–5; báo cáo trung bình ± SD & mức đồng thuận. | Master, TV1, TV2, TV3 |

### 3.4. Tổ chức dự án, Lộ trình, Báo cáo & Vấn đáp

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file (v3) |
| :--- | :---: | :--- |
| **Lịch thực tế & Mốc đệm** | Chỉ chốt `23:59 12/01` & `14/01` | **Mốc 1 (Cuối Ngày 3):** Chốt splits, benchmark & khóa backbone, `chunker.py` + `aligner.py` v1. **Mốc 2 (Cuối Ngày 7):** Chốt kết quả 2 Run lõi. **Ngày 8–9:** Merge HF & **sinh sớm `public_test_submission.csv`**. **Mốc Freeze (Cuối Ngày 9).** Nộp sớm trước `20:00 12/01`. |
| **Clean-Machine Test & Đóng `.zip`** | Không | TV2 giải nén `.zip` cuối sang thư mục mới, tạo venv sạch, cài `requirements.txt`, tải HF và chạy lại CLI đề bài. Script PowerShell gom qua staging (kèm `data/splits/public_test.csv`, loại `./models/`, `.venv/`, `.git/`, `__pycache__/`). |
| **Báo cáo & Mock Q&A** | Đề chỉ ghi *report PDF* & *vấn đáp 14/01* | Chia viết `part1/2/3` → ghép `report/Final_Report.pdf`; 20 câu hỏi vấn đáp dự đoán (TV1: 7, TV2: 6, TV3: 7) + diễn tập chéo 60–90 phút Ngày 13. |

### 3.5. Bổ sung rà soát v3.1 (các biện pháp khóa chặt yêu cầu & chống rủi ro)

| Hạng mục bổ sung (v3.1) | Đề bài có yêu cầu? | Chi tiết triển khai | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Chạy offline tuyệt đối (`local_files_only=True`)** | **Có (Mục 3)** | Thiết lập `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True` trong `inference.py` + 1 lượt test thực tế khi ngắt mạng. | Master, TV3 |
| **Thứ tự tìm config, resolve đường dẫn & fallback CPU** | **Có gián tiếp (Mục 7)** | Tìm config theo `<model_dir>/inference_config.json` → `config/inference_config.json` → mặc định trong code; upload `inference_config.json` lên gốc HF; resolve theo `Path(__file__).resolve().parent`; không có CUDA fallback CPU `float32`. | Master, TV2, TV3 |
| **Bảo toàn `sample_id` & bỏ cột thừa** | **Có gián tiếp (Mục 8)** | Đọc CSV bằng `dtype={"sample_id": str}` và `keep_default_na=False`, bỏ cột thừa/không phụ thuộc thứ tự cột; thêm `mock_extra_cols.csv` & `mock_numeric_ids.csv` (tổng 6 mock). | Master, TV1, TV3 |
| **Dự phòng `.xlsx` (`openpyxl`)** | **Có gián tiếp (Mục 2, 7)** | `src/split_data.py` ưu tiên `.csv`, fallback `.xlsx` bằng `openpyxl` rồi xuất CSV; thêm `openpyxl` vào `requirements.txt`. | Master, TV1, TV3 |
| **`cross_references` & chuẩn hóa ngày xuyên ngôn ngữ** | **Có gián tiếp (Mục 1)** | Bổ sung `cross_references` (Điều/khoản/điểm ↔ Article/Clause/Point) và chuẩn hóa ngày tháng xuyên ngôn ngữ (chỉ so phần số) trong `compute_legal_auto_accuracy`. | Master, TV1 |
| **Chỉ số thuật ngữ `ref_aware`** | Không (tự phòng ngừa) | Thêm tham số tùy chọn `refs` vào `compute_terminology_correctness` & `compute_terminology_consistency`, trả thêm `ref_aware` để tránh vòng lặp với Glossary. | Master, TV1, TV3 |
| **Cơ chế chống lặp khi sinh LLM** | Không (tự tối ưu) | Chạm `max_new_tokens` hoặc lặp cụm 8-gram ≥ 4 lần → dịch lại với `repetition_penalty=1.1` (`repetition_retry_penalty` trong config), vẫn lỗi → chia đôi chunk. | Master, TV2, TV3 |
| **Đánh giá trên Public Test (`eval_public.json`)** | Không | Chạy `src/eval.py` đối chiếu `public_test_submission.csv` với `data/splits/public_test.csv` → `eval_public.json` (chỉ để báo cáo, CẤM dùng chọn checkpoint/chỉnh tham số). | Master, TV3 |
| **Nộp kèm `train_aligned_base.csv` & mở rộng `data_card.md`** | **Có gián tiếp (Mục 5)** | Đưa `data/splits/train_aligned_base.csv` vào `.zip`, mô tả đủ cả `train_aligned_base.csv` & `aug_bidirectional.csv` trong `data_card.md`; làm rõ Run 2 chỉ train trên `aug_bidirectional.csv`; kiểm tra dung lượng & giải nén `.zip`. | Master, TV1, TV2, TV3 |
| **Rubric chấm mù & bảng đóng góp thành viên** | Không | Chấm mù Baseline vs Final (14 đoạn × 2 hệ thống, trung bình ± SD & độ đồng thuận), thêm cờ `--pred_b` cho `eval.py`, thêm hạn chế metric tự xây và bảng đóng góp trong PDF. | Master, TV1, TV2, TV3 |
| **Danh mục 10 mục bắt buộc trong `README.md`** | **Có (Mục 5)** | Python version, lệnh `torch` CUDA `cu124` + `requirements.txt`, bảng phiên bản thư viện, link HF Public + cấu hình từng chiều, lệnh `download_models.py`, CLI `inference.py`, chuỗi lệnh tái lập, mô tả dữ liệu tăng cường, phần cứng/thời gian/Peak VRAM, ghi chú Windows/Linux. | Master, TV3 |

### 3.6. Hiệu chỉnh v3.2 sau kiểm chứng dữ liệu thật (`data/en-vi-train.csv` & `data/en-vi-public_test.csv`)

| Hạng mục hiệu chỉnh (v3.2) | Đề bài có yêu cầu? | Chi tiết phát hiện & cách xử lý | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Khử 18 cặp trùng nội dung trong train** | **Có gián tiếp (chống rò rỉ val)** | 854 dòng train chỉ có `837` văn bản EN / `836` văn bản VI duy nhất (`0` trùng giữa train và public test). Khử trùng theo `(en_hash, vi_hash)` → **836 bài** → split **`~752 / ~84`** + assert giao rỗng hash. | Master, TV1, TV2 |
| **Đường dẫn dữ liệu thô thực tế `data/`** | Không | File thật nằm trực tiếp tại `data/en-vi-train.csv` và `data/en-vi-public_test.csv`; `split_data.py` tìm ưu tiên `data/` → `data/raw/` → gốc. | Master, TV1 |
| **Đính chính đặc thù cấu trúc dữ liệu** | Không | Sửa từ sai lệch v3.1: `0/854` tiêu đề `#`, `0/854` `**Điều X.**` (`208/854` là dòng kẻ `*****`), `0/854` bảng pipe (bảng thật căn khoảng trắng), `105/854` không Điều chặt / `59–72/854` lỏng, ~58 bài vừa `3072` tokens mức `doc`. | Master, TV1, TV3 |
| **Regex bỏ ép `\n\s*\n` & khóa kép `(subdoc_idx, article_num)`** | Không | Ép dòng trống làm tụt bài khớp điều khoản từ `627/854` xuống `504/854`; `34–35` bài reset `Điều 1` (Quyết định kèm Quy chế). Thêm `subdoc_idx` và hỗ trợ `.-`/`:`/cuối dòng, lọc trích dẫn lạc thứ tự. | Master, TV1, TV3 |
| **Chuẩn hóa bỏ dấu cho `doc_codes`** | **Có gián tiếp (Mục 1)** | Thực tế `573/854` bài VI dùng `NĐ-` ↔ `551/854` bài EN dùng `ND-` (`31/50` public test). Bỏ dấu (`Đ→D`/NFKD) + in hoa trước khi so khớp ở `eval_metrics.py` và `postprocess_translation`. | Master, TV1, TV3 |
| **`markdown_structure` bám dữ liệu thật & môi trường `venv`** | **Có gián tiếp (Mục 1)** | Đánh giá cấu trúc thực tế (đoạn, điều/chương/khoản, Quốc hiệu, dòng kẻ `-----`/`*****`, dự phòng `#`/pipe). Dùng `python -m venv .venv` (không dùng `conda`), ưu tiên Python 3.12 và PyTorch CUDA `cu124`. | Master, TV1, TV3 |

---

## 4. Phân loại nhanh khi nhóm muốn chỉnh sửa

| Mức độ ảnh hưởng | Các mục có thể đổi ngay không ảnh hưởng người khác | Các mục *Interface Contract* (cần cả 3 người thống nhất lại nếu đổi) |
| :--- | :--- | :--- |
| **Cục bộ (1 thành viên tự chỉnh)** | Quy mô Glossary (150–400), ngưỡng lọc `[0.62, 1.45]`, tỷ lệ subsampling (10–20%), `r`/`alpha`/`lr`, `glossary dropout`, `max_batch_tokens`, `length_ratio`, `excerpt_chars`, tên file `.zip`. | — |
| **Liên nhóm (phải đồng bộ cả 5 file)** | — | Kết quả chốt backbone tại Mốc 1 (`Qwen` 1 model vs `vinai-translate` 2 model), tỷ lệ/seed split `train_split`/`val_split`/`val_fast`, chữ ký hàm trong `chunker.py` / `glossary.py` / `prompt_builder.py` / `eval_metrics.py`, cấu trúc `./models/` & `inference_config.json`, mốc Freeze. |
