# Tổng Hợp Các Lựa Chọn Ngoài Yêu Cầu Đề Bài Trong Bộ Kế Hoạch Phân Công

> **Phạm vi đối chiếu:** Tài liệu này liệt kê **tất cả các quyết định, giả định, quy ước, siêu tham số, ngưỡng lọc và quy trình** không có trong đề bài PDF nhưng đã được đưa vào 4 file kế hoạch của nhóm:
> - [Phan_cong_chung.md](Phan_cong_chung.md)
> - [ke_hoach_tv1_data_glossary.md](ke_hoach_tv1_data_glossary.md)
> - [ke_hoach_tv2_train_ablation.md](ke_hoach_tv2_train_ablation.md)
> - [ke_hoach_tv3_system_eval.md](ke_hoach_tv3_system_eval.md)
>
> **Mục đích:** Giúp nhóm phân biệt rạch ròi giữa **(1) yêu cầu cứng bắt buộc của đề bài** và **(2) các lựa chọn thiết kế có thể tùy chỉnh** trong quá trình thực hiện thực tế.

---

## 1. Mốc đối chiếu: Những yêu cầu thực sự CÓ trong đề bài PDF

Để dễ so sánh, dưới đây là toàn bộ ràng buộc và khuyến nghị xuất hiện trực tiếp trong đề bài gốc:

* **Bài toán & dữ liệu:** Dịch toàn bộ văn bản pháp luật hai chiều (**Anh → Việt** và **Việt → Anh**); giữ chính xác quyền/nghĩa vụ, điều kiện/ngoại lệ, thuật ngữ nhất quán, số liệu, thời hạn, ký hiệu văn bản, tham chiếu giữa các điều khoản và cấu trúc Markdown. Bộ dữ liệu gồm 1.004 cặp thuộc 7 lĩnh vực: `en-vi-train.csv` (854 cặp), `en-vi-public_test.xlsx` (50 cặp), và Private Test (ẩn). Các cột đầu vào: `sample_id`, `english_markdown`, `vietnamese_markdown`.
* **Ràng buộc mô hình:** Mỗi mô hình `≤ 3B` tham số; được phép dùng mô hình huấn luyện trước, tinh chỉnh, tăng cường dữ liệu; hệ thống phải chạy **local**, không gọi API bên ngoài.
* **Tiêu chí đánh giá:** Đánh giá cả 2 chiều theo **Translation Quality (`SacreBLEU`)**, **Terminology Correctness**, **Terminology Consistency**, **Legal Translation Accuracy**, **Inference Time** (trung bình) và **mức sử dụng bộ nhớ cao nhất (Peak Memory)**.
* **Yêu cầu nộp bài:** Mã nguồn xử lý dữ liệu, huấn luyện/tinh chỉnh (nếu có), `inference.py` đặt ở thư mục gốc; `README.md` (cách cài đặt, phiên bản thư viện, các lệnh cần chạy, link Hugging Face công khai và cấu hình từng chiều); `public_test_submission.csv` (UTF-8, giữ nguyên thứ tự & mã tài liệu, đúng 50 bản ghi không tính dòng tiêu đề `sample_id,vi_prediction,en_prediction`, trong đó `vi_prediction` = En→Vi và `en_prediction` = Vi→En); dữ liệu tăng cường kèm mô tả nguồn/phương pháp/cách sử dụng *(nếu có augment)*; checkpoint **Public** trên Hugging Face; report **PDF**; đóng tất cả vào `.zip` nộp trên Canvas.
* **Chạy suy luận bắt buộc:** Tải mô hình vào `./models` rồi chạy không sửa mã nguồn:
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
  Tệp `private.csv` UTF-8 có `sample_id` và **ít nhất 1 trong 2 cột** `english_markdown`, `vietnamese_markdown`; dịch độc lập từng cột có nội dung; Public Test xuất từ Excel sang CSV trước khi chạy.
* **Khuyến nghị (không bắt buộc):** Dùng LoRA trên Kaggle; gộp adapter vào mô hình gốc trước khi đăng Hugging Face (nếu nộp adapter riêng thì ghi rõ phiên bản base model, cách tải và cách nạp).
* **Mốc thời gian cứng:** Nộp bài trước **`23:59 ngày 12/01/2027`**; vấn đáp ngày **`14/01/2027`**.

---

## 2. Nhóm A — Các lựa chọn ngoài đề bài đã được người dùng xác nhận

| # | Hạng mục | Đề bài quy định gì? | Lựa chọn đã chốt trong 4 file | Lý do kỹ thuật |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Kiến trúc số lượng mô hình** | Chỉ ghi *"Mỗi mô hình ≤ 3B"* và *"cấu hình cho từng chiều dịch"*, không bắt buộc 1 hay 2 mô hình. | **1 mô hình 2 chiều thống nhất** (`en2vi` & `vi2en` qua instruction/direction tag). | Tận dụng tín hiệu song ngữ chéo hai chiều; nạp 1 lần duy nhất giúp giảm VRAM & thời gian khởi tạo. |
| 2 | **Mô hình nền (backbone) cụ thể** | Không chỉ định họ mô hình hay tên mô hình nào. | Chốt mặc định **`Qwen/Qwen2.5-1.5B-Instruct`** (~1.54B). Ghi chú **`Qwen/Qwen3-1.7B`** (~1.72B, bắt buộc `enable_thinking=False`) và **`google/gemma-2-2b-it`** (~2.61B) là thử nghiệm đối chiếu tùy chọn. **Loại `Qwen2.5-3B-Instruct` (~3.09B).** | Đảm bảo chắc chắn `≤ 3.000.000.000` tham số (tránh rủi ro `3.09B` bị kiểm tra tự động loại) và chạy FP16 mượt trên GPU 6–8 GB VRAM không cần lượng tử hóa 4-bit. |
| 3 | **Cấu trúc phân vai nhóm** | Không quy định số thành viên hay cách chia việc. | Chia **3 vai theo chức năng**: **TV1** (Data/Alignment/Glossary/Aug) — **TV2** (Train/Ablation/Merge/HF) — **TV3** (Chunker/Inference/Eval/NMT Baseline/Đóng gói). | Dữ liệu là cặp song song nên chia theo chức năng tránh trùng lặp 100%, không lệch thuật ngữ và giảm nút cổ chai đầu/cuối. |
| 4 | **Chiến lược tăng cường dữ liệu** | Chỉ ghi *"có thể augment dữ liệu"*; nếu có thì phải nộp kèm + mô tả. | **Augmentation nội tại** hoàn toàn từ `train_split.csv` (không dùng dữ liệu/API bên ngoài). | An toàn ràng buộc không API, nhất quán văn phong pháp lý, tái lập 100% và dễ kiểm soát chống rò rỉ dữ liệu. |
| 5 | **Khung thời gian & môi trường chạy** | Chỉ chốt hạn nộp `12/01/2027` và yêu cầu chạy local. | Lập kế hoạch **sprint 12 ngày** (`01/01 → 12/01/2027`), chạy trên **Windows, Python 3.12, GPU RTX 3050 6GB VRAM** *(cùng 3 tài khoản Kaggle miễn phí)*. | Sát thực tế máy kiểm thử và ngân sách thời gian/GPU hiện có của nhóm. |

---

## 3. Nhóm B — Toàn bộ lựa chọn kỹ thuật, quy ước & công cụ tự quyết định

### 3.1. Dữ liệu, Split, Alignment, Glossary & Augmentation (TV1)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Tỷ lệ & cách chia Train/Val/ValFast** | Không | Chia **`90/10`**, **`seed=42`**, **phân tầng (`stratify`)** theo cột `category` có sẵn (7 lĩnh vực) → `train_split.csv` (~768 cặp), `val_split.csv` (~86 cặp), và trích **`val_fast.csv` (21 bài = 3 × 7 lĩnh vực)** để đánh giá nhanh & tái sử dụng làm mẫu Human Rubric. | Master, TV1, TV2, TV3 |
| **Chuẩn hóa Unicode NFC toàn tuyến** | Không | Chuẩn hóa Unicode **NFC** ở cả **4 điểm**: `split_data.py`, `glossary.py`, `inference.py` (đầu vào & đầu ra), và `eval.py` (xử lý `59/854` bài tiếng Việt gốc NFD). | Master, TV1, TV3 |
| **Module căn chỉnh song song `src/aligner.py`** | Không | Tách riêng với `src/chunker.py` đơn ngữ; tách riêng phần Quốc hiệu/Căn cứ, dùng regex `(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]` sau `\n\s*\n` **kèm kiểm tra số điều tăng đơn điệu**, fallback cho `81` bài không có `Điều` và `988` `Điều` dài. | Master, TV1 |
| **Bộ lọc chất lượng căn chỉnh & Spot-check** | Không | Bỏ cặp rỗng/chỉ có tiêu đề, bỏ cặp lệch bảng pipe (nếu có), lọc tỷ lệ độ dài `vi_chars/en_chars` ngoài khoảng **`[0.62, 1.45]`** (theo số liệu thật: P01 `0.70`, P50 `0.89`, P99 `1.30`), kiểm tra khớp chữ số/mã số; **manual spot-check ≥ 20 cặp** (mục tiêu ≥ 95%). | TV1 |
| **Glossary Prompting 2 tầng (Tĩnh + Động)** | Không *(đề chỉ đánh giá thuật ngữ)* | Dùng cả **Glossary tĩnh** từ `train_split.csv` lẫn **Dynamic Per-Document Term Extractor** truyền qua **suy luận 2 pha**. | Master, TV1, TV2, TV3 |
| **Schema `data/glossary/legal_glossary.json`** | Không | Tự đặt cấu trúc JSON gồm `"version"`, `"modals_and_conditions"` (`en`, `vi`, `note`), `"terms"` (`en`, `vi`, `domains`, `priority`). Gợi ý quy mô **150–400 mục** chất lượng. | TV1, TV2, TV3 |
| **API `src/glossary.py` & lọc nhiễu** | Không | Tự định nghĩa **4 hàm**: `load_glossary`, `extract_doc_defined_terms`, `extract_doc_memory_from_translation`, `match_glossary_for_chunk` với mặc định **`max_items=15`**. Bắt cả mẫu ngoặc đơn lẫn **`Điều 2. Giải thích từ ngữ` / `Article 2. Definitions`**, tránh khớp nhầm `"may"` với tháng `"May"`. | TV1, TV2, TV3 |
| **Chi tiết Augmentation nội tại** | Không | Tự đặt 5 mức `granularity` (`doc`, `section`, `clause`, `window` gộp **2–4 điều khoản liên tiếp**, `backtrans` tùy chọn), bắt buộc **`src_tokens + tgt_tokens + 350 <= 3072`** (chống cắt cụt), schema **7 cột** `aug_bidirectional.csv`, kiểm định giao rỗng `parent_sample_id ∩ val_split.sample_id = ∅`. | Master, TV1, TV2 |
| **Mẫu hồ sơ `data/augmented/data_card.md`** | Đề yêu cầu *mô tả*, không có mẫu | Tự thiết kế mẫu Markdown 5 mục: Nguồn dữ liệu, Phương pháp tạo, Bộ lọc & chống rò rỉ, Bảng thống kê số lượng, Cách sử dụng khi huấn luyện. | TV1 |

### 3.2. Mô hình, Prompt, Huấn luyện QLoRA & Ablation (TV2)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **2 Baseline đối chiếu** | Không | Chạy **`EnViT5-base` (~275M) hoặc `NLLB-200-distilled-600M`** (TV3 trên Kaggle #3, **có unwrap dòng ngắt cứng ~100 ký tự trong từng đoạn**) và **`Zero-shot SLM`** chưa fine-tune (TV2). | Master, TV2, TV3 |
| **Thiết kế 3 vòng Ablation** | Không | **`Run 1` (`LoRA Base`) → `Run 2` (`+ Intrinsic Aug`) → `Run 3` (`+ Static & Dynamic Glossary Prompting`)** trên cùng `val_split.csv`. *(Thêm ghi chú `Run 2b` tùy chọn khi tune `r`/`lr`.)* | Master, TV2, TV3 |
| **Cấu hình QLoRA & Kaggle** | Đề chỉ khuyến nghị LoRA Kaggle | `BitsAndBytesConfig` 4-bit **NF4**, `double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, **`fp16=True` / `bf16=False`**, `optim="paged_adamw_8bit"`, `gradient_checkpointing=True`, `save_strategy="epoch"`, **`save_total_limit=2`**. | Master, TV2 |
| **Siêu tham số LoRA & Training** | Không | `r=16` (thử `r=32`), `lora_alpha=32/64`, `lora_dropout=0.05`, 7 `target_modules` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), `lr=2e-4` (hoặc `1.5e-4`), `cosine`, `warmup_ratio=0.05`, **`max_seq_len=3072` (filter-drop mẫu vượt trần, cấm truncation)**, 2–3 epochs, cân bằng mẫu `en2vi`/`vi2en` mỗi epoch. | TV2 |
| **Completion-only loss masking** | Không | Gán `labels = -100` cho toàn bộ token `system` + `user` prompt (kể cả Glossary), chỉ tính loss trên token bản dịch `assistant` + EOS. | Master, TV2 |
| **Glossary dropout** | Không | Ngẫu nhiên bỏ trống Glossary ở **`~15–20%`** mẫu huấn luyện Run 3 để tránh phụ thuộc cứng khi chunk không khớp từ điển. | TV2 |
| **Quy trình Merge FP16 & kiểm tra 3B** | Đề khuyến nghị *gộp adapter* | Tự quy định chi tiết: **nạp lại base model ở `torch.float16`** (cấm merge trực tiếp lên 4-bit), gọi `merge_and_unload()`, lưu `safetensors` với **`max_shard_size="2GB"`**, lưu kèm tokenizer, chạy `assert sum(p.numel() for p in model.parameters()) <= 3_000_000_000`, smoke test sau merge và kiểm tra repo HF bằng trình duyệt ẩn danh. | Master, TV2, TV3 |
| **Module `src/prompt_builder.py`** | Không | Tự định nghĩa 3 hàm dùng chung train & inference: `build_messages`, `build_training_example`, `format_prompt` (tự động truyền `enable_thinking=False` nếu gặp họ `Qwen3`). | Master, TV2, TV3 |
| **Bố trí `./models/`, `download_models.py` & `inference_config.json`** | Đề chỉ ghi *tải model vào `./models`* | Đặt trực tiếp file checkpoint (`config.json`, `safetensors`, `tokenizer`) trong `./models/` (không tách thư mục con); viết `scripts/download_models.py` dùng `snapshot_download`; lưu siêu tham số từng chiều trong `config/inference_config.json`. | Master, TV2, TV3 |

### 3.3. Chunker, Suy luận local Windows & Bộ đánh giá `src/eval.py` (TV3)

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file | File bị ảnh hưởng |
| :--- | :---: | :--- | :--- |
| **Thuật toán & API `src/chunker.py`** | Không *(đề chỉ yêu cầu giữ Markdown)* | Tự định nghĩa 3 hàm `split_markdown_chunks` (mặc định **`max_chunk_tokens=1024`**, trả 6 trường gồm thêm **`is_definition_chunk`**), `reconstruct_markdown`, `postprocess_translation`. Ưu tiên bố cục khoảng trắng/Quốc hiệu 2 cột/regex `Article|Điều` đơn điệu/fallback cho `81` bài không có `Điều` & `988` `Điều` dài; giữ xử lý bảng pipe `\|...\|` (lặp header) làm dự phòng Private Test. | Master, TV3 |
| **Hậu xử lý tất định** | Không | Tự thêm bước regex cắt lời dẫn thừa (`Dưới đây là bản dịch:`, `Here is the translation:`, ...), bỏ code fence ` ```markdown ` thừa & `<think>...</think>`, xuất danh sách `warnings` kiểm tra lệch số liệu, ngày/thời hạn, mã văn bản, tham chiếu và số cột bảng. | Master, TV3 |
| **Chiến lược chạy GPU Windows RTX 3050 6GB** | Không | Chạy **`torch.float16` + `attn_implementation="sdpa"`** (loại `vLLM`/`flash-attn` do khó build trên Windows); chỉ fallback 4-bit `bitsandbytes` khi VRAM trống **`< 5 GB`**; gặp `OutOfMemoryError` tự giảm đôi `batch_size` tới `1` và `empty_cache()`. Khi eval full `val_split.csv` trên Kaggle `T4×2` thì chạy **song song 2 GPU**. | Master, TV2, TV3 |
| **Suy luận 2 Pha, Token-Budget Batching & `max_new_tokens` động** | Không | **Pha 1** dịch batch chunk định nghĩa → trích `doc_memory`; **Pha 2** gắn `doc_memory` + length-sorted **Dynamic Token-Budget Batching** (**`max_batch_tokens=2048–3072`**, **`logits_to_keep=1`**, `padding_side="left"`); greedy decoding **`do_sample=False`**, `repetition_penalty=1.0`, `use_cache=True`; công thức `max_new_tokens` động: `en2vi` (`length_ratio=1.6`, `extra_tokens=64`, `cap=1800`), `vi2en` (`length_ratio=1.4`, `extra_tokens=64`, `cap=1600`). | Master, TV2, TV3 |
| **Quy chuẩn CSV Windows & Mock Edge Cases** | Đề yêu cầu *UTF-8 & dịch độc lập* | Bật **`$env:PYTHONUTF8 = "1"`**, đọc `encoding="utf-8-sig"`, ghi `encoding="utf-8"` + **`lineterminator="\n"`**, quoting `csv.QUOTE_MINIMAL`/`QUOTE_ALL`; kiểm định bằng `pandas.read_csv()` (không dùng `wc -l`). Tự tạo **4 file mock biên**: `mock_en_only.csv`, `mock_vi_only.csv`, `mock_mixed_nan.csv`, `mock_multiline_md.csv`. | Master, TV3 |
| **Tokenizer `SacreBLEU` & metric phụ** | Đề chỉ ghi *SacreBLEU* | Tự chọn `tokenize="13a"` cho `vi2en` và `tokenize="intl"` cho `en2vi` (in kèm `signature`), gợi ý bổ sung **`chrF++`** làm chỉ số phụ. | Master, TV3 |
| **Công thức tự động hóa 3 tiêu chí pháp lý** | Đề chỉ mô tả định tính | - `Terminology Correctness`: micro/macro tỷ lệ xuất hiện thuật ngữ đích trong `prediction`.<br>- `Terminology Consistency`: tỷ lệ thuật ngữ/định nghĩa lặp **`≥ 2 lần`** trong 1 văn bản được dịch nhất quán 1 cách dịch.<br>- `Legal Translation Accuracy` (auto): tỷ lệ bảo toàn động từ tình thái/điều kiện/ngoại lệ + số liệu, thời hạn, ký hiệu, số tiêu đề `#` & dòng bảng Markdown. | Master, TV3 |
| **Human Rubric chấm thủ công** | Không | Tự thêm cờ `--export_rubric_samples 21` lấy ngẫu nhiên (`seed=42`) **14–21 tài liệu (2–3 mẫu × 7 lĩnh vực)**, thang điểm **1–5** cho 4 cột (`Obligation_Rights`, `Conditions_Exceptions`, `Terminology`, `Markdown_Preservation`), 3 thành viên đồng chấm độc lập. | Master, TV1, TV2, TV3 |
| **Cách đo Peak VRAM & Peak CPU RAM** | Đề chỉ ghi *bộ nhớ cao nhất* | GPU VRAM: `reset_peak_memory_stats()` + `max_memory_allocated()` & `max_memory_reserved()` (MB). CPU RAM: **`psutil.Process().memory_info().rss`** (MB) — chủ động loại `tracemalloc` vì bỏ sót bộ nhớ C++ của PyTorch. | Master, TV3 |

### 3.4. Tổ chức dự án, Quy trình Git, Lộ trình, Báo cáo & Vấn đáp

| Hạng mục | Đề bài có yêu cầu? | Chi tiết tự lựa chọn trong 4 file |
| :--- | :---: | :--- |
| **Cây thư mục & tên module/script** | Chỉ cố định `inference.py`, `./models`, `README.md`, `public_test_submission.csv`, report PDF | Tự đặt toàn bộ cấu trúc `src/*.py`, `notebooks/*.ipynb`, `config/inference_config.json`, `scripts/download_models.py`, `data/splits/`, `data/glossary/`, `data/augmented/`, `report/part1..3_*.md` và đặt **`public_test_submission.csv` ở thư mục gốc**. |
| **Quy trình Git** | Không | 3 nhánh `feat/tv1-data-glossary`, `feat/tv2-train-ablation`, `feat/tv3-inference-eval`, merge vào `main` qua PR tại các mốc đồng bộ; không commit `.safetensors` nặng. |
| **Lịch chi tiết & các mốc đệm** | Chỉ chốt `23:59 12/01` & `14/01` | 4 giai đoạn: **Mốc 1** (Cuối Ngày 2), **bàn giao dữ liệu & Kaggle #1** (Cuối Ngày 4), **Mốc 2** (Cuối Ngày 6), **Mốc Freeze** (Cuối Ngày 9), **nộp sớm trước `20:00` ngày 12/01** (đệm 4 giờ), **Mock Q&A 60–90 phút** (Ngày 13). |
| **Bài kiểm thử sạch (Clean-Machine Test)** | Không | Yêu cầu TV2 giải nén chính tệp `.zip` cuối sang thư mục mới, tạo venv sạch, cài `requirements.txt`, tải HF và chạy lại CLI đề bài. |
| **Dàn ý Báo cáo & Script `.zip`** | Đề chỉ ghi *report PDF* & *đóng zip* | Chia viết song song `part1` / `part2` / `part3` → ghép `report/Final_Report.pdf`; script PowerShell gom qua thư mục staging `..\submit_staging` → nén `..\legal_mt_submission.zip` (kèm `data/splits/public_test.csv` ~5.6 MB cho Clean-Machine Test; loại trừ `./models/`, `.venv/`, `.git/`, `__pycache__/`). |
| **Ngân hàng câu hỏi vấn đáp** | Không | Tự biên soạn **18 câu hỏi dự đoán** (6 câu/thành viên) và phân công trọng tâm trả lời khi bảo vệ ngày `14/01/2027`. |

---

## 4. Phân loại nhanh khi nhóm muốn chỉnh sửa

| Mức độ ảnh hưởng | Các mục có thể đổi ngay không ảnh hưởng người khác | Các mục *Interface Contract* (cần cả 3 người thống nhất lại nếu đổi) |
| :--- | :--- | :--- |
| **Cục bộ (1 thành viên tự chỉnh)** | Quy mô Glossary (150–400), ngưỡng lọc `[0.62, 1.45]`, spot-check 20 cặp, `r`/`alpha`/`lr`/`epochs`, `glossary dropout`, `max_batch_tokens`, `length_ratio`, bỏ `backtrans`, rút gọn câu hỏi vấn đáp, tên file `.zip`. | — |
| **Liên nhóm (phải đồng bộ cả 3–4 file)** | — | Backbone chính (`Qwen2.5-1.5B-Instruct`), 1 mô hình vs 2 mô hình, tỷ lệ/seed split `train_split`/`val_split`, schema `aug_bidirectional.csv` & `legal_glossary.json`, chữ ký hàm trong `glossary.py` / `prompt_builder.py` / `chunker.py`, vị trí `./models/` & `public_test_submission.csv`, quy định Human Rubric và mốc Freeze. |
