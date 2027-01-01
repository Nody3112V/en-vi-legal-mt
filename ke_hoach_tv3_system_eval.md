# Playbook Thực Chiến — Thành Viên 3 (TV3): Chunker, Inference Tối Ưu, Đánh Giá 5 Tiêu Chí, Baseline NMT & Đóng Gói

> **Tài liệu liên kết:** [phan_cong_cong_viec_legal_mt.md](phan_cong_cong_viec_legal_mt.md)
> **Mô hình chính mặc định:** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số, chạy FP16 trực tiếp ~3.1 GB VRAM, **không cần 4-bit** trên GPU 6–8 GB).
> **Môi trường máy local tham chiếu:** **Windows + GPU NVIDIA 6–8 GB VRAM** (`PyTorch CUDA` + `attn_implementation="sdpa"`, tránh build `vLLM`/`flash-attn` vốn dễ lỗi trên Windows).
> **Tài nguyên bổ sung:** **Kaggle #3** để chạy Baseline NMT truyền thống (`EnViT5-base` hoặc `NLLB-200-distilled-600M`).

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & sản phẩm do TV3 sở hữu
| Đường dẫn | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/chunker.py` | Tách/ghép đơn ngữ bảo toàn Markdown + hậu xử lý tất định | **v1: Ngày 2 / Full: Ngày 4** |
| `notebooks/baseline_nmt.ipynb` | Baseline NMT truyền thống (`EnViT5-base` / `NLLB-600M`) | **Cuối Ngày 2** |
| `src/eval.py` | Bộ đo tự động đủ **5 tiêu chí + Peak VRAM/RAM** + xuất Rubric | **v1: Ngày 2 / Full: Ngày 6** |
| `inference.py` | CLI suy luận chuẩn đề bài đặt ở **thư mục gốc** | **v1: Ngày 2 / Tối ưu: Ngày 8** |
| `scripts/download_models.py` | Tải checkpoint HF công khai thẳng vào `./models/` + check `≤ 3B` | **Cuối Ngày 8** |
| `public_test_submission.csv` | Kết quả chính thức 50 dòng ở **thư mục gốc** | **Ngày 10–11** |
| `requirements.txt` & `README.md` | Khóa phiên bản thư viện & hướng dẫn tái lập chuẩn đề bài | **Ngày 10–11** |
| `report/part3_system_eval.md` | Phần báo cáo kiến trúc hệ thống, eval, hiệu năng & tối ưu | **Cuối Ngày 10** |
| `report/Final_Report.pdf` | Ghép 3 phần (`part1` + `part2` + `part3`) & xuất PDF | **Ngày 11** |
| `<ten_nhom>_legal_mt.zip` | Gói nộp Canvas sạch trước **`20:00 ngày 12/01/2027`** | **Ngày 12** |

### 1.2. Quan hệ phụ thuộc với TV1 & TV2
* **Làm việc không phụ thuộc (Unblocking):** Ngay Ngày 1–2, tải trực tiếp **`Qwen/Qwen2.5-1.5B-Instruct`** gốc vào `./models/` để chạy thông `inference.py` + `src/eval.py` mà **không chờ TV2 train xong**.
* **Đầu vào TV3 cần nhận:**
  * Từ **TV1 (Cuối Ngày 1):** `data/splits/{train_split,val_split,public_test}.csv`.
  * Từ **TV2 (Cuối Ngày 2):** `src/prompt_builder.py` (v1) + `val_preds_zeroshot.csv`.
  * Từ **TV1 (Cuối Ngày 4):** `data/glossary/legal_glossary.json` và `src/glossary.py`.
  * Từ **TV2 (Cuối Ngày 9 — Freeze):** Link Hugging Face **Public** + `config/inference_config.json`.
  * Từ **TV1 & TV2 (Cuối Ngày 10):** `report/part1_data_glossary.md` và `report/part2_modeling_ablation.md`.

### 1.3. Quy trình Git
```powershell
git checkout -b feat/tv3-inference-eval
git add inference.py src/chunker.py src/eval.py scripts/download_models.py notebooks/baseline_nmt.ipynb requirements.txt README.md report/part3_system_eval.md
git commit -m "feat(tv3): ..."
git push -u origin feat/tv3-inference-eval
```

---

## 2. Giao ước API & CLI bắt buộc (Khớp 100% với TV1 & TV2)

### 2.1. Chữ ký hàm bắt buộc của `src/chunker.py`
```python
def split_markdown_chunks(
    text: str,
    tokenizer,
    max_chunk_tokens: int = 1024,
) -> list[dict]:
    """
    Tách văn bản đơn ngữ dài thành các chunk bảo toàn Markdown.
    Mỗi dict trả về gồm:
      {
        "chunk_id": int,
        "text": str,
        "leading_sep": str,
        "trailing_sep": str,
        "is_table": bool
      }
    Quy tắc:
    - Ưu tiên cắt tại tiêu đề (#, ##, ###) và điều khoản (Điều X, Article X, Section X).
    - Không cắt ngang giữa bảng Markdown (|...|) hoặc danh sách đang liền mạch.
    - Nếu 1 bảng vượt max_chunk_tokens: chia theo nhóm dòng và lặp lại dòng header + separator của bảng.
    """

def reconstruct_markdown(translated_chunks: list[dict]) -> str:
    """Ghép nối các chunk đã dịch theo đúng chunk_id, giữ nguyên leading_sep/trailing_sep và xuống dòng."""

def postprocess_translation(
    raw_output: str,
    source_chunk: str,
    direction: str,
) -> tuple[str, list[str]]:
    """
    Trả về (cleaned_text, warnings).
    - Cắt lời dẫn thừa (VD: 'Dưới đây là bản dịch:', 'Here is the translation:').
    - Bỏ code fence bao ngoài thừa (```markdown ... ```) và khối <think>...</think> nếu còn sót.
    - Kiểm tra & ghi warnings nếu lệch số liệu, ngày tháng/thời hạn, mã văn bản (.../NĐ-CP),
      tham chiếu chéo hoặc số cột bảng Markdown.
    """
```

### 2.2. CLI chuẩn của `inference.py` (Đề bài Mục 7 — Không sửa code khi chấm)
```powershell
python inference.py --input private.csv --model_dir ./models --output predictions.csv
```
* **Đọc CSV:** `encoding="utf-8-sig"` (an toàn với file có/không BOM từ Excel/Windows).
* **Ghi CSV:** `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn cho multiline Markdown (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`).
* **Kiểm tra số bản ghi:** Luôn kiểm tra bằng `len(pd.read_csv(output))`, **tuyệt đối không** đếm dòng vật lý.

### 2.3. CLI chuẩn của `src/eval.py`
```powershell
# Chấm tự động đủ 5 tiêu chí
python src/eval.py --pred val_preds_run3.csv --ref data/splits/val_split.csv --glossary data/glossary/legal_glossary.json --output eval_run3.json

# Xuất 21 mẫu phân tầng (3 mẫu x 7 lĩnh vực) để 3 thành viên chấm Human Rubric
python src/eval.py --pred val_preds_run3.csv --ref data/splits/val_split.csv --glossary data/glossary/legal_glossary.json --export_rubric_samples 21 --output rubric_sheet.csv
```

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 1 → Ngày 14)

### Ngày 1 (`01/01/2027`) — Setup Windows CUDA & Khởi tạo `chunker.py` v1
- [ ] Thiết lập môi trường Windows PowerShell sạch và kiểm tra GPU 6–8 GB VRAM:
  ```powershell
  $env:PYTHONUTF8 = "1"
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  ```
- [ ] Cài đặt thư viện cần thiết (ưu tiên `torch` có CUDA tương thích, `transformers`, `peft`, `accelerate`, `sacrebleu`, `pandas`, `openpyxl`, `psutil`, `huggingface_hub`, `bitsandbytes` *tùy chọn dự phòng* — **không cài `vllm` hay `flash-attn` trên Windows**).
- [ ] Tải tạm base model `Qwen/Qwen2.5-1.5B-Instruct` về `./models/` để unblock ngay từ đầu.
- [ ] Viết `src/chunker.py` v1 (`split_markdown_chunks`, `reconstruct_markdown` cơ bản).

### Ngày 2 (`02/01/2027`) — Chạy thông `inference.py` v1, Baseline NMT & Mốc 1
- [ ] Dựng `inference.py` v1 (chạy được end-to-end với base model trong `./models/`): xử lý an toàn cột `english_markdown` / `vietnamese_markdown`, giữ nguyên thứ tự `sample_id`, xuất đúng `sample_id,vi_prediction,en_prediction`.
- [ ] Chạy thử trên `data/splits/public_test.csv` để xác nhận pipeline chạy thông từ đầu đến cuối trước khi tối ưu sâu.
- [ ] Trên **Kaggle #3**, chạy `notebooks/baseline_nmt.ipynb` (**`EnViT5-base`** ~275M hoặc **`NLLB-200-distilled-600M`**) trên `val_split.csv`, lưu `val_preds_baseline_nmt.csv`.
- [ ] Khởi tạo khung `src/eval.py` v1 (SacreBLEU cơ bản) để chấm thử `val_preds_baseline_nmt.csv` và `val_preds_zeroshot.csv` của TV2.
- [ ] Chốt **Mốc 1 (Cuối Ngày 2)** cùng TV1 & TV2.

### Ngày 3–4 (`03–04/01/2027`) — Hoàn thiện `src/chunker.py` & Hậu xử lý tất định
- [ ] Xử lý triệt để các ca khó của văn bản pháp luật Markdown:
  * Bảng Markdown dài vượt `max_chunk_tokens` → tách theo cụm dòng, **lặp lại dòng header + dòng `|---|---|`**.
  * Danh sách lồng nhau (`1.`, `1.1.`, `(a)`, `-`) → giữ trọn trong cùng chunk nếu còn trong ngưỡng token.
  * Giữ nguyên tiêu đề đi kèm đoạn nội dung ngay dưới nó (không để tiêu đề "mồ côi" nằm cuối chunk trước).
- [ ] Hoàn thiện `postprocess_translation`:
  * Regex cắt lời dẫn thừa (`Dưới đây là bản dịch...`, `Here is the translation...`, `Translation:`), bỏ ```markdown bao ngoài và `<think>...</think>`.
  * Kiểm tra bảo toàn & xuất `warnings`: tập chữ số/số tiền, định dạng ngày/thời hạn, số hiệu văn bản (`.../NĐ-CP`, `.../TT-...`, `.../QH`), tham chiếu điều khoản và số cột bảng.
- [ ] Viết unit test nhỏ (3–4 văn bản mẫu có bảng dài, danh sách, dấu ngoặc kép, xuống dòng liên tiếp) xác nhận tách → giả lập dịch → ghép lại **không mất cấu trúc**.

### Ngày 5–6 (`05–06/01/2027`) — Hoàn thiện `src/eval.py` đủ 5 tiêu chí & Mốc 2
- [ ] **Tiêu chí 1 — Translation Quality (`SacreBLEU`):**
  * Chiều `vi2en`: `sacrebleu.corpus_bleu(..., tokenize="13a")`.
  * Chiều `en2vi`: `sacrebleu.corpus_bleu(..., tokenize="intl")` *(ghi rõ tokenizer & `bleu.format(signature=True)` vào file JSON/báo cáo; có thể in thêm `chrF++` làm chỉ số đối chiếu)*.
- [ ] **Tiêu chí 2 — Terminology Correctness:** Dùng `data/glossary/legal_glossary.json` — với mỗi tài liệu, nếu thuật ngữ nguồn xuất hiện trong `source`, kiểm tra thuật ngữ đích có xuất hiện trong `prediction` (trả về micro & macro accuracy).
- [ ] **Tiêu chí 3 — Terminology Consistency:** Với các thuật ngữ/định nghĩa xuất hiện ≥ 2 lần trong cùng một văn bản, đo tỷ lệ bản dịch giữ nhất quán **1 cách dịch duy nhất** xuyên suốt văn bản (tính trung bình theo tài liệu).
- [ ] **Tiêu chí 4 — Legal Translation Accuracy:**
  * *Tự động:* Tỷ lệ bảo toàn **động từ tình thái & ngoại lệ** (*shall/must/may/shall not/unless/except* ↔ *phải/có nghĩa vụ/có quyền/không được/trừ trường hợp*), số liệu, thời hạn, ký hiệu văn bản, số tiêu đề (`#`) & số dòng bảng Markdown.
  * *Human Rubric:* Cờ `--export_rubric_samples 21` lấy ngẫu nhiên có `seed=42` **3 tài liệu × 7 lĩnh vực** → xuất CSV gồm `sample_id, domain, direction, source, ref, pred` kèm cột trống chấm điểm 1–5 (`Obligation_Rights`, `Conditions_Exceptions`, `Terminology`, `Markdown_Preservation`, `Comment`).
- [ ] **Tiêu chí 5 — Inference Time & Peak Memory:**
  * Đo **thời gian trung bình (giây/tài liệu)** & tổng thời gian chạy.
  * **Peak GPU VRAM:** Gọi `torch.cuda.reset_peak_memory_stats()` trước khi suy luận, ghi cả `torch.cuda.max_memory_allocated() / 1024**2` và `torch.cuda.max_memory_reserved() / 1024**2` (MB).
  * **Peak CPU RAM:** Dùng thread/helper lấy đỉnh **`psutil.Process().memory_info().rss / 1024**2`** (MB) — **KHÔNG dùng `tracemalloc`** vì bỏ sót tensor C++ của PyTorch.
- [ ] Chấm đủ `Baseline NMT`, `Zero-shot`, `Run 1`, `Run 2` tại **Mốc 2 (Cuối Ngày 6)**.

### Ngày 7–8 (`07–08/01/2027`) — Tối ưu hóa `inference.py` & `scripts/download_models.py`
- [ ] Tối ưu `inference.py` cho **Windows + NVIDIA 6–8 GB VRAM**:
  * Đọc `config/inference_config.json` (tự động dùng giá trị mặc định an toàn nếu file không có trong `--model_dir`).
  * **Nạp 1 mô hình duy nhất** cho cả 2 chiều: `torch_dtype=torch.float16`, `attn_implementation="sdpa"`, `model.eval()`. *(Dự phòng: chỉ fallback sang 4-bit `bitsandbytes` nếu VRAM trống `< 5 GB`.)*
  * **Length-sorted batching với `padding_side="left"`:**
    > [!IMPORTANT]
    > **Decoder-only LLM (`Qwen2.5`) bắt buộc `tokenizer.padding_side = "left"` khi generate theo batch!** Nếu để `right`, token pad nằm giữa prompt và câu sinh ra làm hỏng output và suy giảm nghiêm trọng chất lượng.
  * **`max_new_tokens` động theo batch:** `min(cap, int(max_input_len * length_ratio) + extra_tokens)` giúp cắt nhanh chunk ngắn, không sinh lặp dài.
  * `do_sample=False`, `use_cache=True`, `pad_token_id=tokenizer.eos_token_id` (nếu thiếu pad_token riêng).
  * **Truyền `doc_terms` (Dynamic Per-Document Glossary)** từ `extract_doc_defined_terms()` xuyên suốt mọi chunk của cùng một `sample_id`.
  * Nếu gặp `torch.cuda.OutOfMemoryError`, tự giảm batch size xuống 1 cho chunk dài đó và `torch.cuda.empty_cache()` (graceful fallback thay vì crash).
- [ ] Benchmark thực tế trên máy Windows 6–8 GB VRAM (`batch_size = 1` vs `2` vs `4`) để chốt cấu hình nhanh nhất mà vẫn an toàn VRAM.
- [ ] Viết `scripts/download_models.py`: tải trực tiếp repo HF công khai trong `config/inference_config.json` về `./models/` (dùng `huggingface_hub.snapshot_download(..., local_dir="./models")`) và in kiểm tra `total_params <= 3_000_000_000`.

### Ngày 8–9 (`08–09/01/2027`) — Tích hợp Checkpoint HF thật & Kiểm thử kịch bản biên (`Mốc Freeze`)
- [ ] Tải checkpoint chính thức của TV2 bằng `python scripts/download_models.py`.
- [ ] Chạy `src/eval.py` xuất **bảng tổng hợp cuối cùng** (`Baseline NMT` vs `Zero-shot` vs `Run 1` vs `Run 2` vs `Run 3 (Final)`).
- [ ] Tạo và chạy thử **4 file mock `private.csv`** kiểm tra kịch bản biên:
  1. `mock_en_only.csv`: chỉ có `sample_id,english_markdown` → `en_prediction` rỗng, không lỗi.
  2. `mock_vi_only.csv`: chỉ có `sample_id,vietnamese_markdown` → `vi_prediction` rỗng, không lỗi.
  3. `mock_mixed_nan.csv`: cả 2 cột xen kẽ ô trống / `NaN` → dịch độc lập ô có dữ liệu.
  4. `mock_multiline_md.csv`: chứa `\n`, dấu phẩy `,`, dấu ngoặc kép `"` và bảng Markdown `|...|` → mở lại bằng `pandas.read_csv()` đúng số dòng và nguyên vẹn cấu trúc.
- [ ] Đồng chấm **Human Rubric** (1/3 trong số 14–21 mẫu) và tổng hợp điểm trung bình của 3 thành viên.
- [ ] **Mốc Freeze (Cuối Ngày 9):** Đóng băng toàn bộ code, prompt, checkpoint và `requirements.txt`.

### Ngày 10–12 (`10–12/01/2027`) — Sinh file nộp, `README.md`, `Final_Report.pdf` & Đóng gói `.zip`
- [ ] Chạy lệnh chính thức tạo `public_test_submission.csv` ngay tại **thư mục gốc**:
  ```powershell
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
- [ ] Chạy script kiểm định `public_test_submission.csv`:
  ```powershell
  python -c "import pandas as pd; ref=pd.read_csv('data/splits/public_test.csv', encoding='utf-8-sig'); sub=pd.read_csv('public_test_submission.csv', encoding='utf-8'); assert list(sub.columns)==['sample_id','vi_prediction','en_prediction']; assert len(sub)==50; assert (sub['sample_id'].values==ref['sample_id'].values).all(); assert sub['vi_prediction'].notna().all() and sub['en_prediction'].notna().all(); print('SUBMISSION VALID 100%!')"
  ```
- [ ] Viết `requirements.txt` (khóa phiên bản cụ thể đã test: `torch==...`, `transformers==...`, `peft==...`, `accelerate==...`, `sacrebleu==...`, `pandas==...`, `openpyxl==...`, `psutil==...`, `huggingface_hub==...`).
- [ ] Hoàn thiện `README.md` đủ mọi mục đề bài yêu cầu (cách cài đặt, phiên bản thư viện, đường dẫn Hugging Face công khai + cấu hình từng chiều `en2vi`/`vi2en`, lệnh tải model vào `./models`, lệnh chạy `inference.py`, mô tả gói dữ liệu tăng cường).
- [ ] Viết `report/part3_system_eval.md` (dàn ý Mục 4) → ghép với `part1_data_glossary.md` & `part2_modeling_ablation.md` → kiểm tra định dạng bảng/biểu đồ/mã font tiếng Việt → xuất **`report/Final_Report.pdf`**.
- [ ] Đóng gói **`.zip` sạch** theo đúng quy cách (xem Mục 5 bên dưới), gửi TV2 chạy **Clean-Machine Test**, sau đó kiểm tra lại lần cuối và nộp lên Canvas **trước `20:00 ngày 12/01/2027`** *(đệm 4 giờ trước hạn `23:59`)*.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung (Ngày 13) và chuẩn bị kỹ phần vấn đáp trọng tâm TV3 (Mục 6).

---

## 4. Dàn ý `report/part3_system_eval.md` & Cấu trúc ghép `Final_Report.pdf`

### Nội dung phần 3 (TV3 viết)
1. **Kiến trúc pipeline suy luận end-to-end:** Sơ đồ luồng `CSV (utf-8-sig)` → `Chunker` → `Dynamic/Static Glossary` → `Prompt Builder` → `Qwen2.5-1.5B FP16 SDPA (Left-padding Batched)` → `Post-processor` → `Reconstruct` → `CSV (utf-8)`.
2. **Thuật toán Markdown Chunking & Hậu xử lý:** Quy tắc bảo toàn bảng/danh sách, lặp header bảng dài, kiểm tra số liệu/ký hiệu/tham chiếu.
3. **Phương pháp đánh giá đủ 5 tiêu chí:** Định nghĩa metric, SacreBLEU signature/tokenizer, thiết kế automated Legal Accuracy + **Human Rubric 7 lĩnh vực**, cách đo **Peak VRAM & Peak RAM (`psutil` RSS)**.
4. **Bảng kết quả tổng hợp & So sánh hiệu năng:**
   * Bảng 1: So sánh `Baseline NMT` vs `Zero-shot SLM` vs `Run 1` vs `Run 2` vs `Run 3 (Final)` trên cả 2 chiều.
   * Bảng 2: Kết quả chấm **Human Rubric** (điểm trung bình theo 7 lĩnh vực & 4 tiêu chí pháp lý).
   * Bảng 3: Benchmark tốc độ & bộ nhớ trên Windows GPU 6–8 GB (`batch_size=1` vs `2` vs `4`: giây/tài liệu, Peak VRAM Allocated/Reserved, Peak CPU RAM RSS).
5. **Xử lý kịch bản biên `private.csv`, Hạn chế & Hướng phát triển.**

---

## 5. Quy cách đóng gói `.zip` sạch & Lệnh kiểm tra trên PowerShell

### Danh sách BẮT BUỘC có trong `.zip`
* Thư mục gốc: `inference.py`, `public_test_submission.csv`, `README.md`, `requirements.txt`
* `config/inference_config.json`, `scripts/download_models.py`
* `src/` (`split_data.py`, `aligner.py`, `glossary.py`, `prompt_builder.py`, `chunker.py`, `train_qlora.py`, `eval.py`)
* `notebooks/` (`eda_and_align.ipynb`, `train_bidirectional.ipynb`, `baseline_nmt.ipynb`)
* `data/glossary/legal_glossary.json`, `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md`
* `report/Final_Report.pdf`

### Danh sách LOẠI TRỪ khỏi `.zip`
* Trọng số mô hình nặng `./models/` *(đã đăng công khai trên Hugging Face)*
* `.venv/`, `.git/`, `__pycache__/`, `.ipynb_checkpoints/`, file mock/temp/cache.

### Lệnh tạo & kiểm tra file `.zip` (Windows PowerShell)
```powershell
# Gom sang thư mục staging sạch rồi nén để tránh lẫn .venv/.git/models
$stage = "..\submit_staging"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Path $stage | Out-Null

Copy-Item inference.py, public_test_submission.csv, README.md, requirements.txt $stage
Copy-Item -Recurse config, scripts, src, notebooks $stage
New-Item -ItemType Directory -Path "$stage\data" | Out-Null
Copy-Item -Recurse data\glossary, data\augmented $stage\data
New-Item -ItemType Directory -Path "$stage\report" | Out-Null
Copy-Item report\Final_Report.pdf $stage\report

# Xóa __pycache__ nếu có
Get-ChildItem -Path $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Compress-Archive -Path "$stage\*" -DestinationPath "..\legal_mt_submission.zip" -Force
Get-Item "..\legal_mt_submission.zip" | Select-Object Name, Length
```

---

## 6. Bẫy kỹ thuật thường gặp & Ngân hàng câu hỏi vấn đáp (TV3)

### Bẫy kỹ thuật Windows & PyTorch
* **Lỗi encoding tiếng Việt `UnicodeDecodeError: 'charmap'`:** Windows mặc định dùng `cp1252`. Luôn truyền `encoding="utf-8-sig"` / `encoding="utf-8"` tường minh trong mọi lệnh `open()`, `read_csv()`, `to_csv()` và đặt `$env:PYTHONUTF8 = "1"`.
* **Dùng `padding_side="right"` khi batch generate:** Gây rác output nghiêm trọng trên mô hình Causal LM → bắt buộc `tokenizer.padding_side = "left"`.
* **Dùng `tracemalloc` đo Peak RAM PyTorch:** `tracemalloc` chỉ thấy Python heap, bỏ sót trọng số/tensor C++ → phải đo **`psutil.Process().memory_info().rss`**.
* **Đếm sai dòng `public_test_submission.csv` bằng `wc -l`:** Văn bản Markdown nhiều dòng có rất nhiều `\n` trong ô CSV → luôn kiểm tra bằng `pandas.read_csv()`.
* **Quên `torch.cuda.reset_peak_memory_stats()`:** Phải reset trước lượt benchmark mới để Peak VRAM không bị dính giá trị của lần chạy trước.

### Checklist DoD (TV3)
- [ ] `inference.py` chạy đúng lệnh đề bài không cần sửa mã nguồn.
- [ ] Pass đủ 4 file mock `private.csv` (En-only, Vi-only, mixed/NaN, multiline Markdown).
- [ ] `src/eval.py` xuất đủ 5 tiêu chí + Peak VRAM/RAM + `rubric_sheet.csv`.
- [ ] `public_test_submission.csv` ở thư mục gốc pass script kiểm định 100%.
- [ ] `README.md`, `requirements.txt`, `report/Final_Report.pdf` đầy đủ, rõ ràng, không lỗi font tiếng Việt.
- [ ] Tệp `.zip` sạch, TV2 đã test giải nén → tải HF → chạy CLI thành công, nộp trước `20:00` ngày `12/01/2027`.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV3)
1. **Hệ thống tách và ghép lại văn bản pháp luật có bảng biểu dài như thế nào để không vỡ Markdown?** *(Tách ưu tiên heading/`Điều X`/`Article X`, giữ khối bảng/danh sách nguyên tử, lặp lại header nếu bảng vượt `max_chunk_tokens`, ghép lại theo `leading_sep`/`trailing_sep`.)*
2. **Làm sao nhóm đánh giá tiêu chí `Legal Translation Accuracy` chứ không chỉ mỗi `SacreBLEU`?** *(Kết hợp kiểm tra tự động động từ tình thái/điều kiện/ngoại lệ + số liệu/ký hiệu/tham chiếu/Markdown + Human Rubric phân tầng 21 mẫu đủ 7 lĩnh vực.)*
3. **Tại sao phải dùng `left-padding` và `max_new_tokens` động khi batching suy luận?** *(Decoder-only LM sinh nối tiếp từ cuối chuỗi nên left-padding tránh chèn pad giữa prompt và output; `max_new_tokens` động cắt lãng phí tính toán ở chunk ngắn.)*
4. **Vì sao đo Peak RAM bằng `psutil` RSS thay vì `tracemalloc`?** *(`tracemalloc` không theo dõi được bộ nhớ cấp phát ở tầng C++/libtorch của PyTorch.)*
5. **Chương trình `inference.py` xử lý thế nào khi `private.csv` chỉ có 1 cột hoặc có ô trống/Markdown chứa dấu phẩy và ngoặc kép?** *(Kiểm tra cột tồn tại, bỏ qua ô `NaN` trả `""`, đọc `utf-8-sig`, ghi `utf-8` chuẩn CSV quoting & `lineterminator="\n"`.)*
6. **Vì sao nhóm chạy FP16 + SDPA thay vì lượng tử hóa 4-bit hay vLLM trên máy local Windows 6–8 GB?** *(`Qwen2.5-1.5B` ở FP16 chỉ ~3.1 GB VRAM nên chạy mượt & nhanh hơn 4-bit trên GPU 6–8 GB; SDPA có sẵn trong PyTorch và tương thích hoàn toàn Windows không cần build kernel Linux.)*
