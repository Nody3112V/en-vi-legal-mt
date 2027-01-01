# Playbook Thực Chiến — Thành Viên 3 (TV3): Chunker Lõi, Inference 1 Pha, Khung Eval, Submission Sớm & Đóng Gói

> **Tài liệu liên kết:** [Phan_cong_chung.md](Phan_cong_chung.md)
> **Đã giảm tải:** `notebooks/baseline_nmt.ipynb` và `src/eval_metrics.py` (Terminology & Legal Auto Accuracy) đã chuyển sang **TV1** để cân bằng khối lượng công việc.
> **Môi trường máy local tham chiếu:** **Windows, Python 3.12, GPU NVIDIA RTX 3050 6GB VRAM** (`PyTorch CUDA` + `attn_implementation="sdpa"`, tránh build `vLLM`/`flash-attn` vốn dễ lỗi trên Windows).
> **Mục tiêu cốt lõi:** Giao sớm `src/chunker.py` v1 (Ngày 2) để TV1 dùng chung trong `aligner.py`, đo tốc độ suy luận thực tế trên RTX 3050 6GB (Ngày 2–3), tối ưu `inference.py` **1 pha** gọn chắc chắn, sinh sớm `public_test_submission.csv` (Ngày 8–9), ghép PDF và đóng gói `.zip` sạch.

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & sản phẩm do TV3 sở hữu
| Đường dẫn | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/chunker.py` | **Module cắt 2 tầng** (`split_structural_units` cho `aligner.py` & `split_markdown_chunks` cho `inference.py`) + hậu xử lý | **v1: Ngày 2 / Full: Ngày 5** |
| `inference.py` | CLI suy luận **1 pha** đặt ở **thư mục gốc**, tối ưu cho RTX 3050 6GB | **v1 + benchmark: Ngày 3 / Full: Ngày 7** |
| `src/eval.py` | Khung đo `SacreBLEU` + gọi `eval_metrics.py` (TV1) + Time/Peak VRAM/RAM + xuất Rubric đoạn trích | **v1: Ngày 3 / Full: Ngày 7** |
| `scripts/download_models.py` | Tải checkpoint HF công khai thẳng vào `./models/` + check `≤ 3B` | **Ngày 7** |
| `public_test_submission.csv` | Kết quả chính thức 50 dòng ở **thư mục gốc** *(sinh sớm làm bản dự phòng)* | **Ngày 8–9** |
| `requirements.txt` & `README.md` | Khóa phiên bản thư viện (không cần `openpyxl`) & hướng dẫn tái lập chuẩn đề bài | **Ngày 10** |
| `report/part3_system_eval.md` | Phần báo cáo pipeline 1 pha, chunking, eval, benchmark hiệu năng & kịch bản biên | **Cuối Ngày 10** |
| `report/Final_Report.pdf` | Ghép 3 phần (`part1` + `part2` + `part3`) & xuất PDF | **Ngày 11** |
| `<ten_nhom>_legal_mt.zip` | Gói nộp Canvas sạch trước **`20:00 ngày 12/01/2027`** | **Ngày 12** |

### 1.2. Quan hệ phụ thuộc với TV1 & TV2
* **Làm việc không phụ thuộc (Unblocking):** Ngay Ngày 2, tải trực tiếp base model `Qwen/Qwen2.5-1.5B-Instruct` vào `./models/` để chạy thông `inference.py` v1 và **đo tốc độ token/giây thật trên RTX 3050 6GB** mà không chờ TV2 train xong.
* **Đầu ra TV3 bàn giao sớm:**
  * Cho **TV1 (Cuối Ngày 2):** `src/chunker.py` v1 (hàm tầng 1 `split_structural_units`) để TV1 import vào `src/aligner.py` ngay Ngày 3 mà không bị lệch ranh giới chunk EN–VI.
  * Cho **TV1 & TV2 (Ngày 3 — Mốc 1):** Báo cáo tốc độ thực tế (tokens/giây & thời gian ước tính cho 50 bài `public_test.csv`) trên RTX 3050 6GB để chốt backbone.
* **Đầu vào TV3 cần nhận:**
  * Từ **TV1 (Sáng Ngày 2):** `data/splits/{val_split,val_fast,public_test}.csv` + tỷ lệ `vi_tokens / en_tokens` từ EDA.
  * Từ **TV2 (Ngày 2):** `src/prompt_builder.py`.
  * Từ **TV1 (Cuối Ngày 5 & Ngày 7):** `data/glossary/legal_glossary.json`, `src/glossary.py` (2 hàm tĩnh), `src/eval_metrics.py` và `val_preds_baseline_nmt.csv`.
  * Từ **TV2 (Ngày 8):** Link HF **Public** + `config/inference_config.json`.
  * Từ **TV1 & TV2 (Cuối Ngày 10):** `report/part1_data_glossary.md` và `report/part2_modeling_ablation.md`.

### 1.3. Quy trình Git
```powershell
git checkout -b feat/tv3-inference-eval
git add inference.py src/chunker.py src/eval.py scripts/download_models.py requirements.txt README.md report/part3_system_eval.md
git commit -m "feat(tv3): ..."
git push -u origin feat/tv3-inference-eval
```

---

## 2. Giao ước API & CLI bắt buộc (Khớp 100% với TV1 & TV2)

### 2.1. Chữ ký hàm bắt buộc của `src/chunker.py` (2 tầng dùng chung cho `aligner.py` & `inference.py`)
```python
def split_structural_units(text: str) -> list[dict]:
    """
    Tầng 1 (dùng chung cho aligner.py của TV1 — KHÔNG gộp hay cắt theo ngưỡng token):
    Chỉ tách thuần theo cấu trúc công văn pháp luật Việt Nam thực tế:
    - Tách riêng phần mở đầu (Quốc hiệu – Tiêu ngữ 2 cột + Căn cứ) trước Chapter I/Chương I/Article 1/Điều 1.
    - Nhận diện điều khoản tăng đơn điệu bằng regex:
      r'(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]' sau dòng trống (\n\s*\n).
    - Fallback cho 81 bài không có Điều: Chapter/Chương → mục La Mã (I., II.) → khoản (1.) → đoạn (\n\s*\n).
    Mỗi dict trả về gồm:
      {"unit_id": int, "article_num": str | None, "text": str, "leading_sep": str, "trailing_sep": str, "is_table": bool}
    """

def split_markdown_chunks(
    text: str,
    tokenizer,
    max_chunk_tokens: int = 1024,
) -> list[dict]:
    """
    Tầng 2 (dùng cho inference.py của TV3):
    Gọi split_structural_units(text), sau đó mới gộp các đơn vị ngắn / tách nhỏ đơn vị > max_chunk_tokens
    (tách tiếp theo khoản 1., điểm a), đoạn \n\s*\n; dự phòng Private Test: giữ nguyên tử bảng Markdown |...|
    và danh sách liền mạch; nếu 1 bảng vượt ngưỡng thì chia theo nhóm dòng và lặp lại header + separator).
    Mỗi dict trả về gồm:
      {"chunk_id": int, "article_num": str | None, "text": str, "leading_sep": str, "trailing_sep": str, "is_table": bool}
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
    - Cắt lời dẫn thừa ('Dưới đây là bản dịch:', 'Here is the translation:', ...).
    - Bỏ code fence bao ngoài thừa (```markdown ... ```) và khối <think>...</think> nếu còn sót.
    - Kiểm tra & ghi warnings nếu lệch số liệu, ngày tháng/thời hạn, mã văn bản (.../NĐ-CP),
      tham chiếu chéo hoặc số cột bảng Markdown.
    """
```

### 2.2. CLI chuẩn của `inference.py` (Đề bài Mục 7 — Không sửa code khi chấm)
```powershell
python inference.py --input private.csv --model_dir ./models --output predictions.csv
```
* **Đọc CSV:** `encoding="utf-8-sig"`.
* **Ghi CSV:** `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`).
* **Kiểm tra số bản ghi:** Luôn kiểm tra bằng `len(pd.read_csv(output))`, không dùng `wc -l`.

### 2.3. CLI chuẩn của `src/eval.py`
```powershell
# Chấm tự động tổng hợp (SacreBLEU + gọi eval_metrics.py của TV1)
python src/eval.py --pred val_preds_run2.csv --ref data/splits/val_split.csv --glossary data/glossary/legal_glossary.json --output eval_run2.json

# Xuất 21 ĐOẠN TRÍCH (~1.000–2.000 ký tự/đoạn từ val_fast.csv) để 3 thành viên chấm Human Rubric
python src/eval.py --pred val_preds_run2.csv --ref data/splits/val_fast.csv --glossary data/glossary/legal_glossary.json --export_rubric_samples 21 --excerpt_chars 1500 --output rubric_sheet.csv
```

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 2 → Ngày 14)

### Ngày 2 (`02/01/2027`) — Setup Windows CUDA & Hoàn thiện `src/chunker.py` v1 (Ưu tiên cao nhất)
- [ ] Thiết lập môi trường Windows PowerShell sạch và kiểm tra RTX 3050 6GB:
  ```powershell
  $env:PYTHONUTF8 = "1"
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  ```
- [ ] Cài thư viện cần thiết (`torch` CUDA, `transformers`, `peft`, `accelerate`, `sacrebleu`, `pandas`, `psutil`, `huggingface_hub`, `tqdm` — **không cần `openpyxl`**, **không cài `vllm`/`flash-attn`** trên Windows).
- [ ] Tải tạm base model `Qwen/Qwen2.5-1.5B-Instruct` vào `./models/`.
- [ ] **Viết & bàn giao `src/chunker.py` v1 ngay cuối Ngày 2** gồm đủ 2 tầng (`split_structural_units` tách thuần cấu trúc trả `article_num` + `split_markdown_chunks` gộp/cắt theo token + `reconstruct_markdown`) để TV1 import `split_structural_units` vào `src/aligner.py` sáng Ngày 3!

### Ngày 3 (`03/01/2027`) — `inference.py` v1, Benchmark tốc độ RTX 3050 6GB & Mốc 1
- [ ] Dựng `inference.py` v1 (chạy end-to-end với base model trong `./models/` + `src/prompt_builder.py` của TV2), xử lý an toàn cột `english_markdown` / `vietnamese_markdown`.
- [ ] **Đo tốc độ thực tế trên RTX 3050 6GB** (chạy thử 5–10 bài trong `val_fast.csv` với batch size 1 và Dynamic Token-Budget Batching):
  * Ghi nhận tốc độ `tokens/giây`, **Peak VRAM** (`max_memory_allocated` & `max_memory_reserved`), và **ước tính tổng giờ chạy 50 bài `public_test.csv` (~1,4M output tokens)**.
- [ ] Dựng khung `src/eval.py` v1 (`SacreBLEU` với `intl` cho Vi, `13a` cho En + in signature).
- [ ] Họp **Mốc 1 (Cuối Ngày 3)** cùng TV1 & TV2: đối chiếu tốc độ RTX 3050 6GB + BLEU giữa `Qwen2.5-1.5B`, `Qwen3-1.7B` và `vinai-translate-v2` → **chốt backbone chính thức**.

### Ngày 4–5 (`04–05/01/2027`) — Hoàn thiện `src/chunker.py` & Hậu xử lý tất định
- [ ] Gia cố `src/chunker.py` cho mọi ca biên:
  * Giữ nguyên khoảng trắng căn cột ở khối Quốc hiệu – Tiêu ngữ; không để tiêu đề "mồ côi" nằm cuối chunk trước.
  * Giữ nguyên tử bảng Markdown `|...|` (lặp header + separator nếu bảng quá dài) và danh sách lồng nhau làm dự phòng cho Private Test.
- [ ] Hoàn thiện `postprocess_translation`: cắt lời dẫn thừa, code fence ```markdown, `<think>...</think>`; kiểm tra bảo toàn số liệu, ngày/thời hạn, ký hiệu văn bản (`.../NĐ-CP`, `.../TT-...`, `.../QH`), tham chiếu điều khoản và số cột bảng.
- [ ] Chạy unit test nhỏ (3–4 văn bản thật + 1 văn bản có bảng pipe) xác nhận tách → giả lập dịch → ghép lại không mất cấu trúc.

### Ngày 6–7 (`06–07/01/2027`) — Tối ưu `inference.py` 1 pha, Hoàn thiện `src/eval.py` & `download_models.py`
- [ ] Tối ưu `inference.py` **1 pha** cho **RTX 3050 6GB** *(không còn 2-phase `doc_memory` phức tạp)*:
  * Chuẩn hóa **Unicode NFC** cả đầu vào lẫn đầu ra.
  * Đọc `config/inference_config.json` (hỗ trợ cả kiến trúc `single_bidirectional_slm` mặc định lẫn nhánh dự phòng `dual_nmt` nạp tuần tự 2 thư mục `./models/en2vi` & `./models/vi2en` nếu Mốc 1 chọn NMT).
  * Với SLM: nạp 1 lần `torch.float16` + `attn_implementation="sdpa"` (fallback 4-bit chỉ khi VRAM trống `< 5 GB`).
  * Gom chunk → gắn Static Glossary từ `src/glossary.py` → sắp xếp theo độ dài gần nhau → **Dynamic Token-Budget Batching** (`max_batch_tokens = 2048–3072`, `logits_to_keep = 1` nếu hỗ trợ, **bắt buộc `tokenizer.padding_side = "left"`**).
  * `max_new_tokens` động: `min(cap, int(max_input_len * length_ratio) + extra_tokens)`, `do_sample = False`, `use_cache = True`.
  * Nếu gặp `torch.cuda.OutOfMemoryError`, tự giảm đôi batch size xuống tối thiểu `1` và gọi `torch.cuda.empty_cache()`.
  * In tiến độ `tqdm` và **cơ chế checkpoint tạm an toàn:**
    * **Mặc định TẮT resume** khi chạy lệnh chuẩn đề bài (chỉ kích hoạt khi người dùng truyền rõ cờ `--resume`).
    * Tên file tạm gắn theo hash của `--input` + `--output` (ví dụ `<output>.<input_hash>.tmp.jsonl`) và **tự động xóa sạch ngay sau khi ghi thành công tệp `--output`** để tuyệt đối không nạp nhầm kết quả cũ khi giảng viên chấm `private.csv`.
- [ ] Hoàn thiện `src/eval.py`:
  * Chuẩn hóa NFC trước khi chấm mọi metric.
  * Tính `SacreBLEU` (`intl` cho Vi, `13a` cho En, in kèm signature; có thể thêm `chrF++`).
  * Import & gọi `src/eval_metrics.py` của TV1 (`Terminology Correctness`, `Terminology Consistency`, `Legal Auto Accuracy`).
  * Đo **Inference Time** (giây/tài liệu), **Peak GPU VRAM** (`reset_peak_memory_stats`, `max_memory_allocated` & `max_memory_reserved` MB) và **Peak CPU RAM** (`psutil.Process().memory_info().rss` MB — **không dùng `tracemalloc`**).
  * Cờ `--export_rubric_samples 21 --excerpt_chars 1500`: tự động trích **1 đoạn đại diện ~1.000–2.000 ký tự** (2–3 điều khoản tiêu biểu chứa quyền/nghĩa vụ/ngoại lệ/số liệu) từ mỗi bài trong `val_fast.csv` ra `rubric_sheet.csv` (thang 1–5 cho 4 cột: `Obligation_Rights`, `Conditions_Exceptions`, `Terminology`, `Markdown_Preservation`).
- [ ] Viết `scripts/download_models.py` tải repo HF trong `config/inference_config.json` thẳng về `./models/` và kiểm tra `total_params <= 3_000_000_000`.
- [ ] Chấm đủ `Baseline NMT`, `Zero-shot`, `Run 1`, `Run 2` tại **Mốc 2 (Cuối Ngày 7)**.

### Ngày 8–9 (`08–09/01/2027`) — Tích hợp HF, **Sinh sớm `public_test_submission.csv`**, Test biên & Mốc Freeze
- [ ] Tải checkpoint chính thức của TV2 bằng `python scripts/download_models.py` (Ngày 8).
- [ ] Chạy **4 file mock `private.csv`** kiểm tra kịch bản biên:
  1. `mock_en_only.csv`: chỉ có `sample_id,english_markdown` → `en_prediction` rỗng.
  2. `mock_vi_only.csv`: chỉ có `sample_id,vietnamese_markdown` → `vi_prediction` rỗng.
  3. `mock_mixed_nan.csv`: cả 2 cột xen kẽ ô trống / `NaN` → dịch độc lập từng ô có nội dung.
  4. `mock_multiline_md.csv`: chứa `\n`, `,`, `"` và bảng `|...|` → đọc lại bằng `pandas.read_csv()` đúng số dòng & nguyên vẹn cấu trúc.
- [ ] **Sinh sớm `public_test_submission.csv` ngay Ngày 8–9** (coi như đã có sẵn bài nộp dự phòng an toàn):
  ```powershell
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
- [ ] Chạy kiểm định tự động `public_test_submission.csv`:
  ```powershell
  python -c "import pandas as pd; ref=pd.read_csv('data/splits/public_test.csv', encoding='utf-8-sig'); sub=pd.read_csv('public_test_submission.csv', encoding='utf-8'); assert list(sub.columns)==['sample_id','vi_prediction','en_prediction']; assert len(sub)==50; assert (sub['sample_id'].values==ref['sample_id'].values).all(); assert sub['vi_prediction'].notna().all() and sub['en_prediction'].notna().all(); print('SUBMISSION VALID 100%!')"
  ```
- [ ] Xuất `rubric_sheet.csv` (14–21 đoạn trích 1–2k ký tự), cùng TV1 & TV2 chấm độc lập rồi tổng hợp điểm trung bình.
- [ ] **Mốc Freeze (Cuối Ngày 9):** Đóng băng toàn bộ code, prompt, checkpoint, `requirements.txt` và `public_test_submission.csv`.

### Ngày 10–12 (`10–12/01/2027`) — `README.md`, `Final_Report.pdf` & Đóng gói `.zip`
- [ ] Hoàn thiện `requirements.txt` (khóa phiên bản cụ thể đã test — không cần `openpyxl`) và `README.md` (cài đặt, phiên bản thư viện, link HF Public, cấu hình từng chiều, lệnh tải model & lệnh chạy `inference.py`, ghi chú về dữ liệu tăng cường).
- [ ] Viết `report/part3_system_eval.md` (cuối Ngày 10) → ghép với `part1` & `part2` → xuất **`report/Final_Report.pdf`** (Ngày 11, kiểm tra font tiếng Việt & bảng).
- [ ] Đóng gói **`.zip` sạch** theo Mục 5, gửi TV2 chạy **Clean-Machine Test** (Ngày 11–12), xác nhận pass 100% và nộp lên Canvas **trước `20:00 ngày 12/01/2027`** *(đệm 4 giờ trước hạn `23:59`)*.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung (Ngày 13) và chuẩn bị kỹ phần vấn đáp trọng tâm TV3 (Mục 6).

---

## 4. Dàn ý `report/part3_system_eval.md`

1. **Kiến trúc pipeline suy luận 1 pha end-to-end:** Sơ đồ luồng `CSV (utf-8-sig)` → `NFC` → `Chunker` → `Static Glossary` → `Prompt Builder` → `FP16 SDPA (Left-padding Token-Budget Batched)` → `Post-processor` → `Reconstruct` → `CSV (utf-8)`.
2. **Thuật toán Chunking dùng chung & Hậu xử lý:** Xử lý công văn pháp luật thực tế (Quốc hiệu 2 cột, ngắt dòng cứng, `**Điều X.**`, fallback), bảo toàn bảng dự phòng và hậu kiểm số liệu/ký hiệu/tham chiếu.
3. **Phương pháp đánh giá đủ 5 tiêu chí:** SacreBLEU signature/tokenizer, tích hợp `eval_metrics.py`, thiết kế **Human Rubric trên đoạn trích 1–2k ký tự** (7 lĩnh vực), cách đo Peak VRAM & Peak CPU RAM (`psutil` RSS).
4. **Bảng kết quả tổng hợp & Benchmark hiệu năng trên RTX 3050 6GB:**
   * Bảng 1: `Baseline NMT` vs `Zero-shot SLM` vs `Run 1` vs `Run 2 (Final)` trên cả 2 chiều.
   * Bảng 2: Điểm trung bình **Human Rubric** theo 7 lĩnh vực & 4 tiêu chí.
   * Bảng 3: Benchmark tốc độ & bộ nhớ trên RTX 3050 6GB (`batch_size=1` vs Dynamic Token-Budget Batching: giây/tài liệu, tổng thời gian 50 bài `public_test.csv`, Peak VRAM Allocated/Reserved, Peak CPU RAM RSS).
5. **Kiểm thử 4 kịch bản biên `private.csv`, Hạn chế & Hướng phát triển** (gợi ý hướng phát triển: Dynamic Per-Document Glossary, chạy full epoch khi có GPU mạnh hơn).

---

## 5. Quy cách đóng gói `.zip` sạch & Lệnh kiểm tra trên PowerShell

### Danh sách BẮT BUỘC có trong `.zip`
* Thư mục gốc: `inference.py`, `public_test_submission.csv`, `README.md`, `requirements.txt`
* `config/inference_config.json`, `scripts/download_models.py`
* `src/` (`split_data.py`, `chunker.py`, `aligner.py`, `glossary.py`, `prompt_builder.py`, `train_qlora.py`, `eval_metrics.py`, `eval.py`)
* `notebooks/` (`eda_and_align.ipynb`, `baseline_nmt.ipynb`, `train_bidirectional.ipynb`)
* `data/splits/public_test.csv` (~5.6 MB cho Clean-Machine Test), `data/glossary/legal_glossary.json`, `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md`
* `report/Final_Report.pdf`

### Danh sách LOẠI TRỪ khỏi `.zip`
* `./models/` *(đã đăng công khai trên Hugging Face)*, `.venv/`, `.git/`, `__pycache__/`, `.ipynb_checkpoints/`, file mock/temp/cache.

### Lệnh tạo & kiểm tra file `.zip` (Windows PowerShell)
```powershell
$stage = "..\submit_staging"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Path $stage | Out-Null

Copy-Item inference.py, public_test_submission.csv, README.md, requirements.txt $stage
Copy-Item -Recurse config, scripts, src, notebooks $stage
New-Item -ItemType Directory -Path "$stage\data\splits" | Out-Null
Copy-Item data\splits\public_test.csv "$stage\data\splits"
Copy-Item -Recurse data\glossary, data\augmented $stage\data
New-Item -ItemType Directory -Path "$stage\report" | Out-Null
Copy-Item report\Final_Report.pdf $stage\report

Get-ChildItem -Path $stage -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Compress-Archive -Path "$stage\*" -DestinationPath "..\legal_mt_submission.zip" -Force
Get-Item "..\legal_mt_submission.zip" | Select-Object Name, Length
```

---

## 6. Bẫy kỹ thuật thường gặp & Ngân hàng câu hỏi vấn đáp (TV3)

### Bẫy kỹ thuật Windows & PyTorch
* **Lỗi encoding `UnicodeDecodeError: 'charmap'`:** Luôn truyền `encoding="utf-8-sig"` / `encoding="utf-8"` tường minh và bật `$env:PYTHONUTF8 = "1"`.
* **Dùng `padding_side="right"` khi batch generate Causal LM:** Phải đặt `tokenizer.padding_side = "left"`.
* **Dùng `tracemalloc` đo Peak RAM PyTorch:** Bỏ sót bộ nhớ C++/libtorch → phải đo **`psutil.Process().memory_info().rss`**.
* **Đếm dòng CSV bằng `wc -l`:** Luôn kiểm tra bằng `pandas.read_csv()`.
* **Quên `torch.cuda.reset_peak_memory_stats()`** trước mỗi lượt benchmark.
* **Sót file checkpoint tạm trong `inference.py`:** Tuyệt đối không auto-resume từ đường dẫn cố định; mặc định tắt `--resume`, gắn hash `--input`/`--output` cho tên file tạm và xóa sạch ngay sau khi xuất `--output`.

### Checklist DoD (TV3)
- [ ] `src/chunker.py` v1 (2 tầng: `split_structural_units` & `split_markdown_chunks`) bàn giao TV1 ngay Ngày 2; bản full pass unit test cấu trúc.
- [ ] `inference.py` chạy đúng lệnh đề bài không sửa code, mặc định tắt `--resume` & tự xóa file tạm, pass 4 file mock `private.csv`, đã đo tốc độ & Peak VRAM/RAM thật trên RTX 3050 6GB.
- [ ] `src/eval.py` tích hợp `src/eval_metrics.py` (TV1) và xuất `rubric_sheet.csv` dạng **đoạn trích 1–2k ký tự**.
- [ ] `public_test_submission.csv` hoàn thành sớm Ngày 8–9 và pass script kiểm định 100%.
- [ ] `README.md`, `requirements.txt`, `report/Final_Report.pdf` đầy đủ, không lỗi font tiếng Việt.
- [ ] Tệp `.zip` sạch, TV2 đã pass Clean-Machine Test, nộp trước `20:00` ngày `12/01/2027`.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV3)
1. **Hệ thống tách và ghép lại công văn pháp luật dài (Quốc hiệu 2 cột, ngắt dòng cứng, `**Điều X.**`) như thế nào để không vỡ cấu trúc?**
2. **Tại sao nhóm dùng suy luận 1 pha với Glossary tĩnh thay vì suy luận 2 pha trích Glossary động?** *(Tránh regex mong manh trên đầu ra LLM, giảm độ phức tạp & độ trễ, vẫn giữ nhất quán thuật ngữ lõi trên mọi chunk.)*
3. **Tại sao phải dùng `left-padding`, `Dynamic Token-Budget Batching` và `max_new_tokens` động trên RTX 3050 6GB?**
4. **Vì sao Human Rubric chấm trên đoạn trích 1–2k ký tự thay vì toàn văn bản?** *(Trung vị mỗi văn bản ~29k ký tự; đọc 21 văn bản nguyên vẹn × 3 người bất khả thi; đoạn trích 2–3 điều khoản tiêu biểu đủ đánh giá chính xác quyền, nghĩa vụ, ngoại lệ và thuật ngữ.)*
5. **Vì sao đo Peak RAM bằng `psutil` RSS thay vì `tracemalloc`?**
6. **Chương trình `inference.py` xử lý thế nào khi `private.csv` thiếu cột, có ô `NaN` hoặc chứa dấu `,`, `"` và `\n`?**
