# Playbook Thực Chiến — Thành Viên 2 (TV2): Benchmark SLM, Huấn Luyện QLoRA (2 Run Lõi), Merge FP16 & Checkpoint HF (v3.2)

> **Tài liệu liên kết:** [Phan_cong_chung.md](Phan_cong_chung.md)
> **Backbone mặc định:** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số, chắc chắn `≤ 3.00B`).
> **Vòng benchmark chốt mô hình (Ngày 2–3):** So sánh thực tế cả **SacreBLEU lẫn tốc độ trên RTX 4050 6GB** giữa `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-1.7B` (~**1.7B theo model card**, lưu ý `sum(p.numel())` thực tế có thể ~2.0B do embedding chưa tie; vẫn `≤ 3.00B`, xác nhận bằng `assert`; bắt buộc `enable_thinking=False`) và phương án dự phòng Encoder-Decoder `vinai/vinai-translate-en2vi-v2` / `vi2en-v2` (~611M/chiều, `mBART-large-50`, do TV1 chạy) trước khi khóa backbone tại **Mốc 1 (Cuối Ngày 3)**. **Loại `Qwen2.5-3B-Instruct` (~3.09B) và cắt bỏ `Gemma-2-2B-it`.**
> **Tài nguyên GPU:** **Kaggle #1 & Kaggle #2** (mỗi tài khoản ~30h GPU T4×2/P100 mỗi tuần — chỉ hỗ trợ **`fp16` gốc, KHÔNG bật `bf16`**, ổ đĩa `/kaggle/working` ~20 GB).

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & tài nguyên do TV2 sở hữu
| Đường dẫn / Tài nguyên | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/prompt_builder.py` | **Nguồn sự thật duy nhất** cho Prompt (train & inference dùng chung) | **Ngày 2** |
| Benchmark 10 bài + `val_preds_zeroshot.csv` | So sánh `Qwen` vs NMT (Ngày 3) & Baseline SLM Zero-shot trên `val_split.csv` | **Ngày 3** |
| `src/train_qlora.py` | Pipeline QLoRA nhận config CLI (hỗ trợ subsampling, **1 epoch/Run**) | **Ngày 4** |
| `notebooks/train_bidirectional.ipynb` | Notebook Kaggle gọi `src/train_qlora.py` | **Ngày 4** |
| `val_preds_run1.csv`, `val_preds_run2.csv` + `val_fast_run2_noglossary.csv` | Dự đoán cho **2 Run lõi** trên `val_split.csv` + phép đối chiếu **Run 2 tắt vs bật Glossary** trên `val_fast.csv` | **Ngày 5 / Ngày 7** |
| Repo **Hugging Face Public** | Checkpoint đã merge FP16 (`≤ 3.00B` tham số) + Model Card | **Ngày 8** |
| `config/inference_config.json` | Cấu hình suy luận tối ưu riêng từng chiều (`en2vi`, `vi2en`) | **Ngày 8** |
| `report/part2_modeling_ablation.md` | Phần báo cáo chọn model, QLoRA, Ablation 2 Run & lỗi định tính | **Cuối Ngày 10** |
| Biên bản **Clean-Machine Test** | Giải nén `.zip` cuối → cài `requirements.txt` → tải HF → chạy CLI | **Ngày 11–12** |

### 1.2. Quan hệ phụ thuộc với TV1 & TV3
* **Đầu vào TV2 cần nhận:**
  * Từ **TV1 (Sáng Ngày 2):** `data/splits/{train_split,val_split,val_fast}.csv` *(đã khử 18 cặp trùng nội dung → ~752 train / ~84 val)* + số liệu phân bố token thật từ EDA.
  * Từ **TV1 & TV3 (Cuối Ngày 3 — Mốc 1):** Kết quả benchmark `vinai-translate-v2` (TV1) + tốc độ token/giây trên RTX 4050 6GB (TV3) để chốt backbone; **`data/splits/train_aligned_base.csv`** (7 cột y hệt `aug_bidirectional.csv`) để chạy **Run 1**.
  * Từ **TV1 (Cuối Ngày 5):** `data/glossary/legal_glossary.json`, `src/glossary.py` (2 hàm tĩnh), `data/augmented/aug_bidirectional.csv` cho **Run 2**.
  * Từ **TV3 (Ngày 6–7):** `src/eval.py` (đã ghép `eval_metrics.py` của TV1) để chấm toàn diện Run 1 & Run 2.
* **Đầu ra TV2 bàn giao:**
  * Cho **TV3 (Ngày 2):** `src/prompt_builder.py` để TV3 gắn vào `inference.py` v1 và đo tốc độ local.
  * Cho **TV3 (Ngày 8):** Link Hugging Face **Public** + `config/inference_config.json` để TV3 **sinh sớm `public_test_submission.csv` ngay Ngày 8–9**.
  * Cho **TV3 (Cuối Ngày 10):** `report/part2_modeling_ablation.md`.

### 1.3. Quy trình Git
```powershell
git checkout -b feat/tv2-train-ablation
git add src/prompt_builder.py src/train_qlora.py notebooks/train_bidirectional.ipynb config/inference_config.json report/part2_modeling_ablation.md
git commit -m "feat(tv2): ..."
git push -u origin feat/tv2-train-ablation
```
> [!TIP]
> **Không commit** file checkpoint `.safetensors` / LoRA adapter nặng lên Git. Chỉ đẩy checkpoint cuối đã merge lên **Hugging Face Public** và lưu repo ID vào `config/inference_config.json`.

---

## 2. Giao ước API & Config bắt buộc (Khớp 100% với TV1 & TV3)

### 2.1. Chữ ký hàm bắt buộc của `src/prompt_builder.py`
```python
def build_messages(
    source_text: str,
    direction: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """
    Trả về list messages chuẩn [{"role": "system", "content": ...}, {"role": "user", "content": ...}].
    direction: 'en2vi' hoặc 'vi2en'.
    - Ghép glossary_pairs (từ Static Glossary legal_glossary.json) nếu có.
    - Nhắc rõ quy tắc: giữ nguyên bố cục/Markdown, số liệu, ngày/thời hạn, ký hiệu văn bản,
      tham chiếu chéo, quyền/nghĩa vụ/ngoại lệ; CHỈ trả về bản dịch, không thêm lời dẫn/giải thích.
    """

def build_training_example(
    source_text: str,
    target_text: str,
    direction: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Gọi build_messages(...) rồi nối thêm {"role": "assistant", "content": target_text}."""

def format_prompt(
    tokenizer,
    messages: list[dict],
    add_generation_prompt: bool = True,
) -> str:
    """
    Gọi tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=add_generation_prompt).
    Nếu phát hiện model họ Qwen3 (hỗ trợ enable_thinking), bắt buộc truyền enable_thinking=False.
    """
```

### 2.2. Schema `config/inference_config.json` (tối ưu cho RTX 4050 6GB VRAM)
```json
{
  "architecture": "single_bidirectional_slm",
  "model_repo_id": "<hf_username>/qwen2.5-1.5b-legal-en-vi-mt",
  "base_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
  "dtype": "float16",
  "attn_implementation": "sdpa",
  "en2vi": {
    "max_chunk_tokens": 1024,
    "length_ratio": 1.6,
    "extra_tokens": 64,
    "max_new_tokens_cap": 1800,
    "do_sample": false,
    "repetition_penalty": 1.0,
    "repetition_retry_penalty": 1.1,
    "max_batch_tokens": 2560,
    "max_batch_size": 16,
    "fallback_batch_size": 1,
    "logits_to_keep": 1,
    "max_glossary_items": 15
  },
  "vi2en": {
    "max_chunk_tokens": 1024,
    "length_ratio": 1.4,
    "extra_tokens": 64,
    "max_new_tokens_cap": 1600,
    "do_sample": false,
    "repetition_penalty": 1.0,
    "repetition_retry_penalty": 1.1,
    "max_batch_tokens": 2560,
    "max_batch_size": 16,
    "fallback_batch_size": 1,
    "logits_to_keep": 1,
    "max_glossary_items": 15
  }
}
```
*(Nếu Mốc 1 kích hoạt nhánh dự phòng Encoder-Decoder `vinai-translate-v2`, đổi `"architecture": "dual_nmt"`, ghi rõ `en2vi.model_subdir` / `vi2en.model_subdir`, và chuyển sang fine-tune Seq2Seq trên cặp đoạn ngắn `≤ 256` tokens, không dùng `prompt_builder.py` kiểu Causal LM.)*

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 2 → Ngày 14)

### Ngày 2 (`02/01/2027`) — Khởi tạo Prompt Contract & Kiểm tra trần `≤ 3.00B`
- [ ] Khởi tạo nhánh `feat/tv2-train-ablation`, viết `src/prompt_builder.py` đúng 3 hàm contract (tinh gọn để không ngốn context window; không còn tham số `doc_memory`).
- [ ] Kiểm tra tham số mô hình gốc bằng code:
  ```python
  from transformers import AutoModelForCausalLM
  import torch

  for model_id in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B"]:
      model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cpu")
      n_params = sum(p.numel() for p in model.parameters())
      print(model_id, f"Total params: {n_params:,}")
      assert n_params <= 3_000_000_000, "Vượt trần 3B!"
  ```
- [ ] Push `src/prompt_builder.py` ngay trong Ngày 2 để TV3 ghép vào `inference.py` v1 và đo tốc độ local.

### Ngày 3 (`03/01/2027`) — Benchmark 10 bài, Baseline Zero-shot & Mốc 1 (Chốt Backbone)
- [ ] Nhận `data/splits/val_fast.csv` & `val_split.csv` từ TV1, `src/chunker.py` v1 từ TV3.
- [ ] Chạy **benchmark nhanh trên 10 bài đầu của `val_fast.csv`** cho `Qwen/Qwen2.5-1.5B-Instruct` và `Qwen/Qwen3-1.7B` (`enable_thinking=False`) trên Kaggle #2.
- [ ] Họp **Mốc 1 (Cuối Ngày 3)** cùng TV1 & TV3, đối chiếu bảng 3 ứng viên (`Qwen2.5-1.5B` vs `Qwen3-1.7B` vs `vinai-translate-v2`) trên **SacreBLEU + tốc độ suy luận ước tính cho 50 bài `public_test.csv` trên RTX 4050 6GB** → **khóa chính thức backbone**.
- [ ] Chạy **Baseline SLM Zero-shot** trên full `val_split.csv` (dùng Kaggle `T4×2`: `CUDA_VISIBLE_DEVICES=0` dịch `en2vi`, `1` dịch `vi2en`), xuất `val_preds_zeroshot.csv`.

### Ngày 4–5 (`04–05/01/2027`) — Xây dựng `src/train_qlora.py` & Chạy Run 1 (`LoRA Base`)
- [ ] Nhận **`data/splits/train_aligned_base.csv`** từ TV1 (đúng schema 7 cột `aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text`, đã subsampling phân tầng ~3.000–6.000 cặp/chiều ≈ 6–12M tokens/epoch) → viết **1 hàm loader duy nhất** trong `src/train_qlora.py` dùng chung cho cả Run 1 và Run 2.
- [ ] Viết `src/train_qlora.py` nhận tham số dòng lệnh (`--data_path`, `--output_dir`, `--use_glossary`, `--glossary_dropout`, `--max_samples`, `--lora_r`, `--lr`, `--epochs`, `--max_seq_len`, `--seed`) và gói gọi gọn trong `notebooks/train_bidirectional.ipynb`:
  * **Cấu hình QLoRA cho Kaggle T4×2 / P100:**
    ```python
    BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # BẮT BUỘC float16 trên T4/P100!
    )
    ```
  * **TrainingArguments thực tế:**
    * `fp16=True`, **`bf16=False`**, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`.
    * **`num_train_epochs=1`** (mỗi Run chạy gọn **3–5 giờ** trong 1 session Kaggle, vừa đủ quỹ 30h/tuần và tránh timeout 12h).
    * `save_strategy="steps"`, `save_steps=200`, **`save_total_limit=2`** (chống tràn ổ đĩa 20 GB và mất tiến độ nếu ngắt giữa chừng).
    * `learning_rate=2e-4`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`.
    * **`max_seq_len=3072` và `filter drop` mẫu vượt trần** (tuyệt đối không `truncation=True` làm cắt mất đuôi bản dịch đích & `EOS`).
  * **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
  * **Completion-Only Loss Masking:** Gán `labels = -100` cho toàn bộ token `system` + `user` prompt (kể cả Glossary), chỉ tính loss trên token bản dịch `assistant` + `EOS`.
  * **Kiểm tra an toàn trước khi chạy thật:** Chạy smoke test `max_steps=10` để xác nhận VRAM, tốc độ it/s và tổng thời gian dự kiến của 1 epoch.
- [ ] Chạy **Run 1 (`LoRA Base` — 1 epoch)** trên Kaggle #2. Sinh dự đoán trên `val_fast.csv` (kiểm tra nhanh) và full `val_split.csv` (song song 2 GPU Kaggle `T4×2`) → `val_preds_run1.csv`.

### Ngày 6–7 (`06–07/01/2027`) — Chạy Run 2 (`LoRA + Glossary & Window Aug`) & Mốc 2
- [ ] Nhận từ TV1: `data/augmented/aug_bidirectional.csv`, `data/glossary/legal_glossary.json`, `src/glossary.py` (2 hàm tĩnh).
- [ ] Xác nhận ngân sách token của `aug_bidirectional.csv` (~8–14M tokens) và zero-leakage trước khi train.
- [ ] Chạy **Run 2 (`LoRA + Glossary & Window Aug` — 1 epoch)** trên Kaggle #1 (giữ nguyên `r=16`, `lr=2e-4` như Run 1 để so sánh Ablation công bằng):
  * **Chỉ nạp `data/augmented/aug_bidirectional.csv`** *(tập cha đã chứa `clause`/`section` + `doc` + `window`, không nối trùng với `train_aligned_base.csv`)*.
  * Gọi `match_glossary_for_chunk(...)` từ `src/glossary.py` khi tạo prompt huấn luyện.
  * Áp dụng **15–20% glossary dropout** (ngẫu nhiên bỏ trống Glossary ở một phần mẫu để mô hình không bị phụ thuộc cứng khi chunk không khớp từ điển).
- [ ] Sinh `val_preds_run2.csv` trên full `val_split.csv` (Kaggle `T4×2`).
- [ ] **Hóa giải câu hỏi "biến nhiễu" (0 phút train thêm):** Dùng chính checkpoint **Run 2** (đã train kèm 15–20% glossary dropout) chạy suy luận đối chiếu trên **`data/splits/val_fast.csv` (21 bài, ~20–30 phút trên `T4×2`)** ở 2 chế độ:
  1. `Run 2 (infer WITHOUT glossary)` → lưu `val_fast_run2_noglossary.csv`
  2. `Run 2 (infer WITH glossary)` → tách riêng 21 bài tương ứng từ `val_preds_run2.csv`
  để chứng minh rõ đóng góp riêng của **Static Glossary** vs **Augmentation + Training** trong báo cáo & vấn đáp.
- [ ] Phối hợp TV3 chạy `src/eval.py` và chốt **Mốc 2 (Cuối Ngày 7)** chọn mô hình thắng cuộc dựa trên tổng hòa 5 tiêu chí.

### Ngày 8–9 (`08–09/01/2027`) — Merge FP16, Đăng Hugging Face Public & Mốc Freeze
> [!CAUTION]
> **Tuyệt đối không merge LoRA lên base model 4-bit!** Nạp lại **base model ở `torch.float16`**, merge xong mới lưu `safetensors` + tokenizer.

- [ ] Thực hiện merge chuẩn trong **Ngày 8** (để TV3 kịp sinh sớm `public_test_submission.csv` ngay Ngày 8–9):
  ```python
  import torch
  from transformers import AutoModelForCausalLM, AutoTokenizer
  from peft import PeftModel

  BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
  ADAPTER_DIR = "/kaggle/working/best_lora_adapter"
  MERGED_DIR = "/kaggle/working/merged_fp16"

  tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
  base_model = AutoModelForCausalLM.from_pretrained(
      BASE_ID, torch_dtype=torch.float16, device_map="cpu"
  )
  model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
  model = model.merge_and_unload()

  n_params = sum(p.numel() for p in model.parameters())
  assert n_params <= 3_000_000_000, f"Quá 3B: {n_params}"

  model.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="2GB")
  tokenizer.save_pretrained(MERGED_DIR)
  print("Merged OK! Params:", f"{n_params:,}")
  ```
- [ ] **Smoke test ngay sau merge:** Nạp lại từ `MERGED_DIR` ở FP16, dịch thử 1 đoạn Anh→Việt và 1 đoạn Việt→Anh có điều khoản ngoại lệ & số liệu.
- [ ] Đẩy lên **Hugging Face ở chế độ Public**:
  * **Upload kèm `inference_config.json` lên gốc repo HF** để `download_models.py` tải thẳng vào `./models/inference_config.json` (giúp `inference.py` chạy độc lập chỉ với `--model_dir ./models`).
  * Model Card ghi rõ base model, số tham số chính xác, LoRA config, subsampling/data, **cấu hình & cách dùng riêng cho từng chiều `en2vi` và `vi2en`**.
  * Kiểm tra repo mở được bằng trình duyệt ẩn danh chưa đăng nhập.
- [ ] Cập nhật `config/inference_config.json` với `model_repo_id` chính thức và bàn giao TV3 ngay trong Ngày 8.
- [ ] Đồng chấm mù **Human Rubric** (14 đoạn trích × 2 hệ thống Baseline vs Final từ `val_fast.csv`, Ngày 8–9) và chốt **Mốc Freeze (Cuối Ngày 9)**.

### Ngày 10–12 (`10–12/01/2027`) — Viết báo cáo Phần 2 & Clean-Machine Test
- [ ] Viết hoàn chỉnh `report/part2_modeling_ablation.md` (dàn ý Mục 4) gửi TV3 ghép PDF **trước cuối Ngày 10**.
- [ ] **Kiểm thử độc lập trên máy sạch (Ngày 11–12):** Giải nén đúng tệp `.zip` cuối của TV3 sang thư mục mới → tạo venv sạch → cài `requirements.txt` → chạy `python scripts/download_models.py` → chạy kiểm thử `inference.py` trên mẫu con & kiểm tra lệnh chính thức đề bài không sửa mã nguồn.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung (Ngày 13) và ôn kỹ ngân hàng câu hỏi trọng tâm TV2 (Mục 6).

---

## 4. Dàn ý `report/part2_modeling_ablation.md`

1. **Benchmark chọn mô hình & Kiến trúc:** Bảng so sánh ngày 2–3 (`Qwen2.5-1.5B-Instruct` vs `Qwen3-1.7B` vs `vinai-translate-v2` trên 10 bài `val_fast`: BLEU + giây/tài liệu + VRAM); lý do loại `Qwen2.5-3B` (3.09B).
2. **Thiết kế Prompt thống nhất (`src/prompt_builder.py`):** Cấu trúc system/user prompt, cách chèn Static Glossary và cơ chế dùng chung train–inference.
3. **Thiết lập huấn luyện QLoRA trên Kaggle:** 4-bit NF4, `fp16=True`, completion-only loss masking, `max_seq_len=3072` (filter-drop), lý do chọn **subsampling phân tầng + 1 epoch/Run**, glossary dropout 15–20%, thời gian train thực tế.
4. **Bảng thực nghiệm Ablation trên `val_split.csv`:**
   | Cấu hình | SacreBLEU (En→Vi) | SacreBLEU (Vi→En) | Term Correctness | Term Consistency | Legal Acc (Auto) | Ghi chú |
   | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
   | Baseline NMT (`vinai-translate`) | ... | ... | ... | ... | ... | Encoder-Decoder (TV1) |
   | Zero-shot SLM | ... | ... | ... | ... | ... | Base chưa train |
   | Run 1 (`LoRA Base`) | ... | ... | ... | ... | ... | `train_aligned_base.csv`, 1 ep |
   | Run 2 (`+ Glossary & Window Aug`) | ... | ... | ... | ... | ... | Final HF Checkpoint, 1 ep |
   | *Đối chiếu trên `val_fast` (21 bài):* Run 2 tắt vs bật Glossary | ... | ... | ... | ... | ... | Tách bạch tác động riêng của Glossary |
5. **Phân tích định tính trước/sau Ablation:** 3–5 ví dụ rõ nét (modals/ngoại lệ/thuật ngữ từ Zero-shot → Run 1 → Run 2).
6. **Quy trình merge FP16 & kiểm định checkpoint Hugging Face:** Xác nhận số tham số `≤ 3B`, smoke test và kết quả Clean-Machine Test.

---

## 5. Bẫy kỹ thuật thường gặp & Cách xử lý (TV2)

* **Quá tải GPU Kaggle vì train full 40–50M tokens × nhiều epoch:** Luôn tính trước tổng số steps từ số lượng mẫu subsampled và chạy test `max_steps=10` để nhân ra tổng giờ trước khi chạy thật.
* **Tràn ổ đĩa 20 GB Kaggle `/kaggle/working`:** Đặt `save_total_limit=2`; không lưu nhiều bản merged FP16 (~3 GB/bản) cùng lúc.
* **Bật nhầm `bf16=True`:** GPU T4/P100 không hỗ trợ gốc `bf16` → bắt buộc `fp16=True, bf16=False`.
* **Quên lưu tokenizer khi merge:** Luôn gọi `tokenizer.save_pretrained(MERGED_DIR)` cùng `model.save_pretrained(...)`.
* **Repo HF để Private:** Bắt buộc kiểm tra bằng trình duyệt ẩn danh chưa đăng nhập.
* **Nếu dùng `Qwen3-1.7B`:** Bắt buộc `enable_thinking=False` trong `format_prompt`.

---

## 6. Checklist hoàn thành (DoD — TV2) & Ngân hàng câu hỏi vấn đáp

### Checklist DoD
- [ ] `src/prompt_builder.py` dùng chung train & inference (3 hàm, không hardcode prompt nơi khác).
- [ ] Có kết quả benchmark chọn mô hình (Ngày 3), đủ `Zero-shot`, `Run 1`, `Run 2` trên `val_split.csv` và phép đối chiếu `Run 2` tắt vs bật Glossary trên `val_fast.csv`.
- [ ] Merge LoRA trên **base model FP16**, `assert total_params <= 3_000_000_000` pass.
- [ ] Repo Hugging Face **Public** (đã kiểm tra ẩn danh), có **`inference_config.json` ở gốc repo**, Model Card ghi rõ cấu hình/cách dùng từng chiều, và bản sao `config/inference_config.json` trong repo code.
- [ ] Hoàn tất chấm mù Human Rubric (14 đoạn × 2 hệ thống), `report/part2_modeling_ablation.md` và Clean-Machine Test trên `.zip` cuối.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV2)
1. **Tại sao nhóm benchmark cả LLM (`Qwen`) lẫn Encoder-Decoder (`vinai-translate-v2`) trước khi chốt mô hình?** *(Do văn bản pháp luật rất dài — ~1,4M output tokens trên public test — nên cần cân bằng cả chất lượng dịch lẫn tiêu chí Inference Time trên GPU 6 GB.)*
2. **Tại sao chọn thiết kế 1 mô hình 2 chiều `1.54B` và loại `Qwen2.5-3B`?** *(`Qwen2.5-3B` thực tế ~3.09B > 3.00B; 1.54B ở FP16 chỉ ~3.1 GB VRAM, học chéo hai chiều và nạp 1 lần duy nhất.)*
3. **Completion-only loss masking là gì và vì sao không được bật `truncation` khi train?** *(Gán `-100` cho prompt để chỉ học sinh bản dịch; `truncation` cắt mất đuôi bản dịch đích & `EOS` khiến mô hình sinh lặp vô hạn.)*
4. **Vì sao không merge adapter trực tiếp lên mô hình 4-bit NF4?**
5. **Tại sao dùng subsampling phân tầng + 1 epoch/Run và `glossary dropout` ở Run 2?**
6. **Làm sao biết mức tăng ở Run 2 là do Augmentation (`window`/`doc`) hay do Static Glossary?** *(Dẫn trực tiếp kết quả đối chiếu cùng checkpoint Run 2 khi suy luận tắt vs bật Glossary trên `val_fast.csv` — không tốn thêm GPU train mà vẫn tách bạch được hai yếu tố.)*
