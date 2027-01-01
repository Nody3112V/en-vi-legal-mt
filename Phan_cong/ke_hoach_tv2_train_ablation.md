# Playbook Thực Chiến — Thành Viên 2 (TV2): Huấn Luyện QLoRA 2 Chiều, Ablation & Checkpoint Hugging Face

> **Tài liệu liên kết:** [Phan_cong_chung.md](Phan_cong_chung.md)
> **Mô hình chính mặc định:** `Qwen/Qwen2.5-1.5B-Instruct` (~**1.54B** tham số, chắc chắn `≤ 3.00B`, ổn định trên Kaggle/Transformers, không có chế độ thinking).
> **Thử nghiệm đối chiếu tùy chọn (nếu dư giờ GPU sau Ngày 7):** `Qwen/Qwen3-1.7B` (~1.72B — **bắt buộc `enable_thinking=False`**) hoặc `google/gemma-2-2b-it` (~2.61B). **Loại `Qwen2.5-3B-Instruct` (~3.09B).**
> **Tài nguyên GPU:** **Kaggle #2** (từ Ngày 1) + nhận thêm **Kaggle #1** từ TV1 (từ Ngày 5) để chạy song song Ablation. *(Lưu ý: GPU Kaggle T4×2 / P100 chỉ hỗ trợ `fp16` gốc, **không bật `bf16`**, ổ đĩa `/kaggle/working` ~20 GB).*

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & tài nguyên do TV2 sở hữu
| Đường dẫn / Tài nguyên | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/prompt_builder.py` | **Nguồn sự thật duy nhất** cho Prompt (train & inference dùng chung) | **Cuối Ngày 2** |
| `val_preds_zeroshot.csv` | Dự đoán Baseline SLM Zero-shot trên `val_split.csv` | **Cuối Ngày 2** |
| `src/train_qlora.py` | Pipeline huấn luyện QLoRA nhận config CLI/YAML (không copy code) | **Cuối Ngày 3** |
| `notebooks/train_bidirectional.ipynb` | Notebook Kaggle gọi `src/train_qlora.py` | **Cuối Ngày 4** |
| `val_preds_run1.csv`, `run2`, `run3` | Dự đoán trên `val_split.csv` cho từng vòng Ablation | **Ngày 4 / 6 / 8** |
| Repo **Hugging Face Public** | Checkpoint 2 chiều đã merge FP16 (`≤ 3.00B` tham số) + Model Card | **Cuối Ngày 9** |
| `config/inference_config.json` | Cấu hình suy luận tối ưu riêng từng chiều (`en2vi`, `vi2en`) | **Cuối Ngày 9** |
| `report/part2_modeling_ablation.md` | Phần báo cáo kiến trúc, QLoRA, Ablation & lỗi định tính | **Cuối Ngày 10** |
| Biên bản kiểm thử sạch | Clone/giải nén `.zip` → cài `requirements.txt` → tải HF → chạy CLI | **Ngày 11–12** |

### 1.2. Quan hệ phụ thuộc với TV1 & TV3
* **Đầu vào TV2 cần nhận:**
  * Từ **TV1 (Cuối Ngày 1):** `data/splits/{train_split,val_split,val_fast}.csv`.
  * Từ **TV1 (Cuối Ngày 4):** `data/glossary/legal_glossary.json`, `src/glossary.py`, `data/augmented/aug_bidirectional.csv` và quyền dùng **Kaggle #1**.
  * Từ **TV3 (Cuối Ngày 4–6):** `src/eval.py` để tự chấm các Run ngay khi train xong.
* **Đầu ra TV2 bàn giao:**
  * Cho **TV3 (Cuối Ngày 2):** `src/prompt_builder.py` (v1) + `val_preds_zeroshot.csv`.
  * Cho **TV3 (Cuối Ngày 9 — Mốc Freeze):** Link Hugging Face **Public** + `config/inference_config.json` + bảng log siêu tham số/loss từng Run.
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
    doc_memory: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """
    Trả về list messages chuẩn [{"role": "system", "content": ...}, {"role": "user", "content": ...}].
    direction: 'en2vi' hoặc 'vi2en'.
    - Ghép glossary_pairs (thuật ngữ tĩnh/modals) và doc_memory (cặp (src, tgt) thu được sau Pha 1 của suy luận 2 pha trong inference.py) nếu có.
    - Nhắc rõ quy tắc: giữ nguyên Markdown, số liệu, ngày/thời hạn, ký hiệu văn bản, tham chiếu chéo,
      quyền/nghĩa vụ/ngoại lệ; CHỈ trả về bản dịch, không thêm lời dẫn/giải thích.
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
    Nếu phát hiện model họ Qwen3 (có tham số enable_thinking), bắt buộc truyền enable_thinking=False.
    """
```

### 2.2. Schema `config/inference_config.json` (tối ưu cho RTX 3050 6GB VRAM)
```json
{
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
    "max_batch_tokens": 2560,
    "max_batch_size": 16,
    "fallback_batch_size": 1,
    "logits_to_keep": 1,
    "max_glossary_items": 15
  }
}
```
*(TV2 phối hợp TV1 cập nhật `length_ratio` từ số liệu EDA Ngày 2, và phối hợp TV3 tinh chỉnh `max_batch_tokens` trong khoảng `2048–3072` theo VRAM RTX 3050 6GB thực tế để tránh tràn prefill logits khi `vocab_size = 151,936`.)*

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 1 → Ngày 14)

### Ngày 1 (`01/01/2027`) — Khởi tạo Prompt Contract & Kiểm tra trần `≤ 3.00B`
- [ ] Khởi tạo nhánh `feat/tv2-train-ablation`, viết `src/prompt_builder.py` đúng 3 hàm contract.
- [ ] Thiết kế system prompt rõ ràng cho 2 chiều `en2vi` và `vi2en` (tinh gọn để không ngốn token trong context window):
  * Yêu cầu bảo toàn **quyền và nghĩa vụ**, **điều kiện và ngoại lệ**, **số liệu**, **thời hạn**, **ký hiệu văn bản**, **tham chiếu giữa điều khoản** và **cấu trúc Markdown gốc**.
  * Yêu cầu **chỉ xuất bản dịch trực tiếp**, không chào hỏi, không ghi chú, không bọc ```markdown.
- [ ] Kiểm tra tham số mô hình gốc ngay trên Kaggle #2 hoặc local:
  ```python
  from transformers import AutoModelForCausalLM
  import torch

  model_id = "Qwen/Qwen2.5-1.5B-Instruct"
  model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cpu")
  n_params = sum(p.numel() for p in model.parameters())
  print(f"Total params: {n_params:,}")
  assert n_params <= 3_000_000_000, "Vượt trần 3B!"
  ```

### Ngày 2 (`02/01/2027`) — Baseline SLM Zero-shot & Khóa Mốc 1
- [ ] Nhận `data/splits/val_split.csv` từ TV1.
- [ ] Chạy **Baseline SLM Zero-shot** bằng `Qwen/Qwen2.5-1.5B-Instruct` chưa fine-tune trên **cả 2 chiều** của `val_split.csv` (dùng chung `src/prompt_builder.py` và `src/chunker.py` v1 nếu TV3 đã push).
- [ ] Xuất `val_preds_zeroshot.csv` (cột `sample_id,vi_prediction,en_prediction`, UTF-8) gửi TV3 chấm chuẩn.
- [ ] Chốt **Mốc 1 (Cuối Ngày 2)**: khóa giao diện `src/prompt_builder.py` v1 để TV3 tích hợp vào `inference.py`.

### Ngày 3–4 (`03–04/01/2027`) — Xây dựng `src/train_qlora.py` & Chạy Run 1 (`LoRA Base`)
- [ ] Viết `src/train_qlora.py` điều khiển hoàn toàn bằng tham số dòng lệnh (`--data_path`, `--output_dir`, `--use_glossary`, `--glossary_dropout`, `--lora_r`, `--lr`, `--epochs`, `--max_seq_len`, `--seed`):
  * **Cấu hình QLoRA an toàn cho Kaggle T4×2 / P100:**
    ```python
    BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # BẮT BUỘC float16 trên T4/P100!
    )
    ```
  * **Cấu hình TrainingArguments quan trọng:**
    * `fp16=True`, **`bf16=False`** (T4/P100 không hỗ trợ gốc `bf16` — bật sẽ lỗi hoặc tụt chất lượng/tốc độ).
    * `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`.
    * `save_strategy="epoch"` (hoặc steps) + **`save_total_limit=2`** (chống tràn ổ đĩa 20 GB Kaggle).
    * `learning_rate=2e-4` (hoặc `1.5e-4`), `lr_scheduler_type="cosine"`, `warmup_ratio=0.05`.
    * **`max_seq_len=3072` (tuyệt đối KHÔNG `truncation=True`):** Trên T4 15GB VRAM với `Qwen2.5-1.5B` 4-bit + gradient checkpointing đủ bộ nhớ. Bắt buộc **lọc bỏ (`filter drop`)** mọi mẫu có tổng chiều dài vượt `max_seq_len` thay vì cắt cụt làm mất phần cuối bản dịch đích và token `EOS`!
  * **LoRA Config:** `r=16` (thử `r=32` ở Run sau nếu còn ngân sách), `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
  * **Completion-Only Loss Masking:** Dùng custom collator gán `labels = -100` cho toàn bộ token thuộc `system` + `user` prompt (kể cả phần Glossary), **chỉ tính cross-entropy loss trên token bản dịch `assistant` + EOS**. Điều này giúp mô hình học *dịch* thay vì lãng phí dung lượng học thuộc lòng prompt!
  * **Cân bằng hai chiều:** Trong mỗi epoch, xáo trộn đều cả mẫu `en2vi` và `vi2en`.
  * **Tiết kiệm GPU khi đánh giá trên `val_split.csv` (~2,0–2,2 triệu output tokens):** Dùng **`data/splits/val_fast.csv` (21 bài, ~20–25% token)** cho các vòng tinh chỉnh trung gian (`Run 2b`, thử lr/prompt). Khi chấm full 86 bài `val_split.csv` ở các mốc chốt trên **Kaggle `T4×2`**, chạy **song song 2 tiến trình** (`CUDA_VISIBLE_DEVICES=0` dịch `en2vi`, `CUDA_VISIBLE_DEVICES=1` dịch `vi2en`) để giảm một nửa thời gian chờ.
- [ ] Gói lệnh chạy gọn trong `notebooks/train_bidirectional.ipynb` (đọc dataset private/input trên Kaggle).
- [ ] Chạy **Run 1 (`LoRA Base`)** chỉ trên `data/splits/train_split.csv` gốc (~2–3 epochs). Lưu adapter Run 1 + sinh `val_preds_run1.csv` gửi TV3 / tự chấm bằng `src/eval.py`.

### Ngày 5–6 (`05–06/01/2027`) — Run 2 (`LoRA + Intrinsic Augmentation`) & Mốc 2
- [ ] Nhận từ TV1: `data/augmented/aug_bidirectional.csv`, `data/glossary/legal_glossary.json`, `src/glossary.py` và **quyền chạy Kaggle #1**.
- [ ] Kiểm tra nhanh phân bố số lượng mẫu, độ dài token và zero-leakage của `aug_bidirectional.csv` trước khi train.
- [ ] Chạy **Run 2 (`LoRA + Intrinsic Aug`)** trên **Kaggle #2** (giữ nguyên siêu tham số LoRA/lr như Run 1 để phép so sánh Ablation công bằng!).
- [ ] *(Tận dụng Kaggle #1 song song)* Thử tinh chỉnh nhẹ hyperparameter cho Run 2 (`r=32` hoặc `lr=1e-4` vs `2e-4`) nếu cần, nhưng ghi tách riêng thành `Run 2b` trong bảng thực nghiệm.
- [ ] Sinh `val_preds_run2.csv`, chạy `src/eval.py` và chốt **Mốc 2 (Cuối Ngày 6)** cùng TV1 & TV3.

### Ngày 7–8 (`07–08/01/2027`) — Run 3 (`+ Static & Dynamic Glossary`) & So sánh tùy chọn
- [ ] Chạy **Run 3 (`LoRA + Intrinsic Aug + Glossary Prompting`)**:
  * Gọi `match_glossary_for_chunk(...)` từ `src/glossary.py` khi tạo prompt huấn luyện (kèm **~15–20% glossary dropout** — ngẫu nhiên bỏ trống Glossary ở một phần mẫu để mô hình không bị "lệ thuộc" hay suy giảm khi suy luận chunk không khớp từ điển).
  * Sinh `val_preds_run3.csv` và chấm đủ 5 tiêu chí bằng `src/eval.py`.
- [ ] *(Chỉ chạy nếu còn dư giờ Kaggle #1/#2 và Run 3 đã ổn định)* Thực nghiệm đối chiếu mô hình thứ hai trên cùng tập dữ liệu tốt nhất: `Qwen/Qwen3-1.7B` (`enable_thinking=False`) **hoặc** `google/gemma-2-2b-it` (~2.61B). Giữ nguyên thiết kế 1 mô hình 2 chiều `≤ 3.00B`.
- [ ] Lập bảng chọn mô hình chiến thắng dựa trên **tổng hòa cả 5 tiêu chí** (SacreBLEU, Terminology Correctness, Consistency, Legal Accuracy, và chi phí tốc độ/VRAM), không chỉ nhìn mỗi SacreBLEU.

### Ngày 8–9 (`08–09/01/2027`) — Merge FP16 đúng chuẩn, Đăng Hugging Face Public & Mốc Freeze
> [!CAUTION]
> **Tuyệt đối không merge LoRA lên base model 4-bit!** Việc gộp trực tiếp lên trọng số đã lượng tử hóa NF4 sẽ làm sai lệch/suy giảm chất lượng nặng. Phải nạp lại **base model ở `torch.float16`**, merge xong mới lưu `safetensors`.

- [ ] Thực hiện script merge chuẩn:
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
- [ ] **Smoke test ngay sau merge:** Nạp lại từ `MERGED_DIR` bằng `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float16)`, chạy thử 1 đoạn Anh→Việt và 1 đoạn Việt→Anh có bảng Markdown + điều kiện ngoại lệ.
- [ ] Đẩy lên **Hugging Face ở chế độ Public** (`huggingface_hub.HfApi.upload_folder`), viết **Model Card** ngắn gọn (base model, số tham số chính xác, LoRA config, dữ liệu train, cách nạp & link GitHub/README dự án).
- [ ] Cập nhật `config/inference_config.json` với `model_repo_id` chính thức.
- [ ] **Kiểm tra chéo trạng thái Public:** Mở link HF bằng trình duyệt ẩn danh (chưa đăng nhập) xác nhận tải được không cần token.
- [ ] Đồng chấm **Human Rubric** (1/3 trong số 14–21 mẫu phân tầng đủ 7 lĩnh vực) cùng TV1 & TV3.
- [ ] **Mốc Freeze (Cuối Ngày 9):** Thông báo TV3 đóng băng checkpoint HF & `config/inference_config.json`.

### Ngày 10–12 (`10–12/01/2027`) — Viết báo cáo Phần 2 & Kiểm thử sạch từ đầu
- [ ] Viết hoàn chỉnh `report/part2_modeling_ablation.md` (dàn ý Mục 4) gửi TV3 ghép PDF **trước cuối Ngày 10**.
- [ ] **Kiểm thử độc lập trên máy sạch (Ngày 11–12):** Nhận đúng tệp `.zip` cuối từ TV3 *(đã đóng gói kèm `data/splits/public_test.csv` ~5.6 MB)* → giải nén sang thư mục mới → tạo venv sạch → cài `requirements.txt` → chạy `python scripts/download_models.py` → chạy đúng lệnh đề bài:
  ```powershell
  python inference.py --input data/splits/public_test.csv --model_dir ./models --output public_test_submission.csv
  ```
  Báo ngay cho TV3 nếu thiếu thư viện, sai đường dẫn hoặc lỗi UTF-8.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung (Ngày 13) và nắm chắc ngân hàng câu hỏi trọng tâm TV2 (Mục 6).

---

## 4. Dàn ý `report/part2_modeling_ablation.md`

1. **Lựa chọn mô hình & Kiến trúc 1 mô hình 2 chiều:** Giải thích ràng buộc `≤ 3.00B` (vì sao chọn `Qwen2.5-1.5B-Instruct` ~1.54B và loại `Qwen2.5-3B-Instruct` ~3.09B), lợi ích học chéo hai chiều & lợi thế VRAM 6–8 GB.
2. **Thiết kế Prompt thống nhất (`src/prompt_builder.py`):** Cấu trúc system/user prompt, cách chèn Glossary & quy tắc bảo toàn pháp lý/Markdown; cơ chế dùng chung train–inference.
3. **Thiết lập huấn luyện QLoRA trên Kaggle:** Siêu tham số (4-bit NF4, `fp16`, LoRA `r/alpha/target_modules`, learning rate, scheduler, completion-only loss masking, glossary dropout, thời gian train).
4. **Bảng thực nghiệm Ablation trên `val_split.csv`:**
   | Cấu hình | SacreBLEU (En→Vi) | SacreBLEU (Vi→En) | Term Correctness | Term Consistency | Legal Acc (Auto) | Ghi chú |
   | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
   | Zero-shot SLM | ... | ... | ... | ... | ... | Base chưa train |
   | Run 1 (`LoRA Base`) | ... | ... | ... | ... | ... | Chỉ `train_split` |
   | Run 2 (`+ Intrinsic Aug`) | ... | ... | ... | ... | ... | Thêm `aug_bidirectional` |
   | Run 3 (`+ Glossary`) | ... | ... | ... | ... | ... | Final HF Checkpoint |
5. **Phân tích định tính trước/sau Ablation:** 3–5 ví dụ rõ nét (so sánh lỗi modals/ngoại lệ/nhất quán thuật ngữ giữa Zero-shot → Run 1 → Run 3).
6. **Quy trình merge FP16 & kiểm định checkpoint Hugging Face:** Xác nhận số tham số, smoke test sau merge.

---

## 5. Bẫy kỹ thuật thường gặp & Cách xử lý (TV2)

* **Tràn ổ đĩa 20 GB trên Kaggle `/kaggle/working`:** Luôn đặt `save_total_limit=2`; không lưu đồng thời 3 bản merged FP16 (~3 GB/bản) trong cùng 1 notebook; xóa cache tạm trước khi merge.
* **Kaggle T4/P100 timeout (12 giờ/session) hoặc bị ngắt giữa chừng:** Luôn bật `save_steps`/`save_strategy="epoch"` và test trước 10 steps (`max_steps=10`) trước khi chạy full epoch.
* **Bật nhầm `bf16=True`:** GPU T4 (Turing) và P100 (Pascal) không có Tensor Core BF16 → dùng `fp16=True, bf16=False`.
* **Quên lưu tokenizer khi merge:** Luôn gọi `tokenizer.save_pretrained(MERGED_DIR)` cùng với `model.save_pretrained(...)` để giữ đúng `chat_template` và special tokens.
* **Để Repo Hugging Face ở chế độ Private:** Bắt buộc kiểm tra bằng cửa sổ ẩn danh chưa đăng nhập.
* **Nếu thử nghiệm `Qwen3-1.7B`:** Không truyền `enable_thinking=False` sẽ khiến mô hình sinh `<think>...</think>` làm chậm inference và sai định dạng bản dịch.

---

## 6. Checklist hoàn thành (DoD — TV2) & Ngân hàng câu hỏi vấn đáp

### Checklist DoD
- [ ] `src/prompt_builder.py` dùng chung train & inference, không có prompt hardcode ở nơi khác.
- [ ] Có đủ kết quả `Zero-shot`, `Run 1`, `Run 2`, `Run 3` trên cùng `val_split.csv`.
- [ ] Merge LoRA trên **base model FP16**, `assert total_params <= 3_000_000_000` pass.
- [ ] Repo Hugging Face **Public**, kiểm tra tải được ở chế độ ẩn danh, có Model Card đầy đủ.
- [ ] `config/inference_config.json` cập nhật đúng `model_repo_id` và cấu hình từng chiều.
- [ ] Hoàn tất Human Rubric, `report/part2_modeling_ablation.md` và bài kiểm thử máy sạch trên `.zip` cuối.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV2)
1. **Tại sao chọn 1 mô hình 2 chiều `1.54B` thay vì tách 2 mô hình `3B` riêng?** *(Tuân thủ chặt `≤ 3.00B` — `Qwen2.5-3B` thực tế ~3.09B; học tín hiệu song ngữ chéo hai chiều; nạp 1 lần FP16 ~3.1 GB chạy nhanh và không OOM trên GPU 6–8 GB.)*
2. **Completion-only loss masking là gì và tại sao quan trọng cho bài toán dịch?** *(Gán `-100` cho token prompt/glossary để model chỉ học tối ưu xác suất sinh bản dịch đích thay vì tốn dung lượng học thuộc prompt.)*
3. **Vì sao không merge adapter trực tiếp lên mô hình 4-bit NF4?** *(Trọng số 4-bit bị sai số lượng tử hóa; phải nạp base model FP16 rồi mới `merge_and_unload()` để giữ nguyên độ chính xác số học.)*
4. **Tại sao cần `glossary dropout` khi huấn luyện Run 3?** *(Để mô hình vẫn dịch tốt và nhất quán khi chunk thực tế không có thuật ngữ nào khớp Glossary hoặc khi Private Test chứa lĩnh vực mới.)*
5. **Run 2 và Run 3 cải thiện rõ nhất ở tiêu chí nào so với Run 1?** *(Trình bày chính xác số liệu từ bảng Ablation + 1–2 ví dụ định tính.)*
6. **Vì sao trên Kaggle T4/P100 lại dùng `fp16` thay vì `bf16`?** *(Kiến trúc T4/P100 không hỗ trợ `bf16` phần cứng gốc.)*
