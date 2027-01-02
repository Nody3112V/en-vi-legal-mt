"""Gộp LoRA adapter vào mô hình gốc FP16, kiểm định `<= 3B` tham số, smoke test và đăng Hugging Face Public.

Quy tắc an toàn bắt buộc:
1. CẤM TUYỆT ĐỐI merge trực tiếp lên mô hình 4-bit/8-bit: luôn nạp lại base model ở `torch.float16` trên CPU.
2. Kiểm tra cứng `sum(p.numel() for p in model.parameters()) <= 3_000_000_000`.
3. Lưu `safetensors` (`max_shard_size="2GB"`), lưu kèm `tokenizer`, `inference_config.json` và `README.md` (Model Card)
   ngay tại thư mục đầu ra để tương thích 100% với `scripts/download_models.py` và `inference.py`.
4. Hỗ trợ `--smoke_test` (nạp lại offline và dịch thử 2 chiều) và `--push_to_hub` (tạo repo Public & upload).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompt_builder import build_messages, format_prompt

MAX_PARAMS = 3_000_000_000


def assert_param_limit(model: Any, max_params: int = MAX_PARAMS) -> int:
    """Đếm chính xác tổng số tham số của mô hình và chặn cứng nếu vượt `max_params` (3B)."""
    total_params = sum(int(p.numel()) for p in model.parameters())
    if total_params > max_params:
        raise ValueError(
            f"Mô hình vượt trần 3B tham số cho phép: {total_params:,} > {max_params:,}"
        )
    return total_params


def assert_not_quantized_base(model: Any) -> None:
    """Đảm bảo mô hình gốc không ở trạng thái lượng tử hóa 4-bit/8-bit trước khi merge LoRA."""
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        raise ValueError(
            "CẤM merge LoRA trực tiếp lên mô hình 4-bit/8-bit! Phải nạp lại base model ở torch.float16."
        )


def build_model_card(
    repo_id: str,
    base_model_id: str,
    total_params: int,
    config: dict[str, Any],
) -> str:
    """Sinh nội dung Model Card (`README.md`) chuẩn Hugging Face cho checkpoint đã merge FP16."""
    en2vi_cfg = json.dumps(config.get("en2vi", {}), indent=2, ensure_ascii=False)
    vi2en_cfg = json.dumps(config.get("vi2en", {}), indent=2, ensure_ascii=False)
    title_name = repo_id or "en-vi-legal-mt-merged-fp16"
    return f"""---
language:
  - en
  - vi
library_name: transformers
base_model: {base_model_id}
tags:
  - legal
  - machine-translation
  - en-vi
  - qlora
---

# {title_name}

Checkpoint dịch máy văn bản pháp luật hai chiều **Anh ↔ Việt** đã gộp hoàn chỉnh (**Merged FP16**) từ LoRA adapter vào mô hình gốc `{base_model_id}`.

## Thông tin mô hình
- **Base Model:** `{base_model_id}`
- **Tổng số tham số:** `{total_params:,}` (`<= 3,000,000,000`)
- **Định dạng trọng số:** `float16` (`safetensors`, đã gộp adapter — không cần nạp PEFT riêng khi suy luận)
- **Chế độ chạy:** 100% Local / Offline qua `inference.py`

## Cấu hình suy luận theo từng chiều (`inference_config.json`)

### Chiều Anh → Việt (`en2vi`)
```json
{en2vi_cfg}
```

### Chiều Việt → Anh (`vi2en`)
```json
{vi2en_cfg}
```

## Cách chạy suy luận
```bash
python scripts/download_models.py --repo_id {title_name} --output_dir ./models
python inference.py --input private.csv --model_dir ./models --output predictions.csv
```
"""


def merge_lora_to_fp16(
    base_model_id: str,
    adapter_dir: Path,
    output_dir: Path,
    config_path: Path | None = None,
    repo_id: str = "",
    max_shard_size: str = "2GB",
) -> int:
    """Nạp base model ở CPU FP16, gộp LoRA adapter, kiểm định <= 3B và lưu gói checkpoint đầy đủ."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục LoRA adapter: {adapter_dir}")

    print(f"[1/4] Nạp tokenizer & base model ở FP16 trên CPU: {base_model_id} ...")
    tokenizer_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").is_file() else base_model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=torch.float16,
            device_map="cpu",
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.float16,
            device_map="cpu",
        )

    assert_not_quantized_base(base_model)

    print(f"[2/4] Gắn LoRA adapter từ {adapter_dir} và thực hiện merge_and_unload() ...")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    total_params = assert_param_limit(merged_model, MAX_PARAMS)
    print(f"[3/4] Kiểm định tham số PASS: {total_params:,} ({total_params / 1e9:.3f}B <= 3.000B)")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Lưu safetensors ({max_shard_size}) & tokenizer vào {output_dir} ...")
    merged_model.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )
    tokenizer.save_pretrained(str(output_dir))

    # Đóng gói kèm inference_config.json & Model Card vào gốc thư mục checkpoint
    cfg_data: dict[str, Any] = {}
    resolved_cfg = config_path if config_path is not None else (REPO_ROOT / "config" / "inference_config.json")
    if resolved_cfg.is_file():
        cfg_data = json.loads(resolved_cfg.read_text(encoding="utf-8-sig"))
    cfg_data["base_model_id"] = base_model_id
    if repo_id:
        cfg_data["model_repo_id"] = repo_id

    (output_dir / "inference_config.json").write_text(
        json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        build_model_card(
            repo_id=repo_id,
            base_model_id=base_model_id,
            total_params=total_params,
            config=cfg_data,
        ),
        encoding="utf-8",
    )

    del merged_model, peft_model, base_model
    gc.collect()
    return total_params


def run_smoke_test(model_dir: Path) -> None:
    """Nạp lại checkpoint đã merge ở chế độ offline và dịch thử 1 mẫu En->Vi + 1 mẫu Vi->En."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[SMOKE TEST] Nạp offline từ {model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    use_cuda = torch.cuda.is_available()
    target_dtype = torch.float16 if use_cuda else torch.float32
    device = torch.device("cuda" if use_cuda else "cpu")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=target_dtype,
            local_files_only=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=target_dtype,
            local_files_only=True,
        )

    assert_param_limit(model, MAX_PARAMS)
    model.to(device)
    model.eval()

    samples = [
        (
            "en2vi",
            "Article 1. Organizations and individuals shall comply with Decree No. 326/2026/ND-CP unless otherwise provided.",
            [("shall", "phải"), ("unless otherwise provided", "trừ trường hợp có quy định khác")],
        ),
        (
            "vi2en",
            "Điều 1. Cơ quan, tổ chức phải tuân thủ Nghị định số 326/2026/NĐ-CP kể từ ngày 19/8/2026.",
            [("phải", "shall")],
        ),
    ]

    for direction, src_text, gloss in samples:
        msgs = build_messages(src_text, direction=direction, glossary_pairs=gloss)
        prompt = format_prompt(tokenizer, msgs, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0, enc["input_ids"].shape[1] :]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        print(f"  [{direction}] SRC : {src_text}")
        print(f"  [{direction}] PRED: {pred}")
        if not pred:
            raise RuntimeError(f"Smoke test thất bại: đầu ra rỗng cho chiều {direction}!")
        if "<think>" in pred:
            raise RuntimeError(f"Smoke test thất bại: rò rỉ thẻ <think> ở chiều {direction}!")

    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    print("[SMOKE TEST] PASS 100% cả 2 chiều En->Vi và Vi->En!")


def push_folder_to_hub(output_dir: Path, repo_id: str, hf_token: str | None = None) -> None:
    """Tạo repository Public trên Hugging Face và tải toàn bộ thư mục checkpoint đã merge lên."""
    from huggingface_hub import HfApi

    token = hf_token.strip() if hf_token and hf_token.strip() else None
    api = HfApi(token=token)
    print(f"[HF UPLOAD] Đảm bảo repo Public tồn tại: {repo_id} ...")
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    print(f"[HF UPLOAD] Đang tải thư mục {output_dir} lên https://huggingface.co/{repo_id} ...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(output_dir),
        commit_message="Upload merged FP16 bidirectional En-Vi legal MT checkpoint (<= 3B)",
    )
    print(f"[HF UPLOAD] Thành công! Kiểm tra bằng tab ẩn danh: https://huggingface.co/{repo_id}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter vào base model FP16, kiểm định <= 3B và đăng Hugging Face Public."
    )
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="ID hoặc đường dẫn mô hình gốc FP16.",
    )
    parser.add_argument("--adapter_dir", type=Path, required=True, help="Thư mục chứa LoRA adapter.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Thư mục lưu mô hình đã merge FP16.")
    parser.add_argument(
        "--config_path",
        type=Path,
        default=Path("config/inference_config.json"),
        help="Đường dẫn inference_config.json để đóng gói kèm vào checkpoint.",
    )
    parser.add_argument("--max_shard_size", type=str, default="2GB", help="Kích thước tối đa mỗi shard safetensors.")
    parser.add_argument("--smoke_test", action="store_true", help="Chạy kiểm thử sinh dịch offline cả 2 chiều sau merge.")
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default="",
        help="ID repo Hugging Face Public để đẩy thẳng lên (ví dụ: username/qwen2.5-1.5b-legal-en-vi-mt).",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default="",
        help="Hugging Face Write Token (hoặc đặt biến môi trường HF_TOKEN).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    repo_id = args.push_to_hub.strip()
    merge_lora_to_fp16(
        base_model_id=args.base_model_id,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        config_path=args.config_path,
        repo_id=repo_id,
        max_shard_size=args.max_shard_size,
    )
    if args.smoke_test:
        run_smoke_test(args.output_dir)
    if repo_id:
        push_folder_to_hub(args.output_dir, repo_id=repo_id, hf_token=args.hf_token or None)


if __name__ == "__main__":
    main()
