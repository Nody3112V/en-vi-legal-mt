"""Pipeline huấn luyện QLoRA 2 chiều cho hệ thống Dịch máy Pháp luật Anh – Việt (`<= 3B` tham số).

Đặc điểm kỹ thuật cốt lõi (tuân thủ Hiến pháp dự án & Playbook TV2 v3.2):
- Đọc chung 1 schema CSV 7 cột cho cả Run 1 (`train_aligned_base.csv`) và Run 2 (`aug_bidirectional.csv`).
- Kiểm tra chống rò rỉ dữ liệu với `val_split.csv` và chuẩn hóa Unicode NFC toàn bộ văn bản.
- Dùng chung `src/prompt_builder.py` và `src/glossary.py` (kèm `--glossary_dropout` tất định theo `seed`).
- Tokenize tách ranh giới BPE giữa prompt và bản dịch để giữ nguyên khoảng trắng thụt lề pháp luật,
  áp dụng Completion-only loss masking (`labels = -100` trên toàn bộ prompt) và filter-drop mẫu vượt
  `max_seq_len` (tuyệt đối không `truncate` làm mất đuôi bản dịch & token `EOS`).
- An toàn trên GPU Kaggle T4x2 / P100: 4-bit NF4, `fp16=True` (`bf16=False`), `gradient_checkpointing=True`,
  `paged_adamw_8bit`, tự ghim đơn GPU khi chạy tiến trình đơn để tránh lỗi `DataParallel` với 4-bit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.glossary import load_glossary, match_glossary_for_chunk
from src.prompt_builder import (
    VALID_DIRECTIONS,
    build_messages,
    build_training_example,
    format_prompt,
)

MAX_PARAMS = 3_000_000_000
REQUIRED_COLS = [
    "aug_id",
    "parent_sample_id",
    "domain",
    "granularity",
    "direction",
    "source_text",
    "target_text",
]
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _normalize_nfc(value: Any) -> str:
    """Chuẩn hóa chuỗi về Unicode NFC."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return unicodedata.normalize("NFC", str(value))


def load_aligned_dataset(
    data_path: Path,
    val_split_path: Path | None = None,
    max_samples: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Đọc tệp CSV 7 cột, chuẩn hóa NFC, kiểm tra zero-leakage và lấy mẫu con phân tầng tùy chọn."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu huấn luyện: {path}")

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"aug_id": str, "parent_sample_id": str, "domain": str},
        keep_default_na=False,
    )
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Tệp {path} thiếu cột bắt buộc {missing}. Yêu cầu đúng 7 cột: {REQUIRED_COLS}"
        )

    for col in ("source_text", "target_text", "domain", "direction", "granularity"):
        df[col] = df[col].map(_normalize_nfc)
    df["parent_sample_id"] = df["parent_sample_id"].map(_normalize_nfc).str.strip()

    # Loại bỏ dòng rỗng và kiểm tra chiều dịch hợp lệ
    non_empty_mask = (df["source_text"].str.strip() != "") & (df["target_text"].str.strip() != "")
    df = df.loc[non_empty_mask].reset_index(drop=True)

    invalid_dirs = set(df["direction"].unique()) - set(VALID_DIRECTIONS)
    if invalid_dirs:
        raise ValueError(f"Phát hiện giá trị direction không hợp lệ: {sorted(invalid_dirs)}")

    # Cổng kiểm định chống rò rỉ dữ liệu với tập validation
    if val_split_path is not None and Path(val_split_path).is_file():
        val_df = pd.read_csv(
            val_split_path,
            encoding="utf-8-sig",
            dtype={"sample_id": str},
            keep_default_na=False,
        )
        val_ids = {_normalize_nfc(s).strip() for s in val_df["sample_id"]}
        leaked = sorted(set(df["parent_sample_id"]) & val_ids)
        if leaked:
            raise ValueError(
                f"PHÁT HIỆN RÒ RỈ DỮ LIỆU với {val_split_path}: {len(leaked)} mẫu trùng "
                f"(ví dụ: {leaked[:5]})"
            )

    # Lấy mẫu con phân tầng cân bằng 50/50 giữa en2vi và vi2en nếu đặt max_samples > 0
    if max_samples > 0 and len(df) > max_samples:
        per_dir_budget = max(1, max_samples // 2)
        sampled_parts: list[pd.DataFrame] = []
        for idx_dir, direction in enumerate(VALID_DIRECTIONS):
            dir_df = df[df["direction"] == direction]
            if len(dir_df) <= per_dir_budget:
                sampled_parts.append(dir_df)
                continue
            target_n = per_dir_budget if idx_dir == 0 else (max_samples - sum(len(p) for p in sampled_parts))
            domain_counts = dir_df["domain"].value_counts()
            quotas: dict[str, int] = {}
            allocated = 0
            for dom, cnt in domain_counts.items():
                q = min(cnt, max(1, round(target_n * (cnt / len(dir_df)))))
                quotas[str(dom)] = q
                allocated += q

            # Điều chỉnh phần dư để khớp chính xác target_n
            domains_sorted = sorted(quotas.keys(), key=lambda d: (-quotas[d], d))
            i = 0
            while allocated > target_n and domains_sorted:
                dom = domains_sorted[i % len(domains_sorted)]
                if quotas[dom] > 1:
                    quotas[dom] -= 1
                    allocated -= 1
                i += 1
                if i > len(domains_sorted) * max_samples:
                    break
            while allocated < target_n and domains_sorted:
                dom = domains_sorted[i % len(domains_sorted)]
                max_avail = int(domain_counts[dom])
                if quotas[dom] < max_avail:
                    quotas[dom] += 1
                    allocated += 1
                i += 1
                if i > len(domains_sorted) * max_samples:
                    break

            for dom, q in sorted(quotas.items()):
                dom_group = dir_df[dir_df["domain"] == dom]
                sampled_parts.append(dom_group.sample(n=q, random_state=seed))

        df = pd.concat(sampled_parts, ignore_index=True)

    # Xáo trộn đều cả hai chiều en2vi và vi2en trong mỗi epoch
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def tokenize_completion_only(
    source_text: str,
    target_text: str,
    direction: str,
    tokenizer: Any,
    glossary_pairs: list[tuple[str, str]] | None = None,
    max_seq_len: int = 3072,
) -> dict[str, list[int]] | None:
    """Mã hóa mẫu dịch với completion-only loss masking (`labels = -100` cho prompt) và filter-drop."""
    prompt_msgs = build_messages(source_text, direction, glossary_pairs=glossary_pairs)
    full_msgs = build_training_example(
        source_text,
        target_text,
        direction,
        glossary_pairs=glossary_pairs,
    )

    prompt_str = format_prompt(tokenizer, prompt_msgs, add_generation_prompt=True)
    full_str = format_prompt(tokenizer, full_msgs, add_generation_prompt=False)

    # Tách riêng phần hậu tố bản dịch đích để ngăn BPE gộp ký tự '\n' cuối prompt với dấu cách đầu câu
    if full_str.startswith(prompt_str):
        completion_str = full_str[len(prompt_str) :]
    else:
        completion_str = _normalize_nfc(target_text)

    # Cắt ký tự xuống dòng thừa nằm sau eos_token (ví dụ '<|im_end|>\n' -> kết thúc ngay tại '<|im_end|>')
    eos_tok = getattr(tokenizer, "eos_token", None)
    if isinstance(eos_tok, str) and eos_tok and completion_str.endswith(eos_tok + "\n"):
        completion_str = completion_str[: -1]

    prompt_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion_str, add_special_tokens=False))

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and eos_id not in completion_ids:
        completion_ids.append(int(eos_id))

    if not completion_ids:
        return None

    total_len = len(prompt_ids) + len(completion_ids)
    # Filter-drop tuyệt đối thay vì cắt cụt làm mất phần cuối bản dịch và EOS
    if total_len > max_seq_len:
        return None

    input_ids = prompt_ids + completion_ids
    attention_mask = [1] * total_len
    labels = ([-100] * len(prompt_ids)) + completion_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def prepare_tokenized_records(
    df: pd.DataFrame,
    tokenizer: Any,
    max_seq_len: int = 3072,
    use_glossary: bool = False,
    glossary_data: dict[str, Any] | None = None,
    glossary_dropout: float = 0.15,
    max_glossary_items: int = 15,
    seed: int = 42,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Chuẩn bị toàn bộ danh sách mẫu đã mã hóa kèm thống kê filter-drop và glossary dropout."""
    if not (0.0 <= glossary_dropout <= 1.0):
        raise ValueError(f"glossary_dropout phải nằm trong [0.0, 1.0], nhận được: {glossary_dropout}")

    rng = random.Random(seed)
    records: list[dict[str, list[int]]] = []
    dropped_over_len = 0
    glossary_matched = 0
    glossary_injected = 0

    for row in df.itertuples(index=False):
        src_text = str(row.source_text)
        tgt_text = str(row.target_text)
        direction = str(row.direction)
        domain = str(row.domain) if getattr(row, "domain", "") else None

        gloss_pairs: list[tuple[str, str]] | None = None
        if use_glossary and glossary_data is not None:
            matched = match_glossary_for_chunk(
                src_text,
                direction=direction,
                glossary_data=glossary_data,
                domain=domain,
                max_items=max_glossary_items,
            )
            if matched:
                glossary_matched += 1
                if rng.random() >= glossary_dropout:
                    gloss_pairs = matched
                    glossary_injected += 1

        feat = tokenize_completion_only(
            source_text=src_text,
            target_text=tgt_text,
            direction=direction,
            tokenizer=tokenizer,
            glossary_pairs=gloss_pairs,
            max_seq_len=max_seq_len,
        )
        if feat is None:
            dropped_over_len += 1
        else:
            records.append(feat)

    stats = {
        "input_rows": len(df),
        "kept_rows": len(records),
        "dropped_over_max_seq_len": dropped_over_len,
        "glossary_matched_count": glossary_matched,
        "glossary_injected_count": glossary_injected,
    }
    return records, stats


class _ListDataset:
    """Dataset mỏng tương thích PyTorch `Dataset` cho `transformers.Trainer`."""

    def __init__(self, records: list[dict[str, list[int]]]) -> None:
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self._records[idx]


class CompletionOnlyCollator:
    """Data collator thực hiện right-padding cho `input_ids`, `attention_mask` (`0`) và `labels` (`-100`)."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8, return_pt: bool = True) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of if return_pt else None
        self.return_pt = return_pt

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_input_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feat in features:
            pad_len = max_len - len(feat["input_ids"])
            batch_input_ids.append(feat["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(feat["attention_mask"] + [0] * pad_len)
            batch_labels.append(feat["labels"] + [-100] * pad_len)

        if not self.return_pt:
            return {
                "input_ids": batch_input_ids,
                "attention_mask": batch_mask,
                "labels": batch_labels,
            }

        import torch

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Huấn luyện QLoRA 2 chiều cho hệ thống Dịch máy Pháp luật Anh - Việt (<= 3B)."
    )
    parser.add_argument("--data_path", type=Path, required=True, help="Đường dẫn CSV 7 cột huấn luyện.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Thư mục lưu LoRA adapter & summary.")
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="ID hoặc đường dẫn mô hình gốc (mặc định: Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--val_split_path",
        type=Path,
        default=Path("data/splits/val_split.csv"),
        help="Đường dẫn val_split.csv để kiểm định zero-leakage.",
    )
    parser.add_argument(
        "--eval_data_path",
        type=Path,
        default=None,
        help="Tùy chọn CSV 7 cột nhỏ để theo dõi eval_loss trong lúc train.",
    )
    parser.add_argument("--use_glossary", action="store_true", help="Bật bơm Static Legal Glossary vào prompt.")
    parser.add_argument(
        "--glossary_path",
        type=Path,
        default=Path("data/glossary/legal_glossary.json"),
        help="Đường dẫn tệp JSON Glossary tĩnh.",
    )
    parser.add_argument(
        "--glossary_dropout",
        type=float,
        default=0.15,
        help="Xác suất bỏ trống Glossary ngẫu nhiên ở mỗi mẫu khi bật --use_glossary (mặc định: 0.15).",
    )
    parser.add_argument("--max_glossary_items", type=int, default=15, help="Số mục Glossary tối đa mỗi chunk.")
    parser.add_argument("--max_samples", type=int, default=0, help="Giới hạn mẫu con phân tầng (0 = dùng hết CSV).")
    parser.add_argument("--max_seq_len", type=int, default=3072, help="Ngưỡng filter-drop độ dài chuỗi tối đa.")
    parser.add_argument("--lora_r", type=int, default=16, help="Bậc rank của LoRA.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="Hệ số alpha của LoRA.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="Tỷ lệ dropout của LoRA.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate tối đa.")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Tỷ lệ warmup cho cosine scheduler.")
    parser.add_argument("--epochs", type=float, default=1.0, help="Số epoch huấn luyện (mặc định: 1.0).")
    parser.add_argument("--per_device_batch_size", type=int, default=2, help="Batch size trên mỗi GPU.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Số bước cộng dồn gradient.")
    parser.add_argument("--save_steps", type=int, default=200, help="Chu kỳ lưu checkpoint theo bước.")
    parser.add_argument("--save_total_limit", type=int, default=2, help="Giới hạn số checkpoint giữ lại (tránh tràn 20GB).")
    parser.add_argument("--logging_steps", type=int, default=25, help="Chu kỳ in log loss.")
    parser.add_argument("--max_steps", type=int, default=-1, help="Giới hạn số bước (ví dụ 10 để smoke test).")
    parser.add_argument("--gpu_id", type=int, default=0, help="ID GPU dùng khi chạy tiến trình đơn trên máy nhiều GPU.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed cố định tái lập.")
    return parser


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Thực thi trọn quy trình nạp dữ liệu, kiểm tra <= 3B, huấn luyện QLoRA và xuất `train_summary.json`."""
    # Tự ghim 1 GPU trước khi import torch nếu chạy tiến trình đơn trên Kaggle T4x2 (tránh lỗi DataParallel 4-bit)
    if os.environ.get("WORLD_SIZE") is None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    t0 = time.perf_counter()

    # 1. Nạp dữ liệu & kiểm định zero-leakage
    raw_count = len(
        pd.read_csv(args.data_path, encoding="utf-8-sig", usecols=["aug_id"], keep_default_na=False)
    )
    df = load_aligned_dataset(
        data_path=args.data_path,
        val_split_path=args.val_split_path,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    rows_after_subsampling = len(df)

    glossary_data: dict[str, Any] | None = None
    if args.use_glossary:
        if not args.glossary_path.is_file():
            raise FileNotFoundError(f"Bật --use_glossary nhưng không tìm thấy: {args.glossary_path}")
        glossary_data = load_glossary(str(args.glossary_path))

    # 2. Nạp tokenizer & mã hóa dữ liệu kèm filter-drop
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_records, prep_stats = prepare_tokenized_records(
        df=df,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        use_glossary=args.use_glossary,
        glossary_data=glossary_data,
        glossary_dropout=args.glossary_dropout,
        max_glossary_items=args.max_glossary_items,
        seed=args.seed,
    )
    if not train_records:
        raise ValueError("Không còn mẫu huấn luyện nào sau khi lọc max_seq_len!")

    eval_dataset = None
    if args.eval_data_path is not None and args.eval_data_path.is_file():
        eval_df = load_aligned_dataset(args.eval_data_path, val_split_path=None, seed=args.seed)
        eval_records, _ = prepare_tokenized_records(
            df=eval_df,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            use_glossary=args.use_glossary,
            glossary_data=glossary_data,
            glossary_dropout=0.0,
            max_glossary_items=args.max_glossary_items,
            seed=args.seed,
        )
        if eval_records:
            eval_dataset = _ListDataset(eval_records)

    print(
        f"[DATA] Loaded={raw_count:,} | Subsampled={rows_after_subsampling:,} | "
        f"Kept(<={args.max_seq_len})={len(train_records):,} | "
        f"Dropped={prep_stats['dropped_over_max_seq_len']:,} | "
        f"GlossaryInjected={prep_stats['glossary_injected_count']:,}"
    )

    # 3. Kiểm tra kiến trúc & nạp mô hình 4-bit NF4 (đếm tổng tham số thực để chắc chắn <= 3B)
    _ = AutoConfig.from_pretrained(args.base_model_id)
    if not torch.cuda.is_available():
        raise RuntimeError("Huấn luyện QLoRA 4-bit yêu cầu GPU CUDA (ví dụ Kaggle T4 / P100).")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # Bắt buộc float16 trên T4/P100
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        quantization_config=bnb_config,
        device_map={"": local_rank},
    )

    # Đếm tổng tham số gốc thực tế (4-bit đóng gói 2 phần tử trên mỗi byte uint8 đối với Linear4bit)
    base_model_params = 0
    for p in model.parameters():
        if hasattr(p, "quant_state") and getattr(p.quant_state, "shape", None) is not None:
            base_model_params += math.prod(p.quant_state.shape)
        else:
            base_model_params += p.numel()

    print(f"[MODEL] {args.base_model_id} | Estimated Base Params: {base_model_params:,}")
    if base_model_params > MAX_PARAMS:
        raise ValueError(
            f"Mô hình {args.base_model_id} vượt giới hạn 3B tham số: {base_model_params:,} > {MAX_PARAMS:,}"
        )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.print_trainable_parameters()

    # 4. Thiết lập TrainingArguments an toàn cho Kaggle T4 / P100 (fp16=True, bf16=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import inspect as _inspect

    ta_params = _inspect.signature(TrainingArguments.__init__).parameters
    extra_ta_kwargs: dict[str, Any] = {}
    if eval_dataset is not None:
        # Tương thích cả transformers 4.41+ (eval_strategy) và bản cũ (evaluation_strategy)
        strat_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
        extra_ta_kwargs[strat_key] = "steps"
        extra_ta_kwargs["eval_steps"] = args.save_steps

    # Transformers v5+ bỏ `warmup_ratio`, chỉ giữ `warmup_steps`
    if "warmup_ratio" in ta_params:
        extra_ta_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        eff_batch = max(1, args.per_device_batch_size * args.grad_accum)
        est_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(len(train_records) / eff_batch) * max(1, math.ceil(args.epochs)))
        extra_ta_kwargs["warmup_steps"] = max(0, int(round(est_steps * args.warmup_ratio)))

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
        **extra_ta_kwargs,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(train_records),
        eval_dataset=eval_dataset,
        data_collator=CompletionOnlyCollator(pad_token_id=tokenizer.pad_token_id),
    )

    train_result = trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    runtime_sec = round(time.perf_counter() - t0, 2)
    final_loss = getattr(train_result, "training_loss", None)

    summary: dict[str, Any] = {
        "base_model_id": args.base_model_id,
        "base_model_params": int(base_model_params),
        "trainable_params": int(trainable_params),
        "data_path": str(args.data_path),
        "total_rows_loaded": int(raw_count),
        "rows_after_subsampling": int(rows_after_subsampling),
        "rows_dropped_over_max_seq_len": int(prep_stats["dropped_over_max_seq_len"]),
        "rows_used_for_training": int(len(train_records)),
        "glossary_matched_count": int(prep_stats["glossary_matched_count"]),
        "glossary_injected_count": int(prep_stats["glossary_injected_count"]),
        "use_glossary": bool(args.use_glossary),
        "glossary_dropout": float(args.glossary_dropout),
        "hyperparameters": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "max_seq_len": args.max_seq_len,
            "per_device_batch_size": args.per_device_batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.per_device_batch_size * args.grad_accum,
            "seed": args.seed,
        },
        "train_runtime_sec": runtime_sec,
        "final_train_loss": round(float(final_loss), 6) if final_loss is not None else None,
    }

    summary_path = args.output_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved LoRA adapter & summary -> {args.output_dir} ({runtime_sec:.1f}s)")
    return summary


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
