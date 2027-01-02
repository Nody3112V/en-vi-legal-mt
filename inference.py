"""Offline 1-phase bidirectional legal document translation CLI.

Standard grading command (no code edits required):
    python inference.py --input private.csv --model_dir ./models --output predictions.csv

Key features:
- Strict offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
- Unicode NFC normalization on inputs and outputs
- Safe CSV handling (`utf-8-sig` read, `dtype={"sample_id": str}`, `keep_default_na=False`)
- Auto device selection: CUDA FP16 + SDPA (optional 4-bit only if free VRAM < 4 GB), CPU FP32 fallback
- Length-sorted Dynamic Token-Budget Batching (`padding_side="left"`, `logits_to_keep=1`)
- Dynamic `max_new_tokens`, OOM batch-halving recovery, and anti-repetition retry/split
- Safe hashed temporary checkpointing (`--resume` OFF by default; auto-deleted on success)
- Real throughput and peak memory telemetry (VRAM allocated/reserved + `psutil` RSS)
"""

from __future__ import annotations

# Enforce strict offline mode BEFORE importing transformers / huggingface_hub
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import copy
import csv
import gc
import hashlib
import inspect
import json
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chunker import (
    postprocess_translation,
    reconstruct_markdown,
    split_markdown_chunks,
)

# Optional TV2 prompt_builder (falls back cleanly to contract-compatible wrapper)
try:
    from src.prompt_builder import build_messages as _tv2_build_messages
    from src.prompt_builder import format_prompt as _tv2_format_prompt

    HAS_TV2_PROMPT_BUILDER = True
except ImportError:
    _tv2_build_messages = None
    _tv2_format_prompt = None
    HAS_TV2_PROMPT_BUILDER = False

# Optional TV1 static glossary (used automatically once TV1 delivers both file & module)
try:
    from src.glossary import load_glossary as _tv1_load_glossary
    from src.glossary import match_glossary_for_chunk as _tv1_match_glossary

    HAS_TV1_GLOSSARY = True
except ImportError:
    _tv1_load_glossary = None
    _tv1_match_glossary = None
    HAS_TV1_GLOSSARY = False

OUTPUT_COLS = ["sample_id", "vi_prediction", "en_prediction"]
CHECKPOINT_GROUP_SIZE = 10
PUBLIC_TEST_REF_TOKENS = 1_256_010  # From TV1 real-token EDA (50 docs, 2 directions)

DEFAULT_CONFIG: dict[str, Any] = {
    "architecture": "single_bidirectional_slm",
    "dtype": "float16",
    "attn_implementation": "sdpa",
    "en2vi": {
        "max_chunk_tokens": 1024,
        "length_ratio": 1.62,
        "extra_tokens": 64,
        "max_new_tokens_cap": 1800,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "repetition_retry_penalty": 1.1,
        "max_batch_tokens": 8192,
        "max_batch_size": 16,
        "fallback_batch_size": 1,
        "logits_to_keep": 1,
        "max_glossary_items": 15,
    },
    "vi2en": {
        "max_chunk_tokens": 1024,
        "length_ratio": 1.25,
        "extra_tokens": 64,
        "max_new_tokens_cap": 1600,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "repetition_retry_penalty": 1.1,
        "max_batch_tokens": 8192,
        "max_batch_size": 16,
        "fallback_batch_size": 1,
        "logits_to_keep": 1,
        "max_glossary_items": 15,
    },
}


# ---------------------------------------------------------------------------
# Helpers: NFC, config, prompt builder, repetition detector, memory sampler
# ---------------------------------------------------------------------------

def normalize_nfc(text: Any) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return unicodedata.normalize("NFC", str(text))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_inference_config(model_dir: Path, config_arg: Path | None) -> tuple[dict[str, Any], str]:
    candidates: list[Path] = []
    if config_arg is not None:
        candidates.append(config_arg)
    candidates.append(model_dir / "inference_config.json")
    candidates.append(REPO_ROOT / "config" / "inference_config.json")

    for path in candidates:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            return _deep_merge(DEFAULT_CONFIG, loaded), str(path)
    return copy.deepcopy(DEFAULT_CONFIG), "built-in defaults"


def build_messages(
    source_text: str,
    direction: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    if HAS_TV2_PROMPT_BUILDER and _tv2_build_messages is not None:
        return _tv2_build_messages(source_text, direction, glossary_pairs=glossary_pairs)

    if direction == "en2vi":
        target_desc = "Vietnamese"
        source_desc = "English"
    else:
        target_desc = "English"
        source_desc = "Vietnamese"

    sys_prompt = (
        f"You are an expert legal translator. Translate the following {source_desc} legal text "
        f"into accurate, formal {target_desc}. Preserve exact legal rights, obligations, prohibitions, "
        "conditions, exceptions, numbers, dates, deadlines, document codes, cross-references, and "
        "original layout/Markdown formatting (including spacing in headers and line breaks). "
        "Output ONLY the translation without any introduction, explanation, or code fences."
    )

    user_parts: list[str] = []
    if glossary_pairs:
        gloss_lines = [f"- {src_t} -> {tgt_t}" for src_t, tgt_t in glossary_pairs]
        user_parts.append("Preferred legal terminology:\n" + "\n".join(gloss_lines))
    user_parts.append(f"Translate to {target_desc}:\n{source_text}")

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def format_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    if HAS_TV2_PROMPT_BUILDER and _tv2_format_prompt is not None:
        return _tv2_format_prompt(tokenizer, messages, add_generation_prompt=add_generation_prompt)

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    # Force non-thinking mode for Qwen3-family chat templates
    template_str = str(getattr(tokenizer, "chat_template", "") or "")
    name_or_path = str(getattr(tokenizer, "name_or_path", "") or "").lower()
    if "enable_thinking" in template_str or "qwen3" in name_or_path:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def has_repetition_loop(text: str, n: int = 8, min_repeats: int = 4) -> bool:
    """Detect repetitive generation loops where an n-gram appears >= `min_repeats` times."""
    words = text.split()
    if len(words) < n * min_repeats:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if counts[gram] >= min_repeats:
            return True
    return False


class MemoryTracker:
    """Track Peak CPU RAM (RSS via psutil) and Peak GPU VRAM (allocated/reserved)."""

    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.peak_rss_bytes = 0
        self.sample()

    def sample(self) -> float:
        rss = self._proc.memory_info().rss
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss
        return rss / (1024 ** 2)

    @property
    def peak_rss_mb(self) -> float:
        self.sample()
        return self.peak_rss_bytes / (1024 ** 2)

    @staticmethod
    def gpu_peaks_mb() -> tuple[float, float]:
        if not torch.cuda.is_available():
            return 0.0, 0.0
        alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        resv = torch.cuda.max_memory_reserved() / (1024 ** 2)
        return alloc, resv


def _checkpoint_path(input_path: Path, output_path: Path) -> Path:
    key = f"{input_path.resolve()}|{output_path.resolve()}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return output_path.parent / f"{output_path.name}.{digest}.tmp.jsonl"


# ---------------------------------------------------------------------------
# Model loading (offline, CUDA FP16+SDPA / CPU FP32 fallback / optional 4-bit)
# ---------------------------------------------------------------------------

def _load_slm(model_dir: Path, cfg: dict[str, Any], mem: MemoryTracker) -> tuple[Any, Any, torch.device, bool]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    loaded_4bit = False

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024 ** 3)
        attn_impl = cfg.get("attn_implementation", "sdpa")
        dtype_name = str(cfg.get("dtype", "float16")).lower()
        target_dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16

        # Only consider 4-bit if free VRAM is genuinely tight (< 4.0 GB for 1.5B FP16)
        if free_gb < 4.0:
            try:
                from transformers import BitsAndBytesConfig

                print(f"[INFO] Free VRAM is {free_gb:.2f} GB (< 4.0 GB); attempting 4-bit NF4 load.")
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_dir),
                    quantization_config=bnb_cfg,
                    device_map="auto",
                    attn_implementation=attn_impl,
                    local_files_only=True,
                )
                loaded_4bit = True
                device = torch.device("cuda")
            except Exception as exc:
                print(f"[WARN] 4-bit fallback unavailable ({exc}); loading FP16 on CUDA.")
                model = None
        else:
            model = None

        if model is None:
            load_kwargs: dict[str, Any] = {
                "attn_implementation": attn_impl,
                "local_files_only": True,
            }
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_dir), dtype=target_dtype, **load_kwargs
                )
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_dir), torch_dtype=target_dtype, **load_kwargs
                )
            device = torch.device("cuda")
            model.to(device)
    else:
        print("[INFO] CUDA not available; falling back to CPU float32.")
        load_kwargs = {"local_files_only": True}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), dtype=torch.float32, **load_kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), torch_dtype=torch.float32, **load_kwargs
            )
        device = torch.device("cpu")
        model.to(device)

    model.eval()
    # Clean sampling config fields to prevent warnings during greedy decoding
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
        if tokenizer.pad_token_id is not None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id

    mem.sample()
    return model, tokenizer, device, loaded_4bit


def _load_nmt(model_dir: Path, cfg: dict[str, Any], direction: str, mem: MemoryTracker) -> tuple[Any, Any, torch.device]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    subdir = cfg.get(direction, {}).get("model_subdir", direction)
    sub_path = model_dir / subdir
    tokenizer = AutoTokenizer.from_pretrained(str(sub_path), local_files_only=True)
    use_cuda = torch.cuda.is_available()
    target_dtype = torch.float16 if use_cuda else torch.float32
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(sub_path), dtype=target_dtype, local_files_only=True
        )
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(sub_path), torch_dtype=target_dtype, local_files_only=True
        )
    device = torch.device("cuda" if use_cuda else "cpu")
    model.to(device)
    model.eval()
    mem.sample()
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# Batched SLM generation with OOM halving & anti-repetition retry/split
# ---------------------------------------------------------------------------

def _supports_logits_to_keep(model: Any) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "logits_to_keep" in sig.parameters
    except (TypeError, ValueError):
        return False


def _generate_batch_raw(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    prompts: list[str],
    max_new_tokens: int,
    repetition_penalty: float,
    use_logits_to_keep: bool,
    stats: dict[str, Any],
) -> list[tuple[str, int]]:
    """Run greedy left-padded generation for a batch with recursive OOM halving."""
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=False,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    input_width = enc["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if repetition_penalty and repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if use_logits_to_keep:
        gen_kwargs["logits_to_keep"] = 1

    try:
        with torch.inference_mode():
            try:
                out_ids = model.generate(**enc, **gen_kwargs)
            except TypeError:
                if "logits_to_keep" in gen_kwargs:
                    gen_kwargs.pop("logits_to_keep")
                    out_ids = model.generate(**enc, **gen_kwargs)
                else:
                    raise
    except torch.cuda.OutOfMemoryError:
        del enc
        torch.cuda.empty_cache()
        if len(prompts) <= 1:
            raise
        stats["oom_fallbacks"] += 1
        mid = len(prompts) // 2
        left = _generate_batch_raw(
            model, tokenizer, device, prompts[:mid],
            max_new_tokens, repetition_penalty, use_logits_to_keep, stats,
        )
        right = _generate_batch_raw(
            model, tokenizer, device, prompts[mid:],
            max_new_tokens, repetition_penalty, use_logits_to_keep, stats,
        )
        return left + right

    gen_slice = out_ids[:, input_width:]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    results: list[tuple[str, int]] = []
    for row_ids in gen_slice:
        ids_list = row_ids.tolist()
        # Count generated tokens up to first EOS (inclusive if present) or excluding trailing pad
        trimmed: list[int] = []
        for tid in ids_list:
            if tid == eos_id:
                break
            if pad_id is not None and tid == pad_id and not trimmed:
                continue
            trimmed.append(tid)
        # Exclude trailing pad tokens if eos wasn't hit
        while trimmed and pad_id is not None and trimmed[-1] == pad_id:
            trimmed.pop()
        text = tokenizer.decode(trimmed, skip_special_tokens=True)
        results.append((text, len(trimmed)))

    del enc, out_ids, gen_slice
    return results


def _make_prompt_for_chunk(
    chunk_text: str,
    direction: str,
    tokenizer: Any,
    glossary_data: dict[str, Any] | None,
    max_glossary_items: int,
) -> tuple[str, int, int]:
    """Return `(formatted_prompt, prompt_token_len, source_token_len)`."""
    gloss_pairs = None
    if glossary_data is not None and HAS_TV1_GLOSSARY and _tv1_match_glossary is not None:
        gloss_pairs = _tv1_match_glossary(
            chunk_text,
            direction,
            glossary_data,
            max_items=max_glossary_items,
        )
    messages = build_messages(chunk_text, direction, glossary_pairs=gloss_pairs)
    prompt = format_prompt(tokenizer, messages, add_generation_prompt=True)
    prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    src_len = len(tokenizer.encode(chunk_text, add_special_tokens=False))
    return prompt, prompt_len, src_len


def _retry_single_chunk(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    chunk_text: str,
    src_tokens: int,
    direction: str,
    dir_cfg: dict[str, Any],
    glossary_data: dict[str, Any] | None,
    use_logits_to_keep: bool,
    stats: dict[str, Any],
) -> tuple[str, int]:
    """Retry a looping/capped chunk with repetition_penalty, then split in half if needed."""
    stats["repetition_retries"] += 1
    retry_pen = float(dir_cfg.get("repetition_retry_penalty", 1.1))
    length_ratio = float(dir_cfg["length_ratio"])
    extra_tokens = int(dir_cfg["extra_tokens"])
    cap = int(dir_cfg["max_new_tokens_cap"])
    max_gloss = int(dir_cfg.get("max_glossary_items", 15))

    prompt, _, _ = _make_prompt_for_chunk(chunk_text, direction, tokenizer, glossary_data, max_gloss)
    max_new = min(cap, max(32, int(src_tokens * length_ratio) + extra_tokens))
    text, gen_len = _generate_batch_raw(
        model, tokenizer, device, [prompt], max_new, retry_pen, use_logits_to_keep, stats
    )[0]

    still_bad = (gen_len >= max_new - 1) or has_repetition_loop(text)
    if still_bad and src_tokens > 128:
        sub_budget = max(128, src_tokens // 2)
        sub_chunks = split_markdown_chunks(chunk_text, tokenizer=tokenizer, max_chunk_tokens=sub_budget)
        if len(sub_chunks) > 1:
            translated_subs: list[dict[str, Any]] = []
            total_sub_gen = 0
            for sc in sub_chunks:
                sp, _, s_src = _make_prompt_for_chunk(
                    sc["text"], direction, tokenizer, glossary_data, max_gloss
                )
                s_max_new = min(cap, max(32, int(s_src * length_ratio) + extra_tokens))
                s_txt, s_gen = _generate_batch_raw(
                    model, tokenizer, device, [sp], s_max_new, retry_pen, use_logits_to_keep, stats
                )[0]
                s_clean, _ = postprocess_translation(s_txt, sc["text"], direction)
                translated_subs.append({**sc, "text": s_clean})
                total_sub_gen += s_gen
            return reconstruct_markdown(translated_subs), total_sub_gen

    return text, gen_len


def _translate_group_slm(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    docs: list[tuple[int, str]],
    direction: str,
    dir_cfg: dict[str, Any],
    glossary_data: dict[str, Any] | None,
    use_logits_to_keep: bool,
    mem: MemoryTracker,
    stats: dict[str, Any],
    pbar: tqdm,
) -> dict[int, str]:
    """Translate a group of `(row_idx, source_text)` docs for one direction."""
    if not docs:
        return {}

    max_chunk_tokens = int(dir_cfg["max_chunk_tokens"])
    max_batch_tokens = int(dir_cfg["max_batch_tokens"])
    max_batch_size = max(1, int(dir_cfg["max_batch_size"]))
    length_ratio = float(dir_cfg["length_ratio"])
    extra_tokens = int(dir_cfg["extra_tokens"])
    cap = int(dir_cfg["max_new_tokens_cap"])
    rep_pen = float(dir_cfg.get("repetition_penalty", 1.0))
    max_gloss = int(dir_cfg.get("max_glossary_items", 15))

    doc_chunks: dict[int, list[dict[str, Any]]] = {}
    tasks: list[dict[str, Any]] = []

    for row_idx, src_text in docs:
        chunks = split_markdown_chunks(src_text, tokenizer=tokenizer, max_chunk_tokens=max_chunk_tokens)
        doc_chunks[row_idx] = chunks
        for c in chunks:
            prompt, prompt_len, src_len = _make_prompt_for_chunk(
                c["text"], direction, tokenizer, glossary_data, max_gloss
            )
            tasks.append(
                {
                    "row_idx": row_idx,
                    "chunk": c,
                    "prompt": prompt,
                    "prompt_len": prompt_len,
                    "src_len": src_len,
                }
            )

    # Sort by prompt length for minimal left-padding waste
    tasks.sort(key=lambda t: t["prompt_len"])

    # Form Dynamic Token-Budget batches
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max_len = 0
    for task in tasks:
        cand_max = max(cur_max_len, task["prompt_len"])
        if cur and (
            len(cur) >= max_batch_size
            or (len(cur) + 1) * cand_max > max_batch_tokens
        ):
            batches.append(cur)
            cur = [task]
            cur_max_len = task["prompt_len"]
        else:
            cur.append(task)
            cur_max_len = cand_max
    if cur:
        batches.append(cur)

    translated_map: dict[tuple[int, int], dict[str, Any]] = {}
    for batch in batches:
        max_src = max(t["src_len"] for t in batch)
        max_new = min(cap, max(32, int(max_src * length_ratio) + extra_tokens))
        prompts = [t["prompt"] for t in batch]

        outputs = _generate_batch_raw(
            model, tokenizer, device, prompts, max_new, rep_pen, use_logits_to_keep, stats
        )

        for task, (raw_text, gen_len) in zip(batch, outputs):
            stats["total_batches_items"] = stats.get("total_batches_items", 0) + 1
            if gen_len >= max_new - 1 or has_repetition_loop(raw_text):
                raw_text, gen_len = _retry_single_chunk(
                    model, tokenizer, device,
                    task["chunk"]["text"], task["src_len"],
                    direction, dir_cfg, glossary_data, use_logits_to_keep, stats,
                )

            cleaned, warnings = postprocess_translation(raw_text, task["chunk"]["text"], direction)
            if warnings:
                stats["postprocess_warnings"] += len(warnings)
            stats["total_gen_tokens"] += gen_len
            stats[f"{direction}_gen_tokens"] += gen_len

            c = task["chunk"]
            translated_map[(task["row_idx"], c["chunk_id"])] = {**c, "text": cleaned}
            pbar.update(1)

        stats["num_batches"] += 1
        mem.sample()

    rebuilt: dict[int, str] = {}
    for row_idx, chunks in doc_chunks.items():
        ordered_translated = [translated_map[(row_idx, c["chunk_id"])] for c in chunks]
        rebuilt[row_idx] = normalize_nfc(reconstruct_markdown(ordered_translated))
    return rebuilt


# ---------------------------------------------------------------------------
# Dual-NMT fallback runner (sequential model load per direction)
# ---------------------------------------------------------------------------

def _translate_column_nmt(
    model_dir: Path,
    cfg: dict[str, Any],
    docs: list[tuple[int, str]],
    direction: str,
    mem: MemoryTracker,
    stats: dict[str, Any],
) -> dict[int, str]:
    if not docs:
        return {}
    model, tokenizer, device = _load_nmt(model_dir, cfg, direction, mem)
    dir_cfg = cfg.get(direction, {})
    max_chunk = int(dir_cfg.get("max_chunk_tokens", 256))
    max_bs = max(1, int(dir_cfg.get("max_batch_size", 16)))

    results: dict[int, str] = {}
    for row_idx, src_text in tqdm(docs, desc=f"NMT {direction}"):
        chunks = split_markdown_chunks(src_text, tokenizer=tokenizer, max_chunk_tokens=max_chunk)
        out_chunks: list[dict[str, Any]] = []
        for i in range(0, len(chunks), max_bs):
            sub = chunks[i : i + max_bs]
            enc = tokenizer(
                [c["text"] for c in sub],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_chunk,
            ).to(device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max(64, int(max_chunk * 1.6)), num_beams=1)
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for c, d_txt, g_row in zip(sub, decoded, gen):
                cleaned, warnings = postprocess_translation(d_txt, c["text"], direction)
                if warnings:
                    stats["postprocess_warnings"] += len(warnings)
                n_tok = int(g_row.numel())
                stats["total_gen_tokens"] += n_tok
                stats[f"{direction}_gen_tokens"] += n_tok
                out_chunks.append({**c, "text": cleaned})
            mem.sample()
        results[row_idx] = normalize_nfc(reconstruct_markdown(out_chunks))

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Main CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline bidirectional En-Vi legal document translation CLI."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input CSV path (UTF-8).")
    parser.add_argument("--model_dir", type=Path, required=True, help="Local model directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions CSV path.")
    parser.add_argument("--config", type=Path, default=None, help="Optional inference_config.json path.")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional static glossary JSON path.")
    parser.add_argument("--no_glossary", action="store_true", help="Disable static glossary injection.")
    parser.add_argument("--resume", action="store_true", help="Resume from matching hashed temp checkpoint.")
    parser.add_argument("--max_chunk_tokens", type=int, default=None, help="Override max_chunk_tokens for both directions.")
    parser.add_argument("--max_batch_tokens", type=int, default=None, help="Override max_batch_tokens for both directions.")
    parser.add_argument("--max_batch_size", type=int, default=None, help="Override max_batch_size for both directions.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of input rows.")
    parser.add_argument("--metrics_out", type=Path, default=None, help="Optional JSON path to save performance metrics.")
    args = parser.parse_args()

    t_wall_start = time.perf_counter()
    mem = MemoryTracker()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    cfg, cfg_source = load_inference_config(args.model_dir, args.config)
    for d in ("en2vi", "vi2en"):
        if args.max_chunk_tokens is not None:
            cfg[d]["max_chunk_tokens"] = args.max_chunk_tokens
        if args.max_batch_tokens is not None:
            cfg[d]["max_batch_tokens"] = args.max_batch_tokens
        if args.max_batch_size is not None:
            cfg[d]["max_batch_size"] = args.max_batch_size

    # Load input CSV safely (preserving leading zeros & literal "NA" strings)
    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        dtype={"sample_id": str},
        keep_default_na=False,
    )
    if "sample_id" not in df.columns:
        raise ValueError(f"Input CSV missing required column 'sample_id': {list(df.columns)}")
    has_en_col = "english_markdown" in df.columns
    has_vi_col = "vietnamese_markdown" in df.columns
    if not (has_en_col or has_vi_col):
        raise ValueError(
            "Input CSV must contain at least one of 'english_markdown' or 'vietnamese_markdown'."
        )
    if args.limit is not None:
        df = df.iloc[: args.limit].reset_index(drop=True)

    n_docs = len(df)
    sample_ids = df["sample_id"].astype(str).tolist()
    en_texts = [normalize_nfc(s) for s in df["english_markdown"]] if has_en_col else [""] * n_docs
    vi_texts = [normalize_nfc(s) for s in df["vietnamese_markdown"]] if has_vi_col else [""] * n_docs

    # Optional static glossary loading
    glossary_data: dict[str, Any] | None = None
    gloss_path = args.glossary if args.glossary is not None else (REPO_ROOT / "data" / "glossary" / "legal_glossary.json")
    if not args.no_glossary and HAS_TV1_GLOSSARY and _tv1_load_glossary is not None and gloss_path.is_file():
        glossary_data = _tv1_load_glossary(str(gloss_path))
        print(f"[INFO] Loaded static glossary from {gloss_path}")
    else:
        print("[INFO] Static glossary: OFF (not provided or not yet available)")
    print(f"[INFO] Prompt builder: {'src.prompt_builder (TV2)' if HAS_TV2_PROMPT_BUILDER else 'fallback contract wrapper'}")
    print(f"[INFO] Config source : {cfg_source}")

    # Safe hashed temp checkpointing (DEFAULT: --resume OFF)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = _checkpoint_path(args.input, args.output)
    cached_records: dict[int, tuple[str, str]] = {}
    if args.resume and tmp_ckpt.is_file():
        with tmp_ckpt.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                idx = int(rec["row_idx"])
                if 0 <= idx < n_docs and rec.get("sample_id") == sample_ids[idx]:
                    cached_records[idx] = (rec.get("vi_prediction", ""), rec.get("en_prediction", ""))
        print(f"[INFO] Resumed {len(cached_records)}/{n_docs} docs from {tmp_ckpt}")
    elif tmp_ckpt.is_file():
        tmp_ckpt.unlink()

    vi_preds = [""] * n_docs
    en_preds = [""] * n_docs
    for idx, (vp, ep) in cached_records.items():
        vi_preds[idx] = vp
        en_preds[idx] = ep

    pending_indices = [i for i in range(n_docs) if i not in cached_records]

    stats: dict[str, Any] = {
        "architecture": cfg.get("architecture", "single_bidirectional_slm"),
        "docs_total": n_docs,
        "docs_processed": len(pending_indices),
        "total_gen_tokens": 0,
        "en2vi_gen_tokens": 0,
        "vi2en_gen_tokens": 0,
        "num_batches": 0,
        "oom_fallbacks": 0,
        "repetition_retries": 0,
        "postprocess_warnings": 0,
        "max_batch_tokens": cfg["en2vi"]["max_batch_tokens"],
        "max_batch_size": cfg["en2vi"]["max_batch_size"],
    }

    arch = cfg.get("architecture", "single_bidirectional_slm")
    t_infer_start = time.perf_counter()

    if arch == "dual_nmt":
        en_docs = [(i, en_texts[i]) for i in pending_indices if en_texts[i].strip()]
        vi_docs = [(i, vi_texts[i]) for i in pending_indices if vi_texts[i].strip()]
        t_infer_start = time.perf_counter()
        en2vi_out = _translate_column_nmt(args.model_dir, cfg, en_docs, "en2vi", mem, stats)
        vi2en_out = _translate_column_nmt(args.model_dir, cfg, vi_docs, "vi2en", mem, stats)
        for i, txt in en2vi_out.items():
            vi_preds[i] = txt
        for i, txt in vi2en_out.items():
            en_preds[i] = txt
        device_label = "cuda" if torch.cuda.is_available() else "cpu"
        loaded_4bit = False
    else:
        model, tokenizer, device, loaded_4bit = _load_slm(args.model_dir, cfg, mem)
        device_label = str(device)
        use_l2k = bool(cfg["en2vi"].get("logits_to_keep", 1)) and _supports_logits_to_keep(model)
        print(
            f"[INFO] Loaded SLM on {device_label} "
            f"(4bit={loaded_4bit}, sdpa={cfg.get('attn_implementation')}, logits_to_keep={use_l2k}, "
            f"max_batch_tokens={cfg['en2vi']['max_batch_tokens']}, max_batch_size={cfg['en2vi']['max_batch_size']})"
        )

        # Pre-count chunks for accurate progress bar
        t_infer_start = time.perf_counter()
        total_chunks_est = 0
        for i in pending_indices:
            if en_texts[i].strip():
                total_chunks_est += len(
                    split_markdown_chunks(en_texts[i], tokenizer=tokenizer, max_chunk_tokens=cfg["en2vi"]["max_chunk_tokens"])
                )
            if vi_texts[i].strip():
                total_chunks_est += len(
                    split_markdown_chunks(vi_texts[i], tokenizer=tokenizer, max_chunk_tokens=cfg["vi2en"]["max_chunk_tokens"])
                )

        with tqdm(total=total_chunks_est, desc="Translating chunks", unit="chunk") as pbar:
            for g_start in range(0, len(pending_indices), CHECKPOINT_GROUP_SIZE):
                group_idxs = pending_indices[g_start : g_start + CHECKPOINT_GROUP_SIZE]
                en_docs = [(i, en_texts[i]) for i in group_idxs if en_texts[i].strip()]
                vi_docs = [(i, vi_texts[i]) for i in group_idxs if vi_texts[i].strip()]

                if en_docs:
                    en2vi_out = _translate_group_slm(
                        model, tokenizer, device, en_docs, "en2vi", cfg["en2vi"],
                        glossary_data, use_l2k, mem, stats, pbar,
                    )
                    for i, txt in en2vi_out.items():
                        vi_preds[i] = txt

                if vi_docs:
                    vi2en_out = _translate_group_slm(
                        model, tokenizer, device, vi_docs, "vi2en", cfg["vi2en"],
                        glossary_data, use_l2k, mem, stats, pbar,
                    )
                    for i, txt in vi2en_out.items():
                        en_preds[i] = txt

                # Flush temporary checkpoint for this group
                with tmp_ckpt.open("a", encoding="utf-8") as fh:
                    for i in group_idxs:
                        fh.write(
                            json.dumps(
                                {
                                    "row_idx": i,
                                    "sample_id": sample_ids[i],
                                    "vi_prediction": vi_preds[i],
                                    "en_prediction": en_preds[i],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                mem.sample()

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_end = time.perf_counter()
    infer_sec = max(1e-6, t_end - t_infer_start)
    wall_sec = max(1e-6, t_end - t_wall_start)
    tok_per_sec = stats["total_gen_tokens"] / infer_sec
    sec_per_doc = infer_sec / max(1, stats["docs_processed"])
    peak_vram_alloc_mb, peak_vram_resv_mb = mem.gpu_peaks_mb()
    peak_ram_mb = mem.peak_rss_mb
    est_public_hours = (PUBLIC_TEST_REF_TOKENS / tok_per_sec / 3600.0) if tok_per_sec > 0 else 0.0

    # Write final output CSV cleanly
    out_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "vi_prediction": vi_preds,
            "en_prediction": en_preds,
        },
        columns=OUTPUT_COLS,
    )
    out_df.to_csv(
        args.output,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )

    # Always remove temporary checkpoint after successful output write
    if tmp_ckpt.is_file():
        tmp_ckpt.unlink()

    metrics = {
        **stats,
        "device": device_label,
        "loaded_4bit": loaded_4bit,
        "wall_sec": round(wall_sec, 2),
        "inference_sec": round(infer_sec, 2),
        "tokens_per_sec": round(tok_per_sec, 2),
        "sec_per_doc": round(sec_per_doc, 2),
        "est_public_50docs_hours": round(est_public_hours, 2),
        "peak_vram_allocated_mb": round(peak_vram_alloc_mb, 1),
        "peak_vram_reserved_mb": round(peak_vram_resv_mb, 1),
        "peak_cpu_ram_mb": round(peak_ram_mb, 1),
    }

    print("\n=== INFERENCE SUMMARY ===")
    print(f"  Output         : {args.output} ({len(out_df)} rows)")
    print(f"  Device         : {device_label} (4bit={loaded_4bit})")
    print(f"  Batch config   : max_batch_tokens={stats['max_batch_tokens']}, max_batch_size={stats['max_batch_size']}")
    print(f"  Gen tokens     : {stats['total_gen_tokens']:,} (en2vi={stats['en2vi_gen_tokens']:,}, vi2en={stats['vi2en_gen_tokens']:,})")
    print(f"  Inference time : {infer_sec:.2f}s (wall={wall_sec:.2f}s, {sec_per_doc:.2f}s/doc)")
    print(f"  Throughput     : {tok_per_sec:.2f} tok/s")
    print(f"  Est public 50d : {est_public_hours:.2f} hours (for {PUBLIC_TEST_REF_TOKENS:,} output tokens)")
    print(f"  Peak VRAM      : alloc={peak_vram_alloc_mb:.1f} MB | reserved={peak_vram_resv_mb:.1f} MB")
    print(f"  Peak CPU RAM   : {peak_ram_mb:.1f} MB (psutil RSS)")
    print(f"  OOM / Retries  : oom={stats['oom_fallbacks']} | rep_retries={stats['repetition_retries']} | warnings={stats['postprocess_warnings']}")

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
