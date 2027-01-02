"""Download public Hugging Face model checkpoint(s) into `./models/` and verify <= 3B params.

Supports both architectures from `config/inference_config.json`:
- `single_bidirectional_slm` (default): single causal LM downloaded directly into `--output_dir`
- `dual_nmt`: two seq2seq models downloaded into `<output_dir>/en2vi` and `<output_dir>/vi2en`
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

MAX_PARAMS = 3_000_000_000
DEFAULT_REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORE_PATTERNS = ["*.msgpack", "*.h5", "flax_model*", "tf_model*", "original/*"]
TOKENIZER_CANDIDATES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "spiece.model",
    "sentencepiece.bpe.model",
)


def _load_model_cpu_fp16(model_dir: Path, arch: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

    cls = AutoModelForSeq2SeqLM if arch == "dual_nmt" else AutoModelForCausalLM
    try:
        return cls.from_pretrained(
            str(model_dir),
            dtype=torch.float16,
            device_map="cpu",
            local_files_only=True,
        )
    except TypeError:
        # Compatibility fallback for transformers 4.x
        return cls.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float16,
            device_map="cpu",
            local_files_only=True,
        )


def _dir_stats(model_dir: Path) -> tuple[int, float]:
    files = [p for p in model_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
    total_bytes = sum(p.stat().st_size for p in files)
    return len(files), total_bytes / (1024 ** 3)


def verify_model_dir(model_dir: Path, arch: str = "single_bidirectional_slm", repo_id: str = "") -> int:
    """Verify required local files, offline loadability, and `total_params <= 3_000_000_000`."""
    from transformers import AutoConfig, AutoTokenizer

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")

    has_tokenizer = any((model_dir / name).is_file() for name in TOKENIZER_CANDIDATES)
    if not has_tokenizer:
        raise FileNotFoundError(f"Missing tokenizer files in {model_dir}")

    has_weights = any(model_dir.glob("*.safetensors")) or any(model_dir.glob("*.bin"))
    if not has_weights:
        raise FileNotFoundError(f"Missing model weight files (*.safetensors / *.bin) in {model_dir}")

    _ = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    _ = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    model = _load_model_cpu_fp16(model_dir, arch)
    n_params = sum(p.numel() for p in model.parameters())
    del model
    gc.collect()

    n_files, size_gb = _dir_stats(model_dir)
    if n_params > MAX_PARAMS:
        raise ValueError(
            f"Model {repo_id or model_dir} exceeds 3B parameter limit: "
            f"{n_params:,} > {MAX_PARAMS:,}"
        )

    print(
        f"[OK] Verified {repo_id or model_dir.name}\n"
        f"     dir    : {model_dir}\n"
        f"     arch   : {arch}\n"
        f"     params : {n_params:,} ({n_params / 1e9:.2f}B <= 3.00B)\n"
        f"     files  : {n_files} ({size_gb:.2f} GB)"
    )
    return n_params


def download_single_repo(
    repo_id: str,
    target_dir: Path,
    arch: str,
    revision: str | None = None,
    skip_verify: bool = False,
    max_retries: int = 6,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {target_dir} ...")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                revision=revision,
                ignore_patterns=IGNORE_PATTERNS,
                max_workers=2,
            )
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if attempt >= max_retries:
                raise
            wait_s = min(10, 2 * attempt)
            print(
                f"[WARN] Download attempt {attempt}/{max_retries} failed ({type(exc).__name__}: {exc}). "
                f"Retrying in {wait_s}s..."
            )
            time.sleep(wait_s)
    if last_err is not None:
        raise last_err
    if not skip_verify:
        verify_model_dir(target_dir, arch=arch, repo_id=repo_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public Hugging Face model checkpoint(s) into ./models/ and verify <= 3B params."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "inference_config.json",
        help="Path to inference_config.json (default: config/inference_config.json).",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default=None,
        help="Override Hugging Face repo ID (downloads single model directly into --output_dir).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="Local target directory (default: ./models).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional Hugging Face git revision (branch, tag, or commit).",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip offline loading and parameter-count verification.",
    )
    args = parser.parse_args()

    if args.repo_id:
        download_single_repo(
            repo_id=args.repo_id,
            target_dir=args.output_dir,
            arch="single_bidirectional_slm",
            revision=args.revision,
            skip_verify=args.skip_verify,
        )
        return

    if args.config.is_file():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        arch = cfg.get("architecture", "single_bidirectional_slm")
        if arch == "dual_nmt":
            for direction in ("en2vi", "vi2en"):
                sub_cfg = cfg.get(direction, {})
                repo_id = sub_cfg.get("model_repo_id")
                if not repo_id:
                    raise ValueError(f"Missing {direction}.model_repo_id in {args.config}")
                subdir = sub_cfg.get("model_subdir", direction)
                download_single_repo(
                    repo_id=repo_id,
                    target_dir=args.output_dir / subdir,
                    arch="dual_nmt",
                    revision=args.revision,
                    skip_verify=args.skip_verify,
                )
            return

        repo_id = cfg.get("model_repo_id")
        if not repo_id or "<" in repo_id:
            raise ValueError(
                f"Invalid model_repo_id ({repo_id!r}) in {args.config}. "
                "Update config or pass --repo_id explicitly."
            )
        download_single_repo(
            repo_id=repo_id,
            target_dir=args.output_dir,
            arch=arch,
            revision=args.revision,
            skip_verify=args.skip_verify,
        )
        return

    print(f"Config not found at {args.config}; falling back to default base model: {DEFAULT_REPO_ID}")
    download_single_repo(
        repo_id=DEFAULT_REPO_ID,
        target_dir=args.output_dir,
        arch="single_bidirectional_slm",
        revision=args.revision,
        skip_verify=args.skip_verify,
    )


if __name__ == "__main__":
    main()
