"""Unit & integration tests for `src/eval.py`."""

from __future__ import annotations

import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\79df2c4f-7a6d-4c07-aed1-7a0ac18705ea\scratch")
VAL_FAST = ROOT / "data" / "splits" / "val_fast.csv"


def _run_eval(cli_args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(ROOT / "src" / "eval.py"), *cli_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise AssertionError(f"eval.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def test_perfect_match_and_nfc() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ref_df = pd.read_csv(VAL_FAST, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    # Intentionally corrupt predictions to NFD to verify NFC normalization in eval.py
    pred_df = pd.DataFrame(
        {
            "sample_id": ref_df["sample_id"],
            "vi_prediction": ref_df["vietnamese_markdown"].map(lambda s: unicodedata.normalize("NFD", s)),
            "en_prediction": ref_df["english_markdown"].map(lambda s: unicodedata.normalize("NFD", s)),
        }
    )
    pred_path = SCRATCH / "eval_test_perfect_nfd.csv"
    out_json = SCRATCH / "eval_test_perfect.json"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8", lineterminator="\n")

    _run_eval(["--pred", str(pred_path), "--ref", str(VAL_FAST), "--output", str(out_json)])
    data = json.loads(out_json.read_text(encoding="utf-8"))

    assert data["matched_docs"] == 21
    en2vi = data["directions"]["en2vi"]
    vi2en = data["directions"]["vi2en"]
    assert en2vi["sacrebleu_13a"]["score"] >= 99.99, en2vi["sacrebleu_13a"]
    assert en2vi["sacrebleu_intl"]["score"] >= 99.99, en2vi["sacrebleu_intl"]
    assert en2vi["chrf_pp"]["score"] >= 99.99, en2vi["chrf_pp"]
    assert en2vi["sacrebleu_13a"]["signature"]
    assert en2vi["sacrebleu_intl"]["signature"]
    assert en2vi["chrf_pp"]["signature"]
    assert len(en2vi["per_domain"]) == 7

    assert vi2en["sacrebleu_13a"]["score"] >= 99.99, vi2en["sacrebleu_13a"]
    assert vi2en["chrf_pp"]["score"] >= 99.99, vi2en["chrf_pp"]
    assert vi2en["sacrebleu_13a"]["signature"]
    assert len(vi2en["per_domain"]) == 7
    print("[PASS] test_perfect_match_and_nfc")


def test_single_direction_skip() -> None:
    ref_df = pd.read_csv(VAL_FAST, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    pred_df = pd.DataFrame(
        {
            "sample_id": ref_df["sample_id"],
            "vi_prediction": ref_df["vietnamese_markdown"],
            "en_prediction": [""] * len(ref_df),
        }
    )
    pred_path = SCRATCH / "eval_test_en_only.csv"
    out_json = SCRATCH / "eval_test_en_only.json"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8", lineterminator="\n")

    _run_eval(["--pred", str(pred_path), "--ref", str(VAL_FAST), "--output", str(out_json)])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["directions"]["en2vi"] is not None
    assert data["directions"]["vi2en"] is None
    print("[PASS] test_single_direction_skip")


def test_real_step4_benchmark_eval() -> None:
    pred_path = SCRATCH / "out_batched_512.csv"
    metrics_path = SCRATCH / "metrics_batched_512.json"
    if not (pred_path.is_file() and metrics_path.is_file()):
        print("[SKIP] test_real_step4_benchmark_eval (missing scratch benchmark files)")
        return

    out_json = SCRATCH / "eval_step4_zeroshot.json"
    _run_eval(
        [
            "--pred", str(pred_path),
            "--ref", str(VAL_FAST),
            "--metrics_json", str(metrics_path),
            "--output", str(out_json),
        ]
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["matched_docs"] == 2
    assert "performance" in data
    assert data["performance"]["peak_vram_reserved_mb"] > 0
    en2vi = data["directions"]["en2vi"]
    vi2en = data["directions"]["vi2en"]
    print(
        "[PASS] test_real_step4_benchmark_eval | "
        f"en2vi 13a={en2vi['sacrebleu_13a']['score']:.2f}, intl={en2vi['sacrebleu_intl']['score']:.2f}, chrF++={en2vi['chrf_pp']['score']:.2f} | "
        f"vi2en 13a={vi2en['sacrebleu_13a']['score']:.2f}, chrF++={vi2en['chrf_pp']['score']:.2f} | "
        f"tok/s={data['performance']['tokens_per_sec']}"
    )


def test_blind_rubric_export() -> None:
    ref_df = pd.read_csv(VAL_FAST, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    sys_a_path = SCRATCH / "eval_test_sys_alpha.csv"
    sys_b_path = SCRATCH / "eval_test_sys_beta.csv"
    pd.DataFrame(
        {
            "sample_id": ref_df["sample_id"],
            "vi_prediction": ref_df["vietnamese_markdown"],
            "en_prediction": ref_df["english_markdown"],
        }
    ).to_csv(sys_a_path, index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(
        {
            "sample_id": ref_df["sample_id"],
            "vi_prediction": ref_df["vietnamese_markdown"].map(lambda s: s[: max(1, len(s) // 2)]),
            "en_prediction": ref_df["english_markdown"].map(lambda s: s[: max(1, len(s) // 2)]),
        }
    ).to_csv(sys_b_path, index=False, encoding="utf-8", lineterminator="\n")

    out_csv = SCRATCH / "rubric_sheet_test.csv"
    _run_eval(
        [
            "--pred", str(sys_a_path),
            "--pred_b", str(sys_b_path),
            "--ref", str(VAL_FAST),
            "--export_rubric_samples", "14",
            "--excerpt_chars", "1500",
            "--seed", "42",
            "--output", str(out_csv),
        ]
    )

    sheet = pd.read_csv(out_csv, encoding="utf-8", dtype={"sample_id": str}, keep_default_na=False)
    assert len(sheet) == 28, len(sheet)
    assert (sheet["direction"].value_counts().to_dict()) == {"en2vi": 14, "vi2en": 14}
    assert sheet["domain"].nunique() == 7
    assert (sheet["domain"].value_counts() == 4).all()

    for col in ("Obligation_Rights", "Conditions_Exceptions", "Terminology", "Markdown_Preservation"):
        assert col in sheet.columns
        assert (sheet[col] == "").all(), f"Rubric score col {col} should be blank"

    for col in ("source_excerpt", "reference_excerpt", "candidate_translation"):
        assert (sheet[col].str.strip() != "").all(), f"Empty excerpt in {col}"

    raw_text = out_csv.read_text(encoding="utf-8")
    for leaked in ("system_a", "system_b", "eval_test_sys_alpha", "eval_test_sys_beta"):
        assert leaked not in raw_text, f"Blinding leaked '{leaked}' into rubric CSV!"

    key_path = out_csv.with_name(out_csv.name + ".key.json")
    assert key_path.is_file()
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(key) == 28
    sys_counts = pd.Series([v["system"] for v in key.values()]).value_counts().to_dict()
    assert sys_counts == {"system_a": 14, "system_b": 14}, sys_counts
    print("[PASS] test_blind_rubric_export | rows=28 (14x2), 7 domains x 4, zero blinding leaks")


if __name__ == "__main__":
    test_perfect_match_and_nfc()
    test_single_direction_skip()
    test_real_step4_benchmark_eval()
    test_blind_rubric_export()
    print("\nALL EVAL TESTS PASSED!")
