"""End-to-end edge-case & offline verification suite for `inference.py`.

Covers all 6 required `private.csv` mock scenarios plus `cwd`-independence,
default `--resume OFF` stale-checkpoint safety, and strict offline execution.

Usage (re-run on Day 8-9 against TV2's final Hugging Face checkpoint):
    python tests/test_inference_edge_cases.py --model_dir ./models
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
INFERENCE_SCRIPT = REPO_ROOT / "inference.py"
EXPECTED_COLS = ["sample_id", "vi_prediction", "en_prediction"]


def _read_out(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="utf-8",
        dtype={"sample_id": str},
        keep_default_na=False,
    )


def _assert_nfc(series: pd.Series, col: str) -> None:
    bad = sum(unicodedata.normalize("NFC", s) != s for s in series)
    assert bad == 0, f"Found {bad} non-NFC value(s) in {col}"


def _run_cli(
    input_csv: Path,
    model_dir: Path,
    output_csv: Path,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if extra_env:
        env.update(extra_env)
    cmd = [
        sys.executable,
        str(INFERENCE_SCRIPT),
        "--input", str(input_csv),
        "--model_dir", str(model_dir),
        "--output", str(output_csv),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"inference.py failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _write_csv(df: pd.DataFrame, path: Path, encoding: str = "utf-8") -> None:
    df.to_csv(path, index=False, encoding=encoding, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)


def test_1_mock_en_only(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_en_only.csv"
    out = tmp / "out_en_only.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["E1", "E2"],
                "english_markdown": [
                    "Article 1. The buyer shall pay within 30 days.",
                    "Article 2. This Decree takes effect from May 1, 2025.",
                ],
            }
        ),
        inp,
    )
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert res["sample_id"].tolist() == ["E1", "E2"]
    assert (res["vi_prediction"].str.strip() != "").all()
    assert (res["en_prediction"] == "").all()
    _assert_nfc(res["vi_prediction"], "vi_prediction")
    print("[PASS] test_1_mock_en_only")


def test_2_mock_vi_only_and_nfd(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_vi_only.csv"
    out = tmp / "out_vi_only.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["V1", "V2"],
                "vietnamese_markdown": [
                    unicodedata.normalize("NFD", "Điều 1. Bên mua phải thanh toán trong vòng 30 ngày."),
                    unicodedata.normalize("NFD", "Điều 2. Nghị định này có hiệu lực từ ngày 01 tháng 5 năm 2025."),
                ],
            }
        ),
        inp,
    )
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert res["sample_id"].tolist() == ["V1", "V2"]
    assert (res["vi_prediction"] == "").all()
    assert (res["en_prediction"].str.strip() != "").all()
    _assert_nfc(res["en_prediction"], "en_prediction")
    print("[PASS] test_2_mock_vi_only_and_nfd")


def test_3_mock_mixed_nan_and_literal_na(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_mixed_nan.csv"
    out = tmp / "out_mixed_nan.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["M1", "M2", "M3", "NA"],
                "english_markdown": [
                    "Article 1. Citizens have the right to appeal.",
                    "   ",
                    "",
                    "Article 3. Fines shall not exceed 5,000,000 VND.",
                ],
                "vietnamese_markdown": [
                    "",
                    "Điều 2. Tổ chức phải đăng ký trong 15 ngày.",
                    "",
                    "Điều 3. Mức phạt không được vượt quá 5.000.000 đồng.",
                ],
            }
        ),
        inp,
    )
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert res["sample_id"].tolist() == ["M1", "M2", "M3", "NA"], res["sample_id"].tolist()
    # M1: EN only
    assert res.loc[0, "vi_prediction"].strip() != "" and res.loc[0, "en_prediction"] == ""
    # M2: VI only
    assert res.loc[1, "vi_prediction"] == "" and res.loc[1, "en_prediction"].strip() != ""
    # M3: both empty
    assert res.loc[2, "vi_prediction"] == "" and res.loc[2, "en_prediction"] == ""
    # NA: literal ID preserved, both translated
    assert res.loc[3, "vi_prediction"].strip() != "" and res.loc[3, "en_prediction"].strip() != ""
    print("[PASS] test_3_mock_mixed_nan_and_literal_na")


def test_4_mock_multiline_md_and_pipe_table(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_multiline_md.csv"
    out = tmp / "out_multiline_md.csv"
    en_doc = (
        'Article 1. "Scope of application", including fees.\n\n'
        "| Item | Fee |\n"
        "| --- | --- |\n"
        "| A | 100 |"
    )
    vi_doc = (
        'Điều 1. "Phạm vi áp dụng", bao gồm lệ phí.\n\n'
        "| Mục | Phí |\n"
        "| --- | --- |\n"
        "| A | 100 |"
    )
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["ML1", "ML2"],
                "english_markdown": [en_doc, "Article 2. Second, \"quoted\" row.\nLine two."],
                "vietnamese_markdown": [vi_doc, "Điều 2. Dòng thứ hai, \"trích dẫn\".\nDòng hai."],
            }
        ),
        inp,
    )
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert len(res) == 2
    assert res["sample_id"].tolist() == ["ML1", "ML2"]
    assert (res["vi_prediction"].str.strip() != "").all()
    assert (res["en_prediction"].str.strip() != "").all()
    _assert_nfc(res["vi_prediction"], "vi_prediction")
    _assert_nfc(res["en_prediction"], "en_prediction")
    print("[PASS] test_4_mock_multiline_md_and_pipe_table")


def test_5_mock_extra_cols_reordered_bom(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_extra_cols.csv"
    out = tmp / "out_extra_cols.csv"
    df = pd.DataFrame(
        {
            "vietnamese_path": ["a/vi.md", "b/vi.md"],
            "english_markdown": [
                "Article 1. General rules apply.",
                "Article 2. Exceptions apply.",
            ],
            "category": ["Quyen_dan_su", "Bat_dong_san"],
            "sample_id": ["Quyen_dan_su/1", "Bat_dong_san/2"],
            "english_path": ["a/en.md", "b/en.md"],
            "vietnamese_markdown": [
                "Điều 1. Áp dụng quy định chung.",
                "Điều 2. Áp dụng trường hợp ngoại lệ.",
            ],
        }
    )
    _write_csv(df, inp, encoding="utf-8-sig")
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert res["sample_id"].tolist() == ["Quyen_dan_su/1", "Bat_dong_san/2"]
    assert (res["vi_prediction"].str.strip() != "").all()
    assert (res["en_prediction"].str.strip() != "").all()
    print("[PASS] test_5_mock_extra_cols_reordered_bom")


def test_6_mock_numeric_ids(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_numeric_ids.csv"
    out = tmp / "out_numeric_ids.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["001", "002", "0007"],
                "english_markdown": [
                    "Article 1. Rule one.",
                    "Article 2. Rule two.",
                    "Article 3. Rule three.",
                ],
            }
        ),
        inp,
    )
    _run_cli(inp, model_dir, out)
    res = _read_out(out)
    assert list(res.columns) == EXPECTED_COLS
    assert res["sample_id"].tolist() == ["001", "002", "0007"], res["sample_id"].tolist()
    assert (res["vi_prediction"].str.strip() != "").all()
    print("[PASS] test_6_mock_numeric_ids")


def test_7_cwd_independence_and_no_auto_resume(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_stale.csv"
    out = tmp / "out_stale.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["001"],
                "english_markdown": ["Article 1. Fresh translation required."],
            }
        ),
        inp,
    )
    # Plant a poisoned temp checkpoint matching inference.py's exact hash naming
    key = f"{inp.resolve()}|{out.resolve()}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    tmp_ckpt = out.parent / f"{out.name}.{digest}.tmp.jsonl"
    tmp_ckpt.write_text(
        json.dumps(
            {
                "row_idx": 0,
                "sample_id": "001",
                "vi_prediction": "POISONED_STALE_PREDICTION",
                "en_prediction": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Run from tmp dir (NOT repo root) with NO --resume flag
    _run_cli(inp, model_dir, out, cwd=tmp)
    res = _read_out(out)
    assert res["sample_id"].tolist() == ["001"]
    assert "POISONED_STALE_PREDICTION" not in res.loc[0, "vi_prediction"]
    assert res.loc[0, "vi_prediction"].strip() != ""
    leftovers = list(tmp.glob("*.tmp.jsonl"))
    assert len(leftovers) == 0, f"Leftover temp checkpoint(s): {leftovers}"
    print("[PASS] test_7_cwd_independence_and_no_auto_resume")


def test_8_strict_offline_execution(tmp: Path, model_dir: Path) -> None:
    inp = tmp / "mock_offline.csv"
    out = tmp / "out_offline.csv"
    _write_csv(
        pd.DataFrame(
            {
                "sample_id": ["OFF1"],
                "english_markdown": ["Article 1. No network calls allowed."],
            }
        ),
        inp,
    )
    offline_env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
    }
    _run_cli(inp, model_dir, out, extra_env=offline_env)
    res = _read_out(out)
    assert res["sample_id"].tolist() == ["OFF1"]
    assert res.loc[0, "vi_prediction"].strip() != ""
    print("[PASS] test_8_strict_offline_execution")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 8 edge-case & offline tests for inference.py.")
    parser.add_argument("--model_dir", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="legal_mt_mocks_") as td:
        tmp = Path(td)
        test_1_mock_en_only(tmp, model_dir)
        test_2_mock_vi_only_and_nfd(tmp, model_dir)
        test_3_mock_mixed_nan_and_literal_na(tmp, model_dir)
        test_4_mock_multiline_md_and_pipe_table(tmp, model_dir)
        test_5_mock_extra_cols_reordered_bom(tmp, model_dir)
        test_6_mock_numeric_ids(tmp, model_dir)
        test_7_cwd_independence_and_no_auto_resume(tmp, model_dir)
        test_8_strict_offline_execution(tmp, model_dir)

    elapsed = time.perf_counter() - t0
    print(f"\nALL 8 INFERENCE EDGE-CASE & OFFLINE TESTS PASSED! ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
