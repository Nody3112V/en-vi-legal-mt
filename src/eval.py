"""Comprehensive evaluation suite and blind Human Rubric exporter (`src/eval.py`).

Features:
- Unicode NFC normalization on all inputs before evaluation
- SacreBLEU (`13a` primary for both directions, `intl` secondary for VI, `chrF++` secondary)
  with full reproducibility signatures printed and saved to JSON
- Per-domain SacreBLEU (`13a`) breakdown across all legal domains
- Automatic integration hook for TV1's `src/eval_metrics.py` (always passes `refs` for `ref_aware`)
- Merges runtime & peak-memory JSON from `inference.py --metrics_out`
- Stratified blind A/B Human Rubric exporter (`--export_rubric_samples 14 --pred_b <baseline.csv>`)

Usage:
    # Auto evaluation
    python src/eval.py --pred val_preds_run2.csv --ref data/splits/val_split.csv \
        --glossary data/glossary/legal_glossary.json --output eval_run2.json

    # Blind 14x2 Human Rubric export (Baseline vs Final)
    python src/eval.py --pred val_preds_run2.csv --pred_b val_preds_baseline_nmt.csv \
        --ref data/splits/val_fast.csv --glossary data/glossary/legal_glossary.json \
        --export_rubric_samples 14 --excerpt_chars 1500 --output rubric_sheet.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
from sacrebleu.metrics import BLEU, CHRF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chunker import split_structural_units

# Optional TV1 evaluation metrics
try:
    from src.eval_metrics import (
        compute_legal_auto_accuracy,
        compute_terminology_consistency,
        compute_terminology_correctness,
    )

    HAS_TV1_EVAL_METRICS = True
except ImportError:
    compute_legal_auto_accuracy = None
    compute_terminology_consistency = None
    compute_terminology_correctness = None
    HAS_TV1_EVAL_METRICS = False

# Optional TV1 glossary loader
try:
    from src.glossary import load_glossary as _tv1_load_glossary

    HAS_TV1_GLOSSARY = True
except ImportError:
    _tv1_load_glossary = None
    HAS_TV1_GLOSSARY = False

RUBRIC_COLS = [
    "rubric_id",
    "sample_id",
    "domain",
    "direction",
    "article_span",
    "source_excerpt",
    "reference_excerpt",
    "candidate_translation",
    "Obligation_Rights",
    "Conditions_Exceptions",
    "Terminology",
    "Markdown_Preservation",
    "Notes",
]

LEGAL_DENSITY_RE = re.compile(
    r"\b(?:shall(?:\s+not)?|must|may|entitled|prohibited|unless|except|notwithstanding|"
    r"provided\s+that|subject\s+to|article|clause|fine|penalty|day|month|year|"
    r"phải|không\s+được|có\s+quyền|bị\s+nghiêm\s+cấm|trừ\s+trường\s+hợp|"
    r"bất\s+kể|với\s+điều\s+kiện|tùy\s+thuộc|điều|khoản|phạt|ngày|tháng|năm)\b",
    re.IGNORECASE,
)
NUMBER_CODE_RE = re.compile(r"\b\d+(?:[.,/-]\d+)*\b")


# ---------------------------------------------------------------------------
# Helpers: normalization, safe CSV loading, glossary loading
# ---------------------------------------------------------------------------

def normalize_nfc(text: Any) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return unicodedata.normalize("NFC", str(text))


def flatten_for_bleu(text: str) -> str:
    """Replace newlines with single spaces per project SacreBLEU protocol."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\s*\n+\s*", " ", cleaned).strip()


def read_csv_safe(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"sample_id": str},
        keep_default_na=False,
    )


def extract_domains(df: pd.DataFrame) -> list[str]:
    if "domain" in df.columns and (df["domain"].astype(str).str.strip() != "").any():
        return [str(v).strip() or "unknown" for v in df["domain"]]
    if "category" in df.columns and (df["category"].astype(str).str.strip() != "").any():
        return [str(v).strip() or "unknown" for v in df["category"]]
    return [
        str(sid).split("/", 1)[0].strip() if "/" in str(sid) else "unknown"
        for sid in df["sample_id"]
    ]


def align_pred_to_ref(ref_df: pd.DataFrame, pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align prediction rows strictly following reference `sample_id` order."""
    pred_lookup = pred_df.drop_duplicates(subset=["sample_id"], keep="first").set_index("sample_id")
    matched_ids = [sid for sid in ref_df["sample_id"].tolist() if sid in pred_lookup.index]
    if not matched_ids:
        raise ValueError("No overlapping sample_id values between --pred and --ref.")
    if len(matched_ids) < len(ref_df):
        print(
            f"[WARN] Prediction covers {len(matched_ids)}/{len(ref_df)} reference documents; "
            "evaluating on matched intersection."
        )
    ref_aligned = ref_df[ref_df["sample_id"].isin(set(matched_ids))].copy()
    # Preserve exact ref row order without duplicates
    ref_aligned = ref_aligned.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)
    pred_aligned = pred_lookup.loc[ref_aligned["sample_id"]].reset_index()
    return ref_aligned, pred_aligned


def _load_glossary_optional(glossary_path: Path | None) -> dict[str, Any] | None:
    if glossary_path is None or not glossary_path.is_file():
        return None
    if HAS_TV1_GLOSSARY and _tv1_load_glossary is not None:
        return _tv1_load_glossary(str(glossary_path))
    data = json.loads(glossary_path.read_text(encoding="utf-8"))
    return data


# ---------------------------------------------------------------------------
# Auto evaluation
# ---------------------------------------------------------------------------

def _score_sacrebleu_direction(
    preds: list[str],
    refs: list[str],
    domains: list[str],
    direction: str,
) -> dict[str, Any]:
    sys_flat = [flatten_for_bleu(p) for p in preds]
    ref_flat = [flatten_for_bleu(r) for r in refs]

    bleu_13a = BLEU(tokenize="13a")
    res_13a = bleu_13a.corpus_score(sys_flat, [ref_flat])
    sig_13a = str(bleu_13a.get_signature())

    chrf = CHRF(word_order=2)
    res_chrf = chrf.corpus_score(sys_flat, [ref_flat])
    sig_chrf = str(chrf.get_signature())

    out: dict[str, Any] = {
        "docs": len(preds),
        "sacrebleu_13a": {
            "score": round(float(res_13a.score), 4),
            "signature": sig_13a,
            "bp": round(float(res_13a.bp), 4),
            "sys_len": int(res_13a.sys_len),
            "ref_len": int(res_13a.ref_len),
            "precisions": [round(float(p), 4) for p in res_13a.precisions],
        },
        "chrf_pp": {
            "score": round(float(res_chrf.score), 4),
            "signature": sig_chrf,
        },
    }

    if direction == "en2vi":
        bleu_intl = BLEU(tokenize="intl")
        res_intl = bleu_intl.corpus_score(sys_flat, [ref_flat])
        sig_intl = str(bleu_intl.get_signature())
        out["sacrebleu_intl"] = {
            "score": round(float(res_intl.score), 4),
            "signature": sig_intl,
        }

    # Per-domain SacreBLEU (13a)
    by_dom_sys: dict[str, list[str]] = defaultdict(list)
    by_dom_ref: dict[str, list[str]] = defaultdict(list)
    for d, s, r in zip(domains, sys_flat, ref_flat):
        by_dom_sys[d].append(s)
        by_dom_ref[d].append(r)

    per_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted(by_dom_sys.keys()):
        dom_score = BLEU(tokenize="13a").corpus_score(by_dom_sys[dom], [by_dom_ref[dom]]).score
        per_domain[dom] = {
            "docs": len(by_dom_sys[dom]),
            "sacrebleu_13a": round(float(dom_score), 4),
        }
    out["per_domain"] = per_domain
    return out


def run_auto_eval(args: argparse.Namespace) -> dict[str, Any]:
    ref_df = read_csv_safe(args.ref)
    pred_df = read_csv_safe(args.pred)
    ref_aligned, pred_aligned = align_pred_to_ref(ref_df, pred_df)
    domains = extract_domains(ref_aligned)

    glossary_data = _load_glossary_optional(args.glossary)

    report: dict[str, Any] = {
        "pred_file": str(args.pred),
        "ref_file": str(args.ref),
        "ref_docs": len(ref_df),
        "matched_docs": len(ref_aligned),
        "eval_metrics_status": "loaded_tv1_module" if HAS_TV1_EVAL_METRICS else "pending_tv1_module",
        "glossary_loaded": glossary_data is not None,
        "directions": {},
    }

    dir_specs = [
        ("en2vi", "english_markdown", "vietnamese_markdown", "vi_prediction"),
        ("vi2en", "vietnamese_markdown", "english_markdown", "en_prediction"),
    ]

    for direction, src_col, ref_col, pred_col in dir_specs:
        if src_col not in ref_aligned.columns or ref_col not in ref_aligned.columns:
            report["directions"][direction] = None
            continue
        if pred_col not in pred_aligned.columns:
            report["directions"][direction] = None
            continue

        sources = [normalize_nfc(s) for s in ref_aligned[src_col]]
        refs = [normalize_nfc(s) for s in ref_aligned[ref_col]]
        preds = [normalize_nfc(s) for s in pred_aligned[pred_col]]

        active = [
            (s, r, p, d)
            for s, r, p, d in zip(sources, refs, preds, domains)
            if p.strip() and r.strip()
        ]
        if not active:
            report["directions"][direction] = None
            print(f"[INFO] Direction {direction}: skipped (no non-empty predictions).")
            continue

        a_src, a_ref, a_pred, a_dom = (list(x) for x in zip(*active))
        dir_res = _score_sacrebleu_direction(a_pred, a_ref, a_dom, direction)

        # Hook into TV1's src/eval_metrics.py if available
        if HAS_TV1_EVAL_METRICS:
            assert compute_legal_auto_accuracy is not None
            dir_res["legal_auto_accuracy"] = compute_legal_auto_accuracy(a_src, a_pred, direction)
            if glossary_data is not None:
                assert compute_terminology_correctness is not None
                assert compute_terminology_consistency is not None
                dir_res["terminology_correctness"] = compute_terminology_correctness(
                    a_src, a_pred, glossary_data, direction, refs=a_ref
                )
                dir_res["terminology_consistency"] = compute_terminology_consistency(
                    a_src, a_pred, glossary_data, direction, refs=a_ref
                )

        report["directions"][direction] = dir_res

        print(f"\n=== EVALUATION: {direction} ({len(a_pred)} docs) ===")
        print(f"  SacreBLEU (13a) : {dir_res['sacrebleu_13a']['score']:.2f} | {dir_res['sacrebleu_13a']['signature']}")
        if "sacrebleu_intl" in dir_res:
            print(f"  SacreBLEU (intl): {dir_res['sacrebleu_intl']['score']:.2f} | {dir_res['sacrebleu_intl']['signature']}")
        print(f"  chrF++          : {dir_res['chrf_pp']['score']:.2f} | {dir_res['chrf_pp']['signature']}")
        if "terminology_correctness" in dir_res:
            print(f"  Term Correctness: {dir_res['terminology_correctness']}")
        if "terminology_consistency" in dir_res:
            print(f"  Term Consistency: {dir_res['terminology_consistency']}")
        if "legal_auto_accuracy" in dir_res:
            print(f"  Legal Auto Acc  : {dir_res['legal_auto_accuracy']}")

    # Merge runtime & peak-memory metrics from inference.py
    if args.metrics_json is not None and args.metrics_json.is_file():
        report["performance"] = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        perf = report["performance"]
        print("\n=== PERFORMANCE (from --metrics_json) ===")
        print(
            f"  {perf.get('tokens_per_sec')} tok/s | {perf.get('sec_per_doc')} s/doc "
            f"| est_50d={perf.get('est_public_50docs_hours')}h "
            f"| VRAM={perf.get('peak_vram_allocated_mb')}/{perf.get('peak_vram_reserved_mb')} MB "
            f"| RAM={perf.get('peak_cpu_ram_mb')} MB"
        )

    report["eval_process_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved evaluation report -> {args.output}")
    return report


# ---------------------------------------------------------------------------
# Blind Human Rubric exporter
# ---------------------------------------------------------------------------

def _trim_to_cap(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # Prefer snapping cleanly to a paragraph, newline, or sentence end
    for sep in ("\n\n", "\n", ". ", "; "):
        pos = cut.rfind(sep)
        if pos >= int(max_chars * 0.55):
            return cut[: pos + (1 if sep == ". " else 0)].rstrip()
    return cut.rstrip()


def _select_best_excerpt(
    src_text: str,
    ref_text: str,
    excerpt_chars: int,
) -> tuple[str, str, str, list[tuple[int, str | None]], float]:
    """Select a high-density legal excerpt window (~excerpt_chars) from source & reference.

    Returns `(src_excerpt, ref_excerpt, span_label, selected_keys, rel_center)`.
    """
    src_units = split_structural_units(src_text)
    ref_units = split_structural_units(ref_text)
    max_cap = int(excerpt_chars * 1.6)

    if not src_units:
        return (
            _trim_to_cap(src_text, max_cap),
            _trim_to_cap(ref_text, max_cap),
            "full_excerpt",
            [],
            0.0,
        )

    # Prefer article-bearing windows of 1-3 contiguous units
    best_score = -1e9
    best_slice = (0, 1)
    n = len(src_units)
    for i in range(n):
        acc = ""
        for j in range(i, min(n, i + 3)):
            u = src_units[j]
            acc = (acc + "\n\n" + u["text"]) if acc else u["text"]
            length = len(acc)
            if j > i and length > max_cap:
                break
            density = len(LEGAL_DENSITY_RE.findall(acc)) + 0.5 * len(NUMBER_CODE_RE.findall(acc))
            art_bonus = 6.0 if u["article_num"] is not None else 0.0
            len_penalty = abs(length - excerpt_chars) / max(1.0, excerpt_chars) * 18.0
            short_penalty = 20.0 if length < int(excerpt_chars * 0.45) else 0.0
            score = density + art_bonus - len_penalty - short_penalty
            if score > best_score:
                best_score = score
                best_slice = (i, j + 1)

    i0, i1 = best_slice
    chosen = src_units[i0:i1]
    src_exc = "\n\n".join(u["text"] for u in chosen)
    selected_keys = [(u["subdoc_idx"], u["article_num"]) for u in chosen if u["article_num"] is not None]
    rel_center = (i0 + i1) / (2.0 * max(1, n))

    if selected_keys:
        if len(selected_keys) == 1:
            span_label = f"s{selected_keys[0][0]}:Art/Điều {selected_keys[0][1]}"
        else:
            span_label = (
                f"s{selected_keys[0][0]}:Art/Điều {selected_keys[0][1]}"
                f"-{selected_keys[-1][1]}"
            )
    else:
        span_label = f"units {i0}-{i1 - 1}"

    ref_exc = _extract_matching_excerpt(ref_text, ref_units, selected_keys, rel_center, excerpt_chars)
    return (
        _trim_to_cap(src_exc, max_cap),
        _trim_to_cap(ref_exc, max_cap),
        span_label,
        selected_keys,
        rel_center,
    )


def _extract_matching_excerpt(
    doc_text: str,
    doc_units: list[dict[str, Any]],
    selected_keys: list[tuple[int, str | None]],
    rel_center: float,
    excerpt_chars: int,
) -> str:
    """Extract matching `(subdoc_idx, article_num)` span, falling back to proportional window."""
    if not doc_text.strip():
        return ""

    if selected_keys:
        key_set = set(selected_keys)
        matched = [u for u in doc_units if (u["subdoc_idx"], u["article_num"]) in key_set]
        if matched:
            return "\n\n".join(u["text"] for u in matched)

    # Proportional offset fallback (handles noisy predictions lacking clean Article headings)
    total = len(doc_text)
    if total <= excerpt_chars:
        return doc_text
    center = int(rel_center * total)
    start = max(0, min(total - excerpt_chars, center - excerpt_chars // 2))
    # Snap start slightly left to a paragraph/line boundary if nearby
    if start > 0:
        nl = doc_text.rfind("\n", max(0, start - 150), start + 1)
        if nl != -1:
            start = nl + 1
    return doc_text[start : start + excerpt_chars].strip()


def run_export_rubric(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    ref_df = read_csv_safe(args.ref)
    pred_a_df = read_csv_safe(args.pred)
    ref_aligned, pred_a_aligned = align_pred_to_ref(ref_df, pred_a_df)

    systems: list[tuple[str, str, pd.DataFrame]] = [
        ("system_a", str(args.pred), pred_a_aligned)
    ]
    if args.pred_b is not None:
        pred_b_df = read_csv_safe(args.pred_b)
        ref_aligned_b, pred_b_aligned = align_pred_to_ref(ref_aligned, pred_b_df)
        ref_aligned = ref_aligned_b
        # Re-align system A cleanly to the shared intersection
        _, pred_a_aligned = align_pred_to_ref(ref_aligned, pred_a_aligned)
        systems = [
            ("system_a", str(args.pred), pred_a_aligned),
            ("system_b", str(args.pred_b), pred_b_aligned),
        ]

    domains = extract_domains(ref_aligned)
    by_domain: dict[str, list[int]] = defaultdict(list)
    for idx, dom in enumerate(domains):
        by_domain[dom].append(idx)

    # Build stratified excerpt slots balanced across domains and directions
    n_samples = int(args.export_rubric_samples)
    sorted_domains = sorted(by_domain.keys())
    slots: list[tuple[str, int, str]] = []  # (domain, row_idx, direction)

    # Shuffle row order within each domain deterministically
    dom_pools = {d: list(idxs) for d, idxs in by_domain.items()}
    for d in sorted_domains:
        rng.shuffle(dom_pools[d])

    # Round-robin across domains, alternating en2vi / vi2en per domain
    dom_pick_count: dict[str, int] = defaultdict(int)
    dom_dir_toggle: dict[str, int] = {d: i % 2 for i, d in enumerate(sorted_domains)}
    while len(slots) < n_samples:
        progressed = False
        for d in sorted_domains:
            if len(slots) >= n_samples:
                break
            pool = dom_pools[d]
            if not pool:
                continue
            pick_i = dom_pick_count[d] % len(pool)
            row_idx = pool[pick_i]
            dom_pick_count[d] += 1
            direction = "en2vi" if dom_dir_toggle[d] % 2 == 0 else "vi2en"
            dom_dir_toggle[d] += 1
            slots.append((d, row_idx, direction))
            progressed = True
        if not progressed:
            break

    max_cap = int(args.excerpt_chars * 1.6)
    blind_entries: list[dict[str, Any]] = []

    for dom, row_idx, direction in slots:
        ref_row = ref_aligned.iloc[row_idx]
        sid = ref_row["sample_id"]
        if direction == "en2vi":
            src_text = normalize_nfc(ref_row["english_markdown"])
            ref_text = normalize_nfc(ref_row["vietnamese_markdown"])
            pred_col = "vi_prediction"
        else:
            src_text = normalize_nfc(ref_row["vietnamese_markdown"])
            ref_text = normalize_nfc(ref_row["english_markdown"])
            pred_col = "en_prediction"

        src_exc, ref_exc, span_label, sel_keys, rel_center = _select_best_excerpt(
            src_text, ref_text, args.excerpt_chars
        )

        for sys_label, pred_path_str, sys_df in systems:
            cand_full = normalize_nfc(sys_df.iloc[row_idx][pred_col]) if pred_col in sys_df.columns else ""
            cand_units = split_structural_units(cand_full) if cand_full else []
            cand_exc = _trim_to_cap(
                _extract_matching_excerpt(cand_full, cand_units, sel_keys, rel_center, args.excerpt_chars),
                max_cap,
            )
            blind_entries.append(
                {
                    "_system": sys_label,
                    "_pred_path": pred_path_str,
                    "sample_id": sid,
                    "domain": dom,
                    "direction": direction,
                    "article_span": span_label,
                    "source_excerpt": src_exc,
                    "reference_excerpt": ref_exc,
                    "candidate_translation": cand_exc,
                }
            )

    # Deterministically shuffle all rows to blind system order
    rng.shuffle(blind_entries)

    sheet_rows: list[dict[str, Any]] = []
    answer_key: dict[str, dict[str, str]] = {}
    for idx, entry in enumerate(blind_entries, start=1):
        rubric_id = f"RUBRIC_{idx:02d}"
        sheet_rows.append(
            {
                "rubric_id": rubric_id,
                "sample_id": entry["sample_id"],
                "domain": entry["domain"],
                "direction": entry["direction"],
                "article_span": entry["article_span"],
                "source_excerpt": entry["source_excerpt"],
                "reference_excerpt": entry["reference_excerpt"],
                "candidate_translation": entry["candidate_translation"],
                "Obligation_Rights": "",
                "Conditions_Exceptions": "",
                "Terminology": "",
                "Markdown_Preservation": "",
                "Notes": "",
            }
        )
        answer_key[rubric_id] = {
            "system": entry["_system"],
            "pred_path": entry["_pred_path"],
            "sample_id": entry["sample_id"],
            "domain": entry["domain"],
            "direction": entry["direction"],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sheet_rows, columns=RUBRIC_COLS).to_csv(
        args.output,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )

    key_path = args.output.with_name(args.output.name + ".key.json")
    key_path.write_text(json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[OK] Exported blind Human Rubric sheet: {args.output} "
        f"({len(sheet_rows)} rows = {len(slots)} excerpts x {len(systems)} system(s))\n"
        f"     Hidden answer key: {key_path}"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate legal MT predictions (SacreBLEU, chrF++, TV1 metrics, perf) or export blind Human Rubric."
    )
    parser.add_argument("--pred", type=Path, required=True, help="Primary prediction CSV.")
    parser.add_argument("--pred_b", type=Path, default=None, help="Optional second system prediction CSV for blind rubric.")
    parser.add_argument("--ref", type=Path, required=True, help="Reference CSV.")
    parser.add_argument(
        "--glossary",
        type=Path,
        default=REPO_ROOT / "data" / "glossary" / "legal_glossary.json",
        help="Static legal glossary JSON path.",
    )
    parser.add_argument(
        "--metrics_json",
        type=Path,
        default=None,
        help="Optional runtime/memory JSON generated by inference.py --metrics_out.",
    )
    parser.add_argument(
        "--export_rubric_samples",
        type=int,
        default=0,
        help="When > 0, export stratified blind Human Rubric CSV instead of auto-eval JSON.",
    )
    parser.add_argument(
        "--excerpt_chars",
        type=int,
        default=1500,
        help="Target character length per extracted legal excerpt (default: 1500).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling & blind shuffling.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON (eval) or CSV (rubric) path.")
    args = parser.parse_args()

    if args.export_rubric_samples > 0:
        run_export_rubric(args)
    else:
        run_auto_eval(args)


if __name__ == "__main__":
    main()
