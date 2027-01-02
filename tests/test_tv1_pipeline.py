"""Unit & integration tests cho toan bo module TV1: aligner, glossary, eval_metrics va tich hop eval.py."""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_metrics import (
    compute_legal_auto_accuracy,
    compute_terminology_consistency,
    compute_terminology_correctness,
)
from src.glossary import load_glossary, match_glossary_for_chunk
from src.prompt_builder import build_messages


def test_glossary_loading_and_may_filter() -> None:
    g = load_glossary(str(ROOT / "data" / "glossary" / "legal_glossary.json"))
    assert len(g["modals_and_conditions"]) >= 12
    assert 150 <= len(g["terms"]) <= 450, f"Unexpected glossary size: {len(g['terms'])}"

    # 1. Thang "May" KHONG duoc khop nham dong tu tinh thai "may"
    month_text = "Issued on May 15, 2024 and taking effect from 20 May 2025."
    hits_month = match_glossary_for_chunk(month_text, "en2vi", g, max_items=15)
    matched_srcs = {s.lower() for s, _ in hits_month}
    assert "may" not in matched_srcs, f"False positive 'may' on month text: {hits_month}"

    # 2. Dong tu "may" + "shall not" + domain term phai khop dung, "shall not" khong keo theo "shall"
    clause_en = (
        "The People's Committee shall not issue a construction permit unless otherwise provided; "
        "an investor may transfer land use right under force majeure."
    )
    hits_en = match_glossary_for_chunk(clause_en, "en2vi", g, domain="Bat_dong_san", max_items=15)
    src_map = {s.lower(): t for s, t in hits_en}
    assert "shall not" in src_map
    assert "shall" not in src_map, f"'shall' should not match inside 'shall not': {hits_en}"
    assert "may" in src_map
    assert "unless otherwise provided" in src_map
    assert "land use right" in src_map

    # 3. Chieu vi2en + chuoi NFD dau vao van khop nho chuan hoa NFC
    clause_vi_nfd = unicodedata.normalize(
        "NFD",
        "Chủ đầu tư phải bồi thường thiệt hại trừ trường hợp bất khả kháng theo Nghị định của Chính phủ.",
    )
    hits_vi = match_glossary_for_chunk(clause_vi_nfd, "vi2en", g, domain="Bat_dong_san", max_items=10)
    assert len(hits_vi) <= 10 and len(hits_vi) >= 3
    # Tich hop truc tiep voi src/prompt_builder.py cua TV2
    msgs = build_messages(clause_vi_nfd, "vi2en", glossary_pairs=hits_vi)
    assert len(msgs) == 2 and "Legal Glossary" in msgs[1]["content"]
    print(f"[PASS] test_glossary_loading_and_may_filter (terms={len(g['terms'])}, en_hits={len(hits_en)}, vi_hits={len(hits_vi)})")


def test_eval_metrics_contract_and_ref_aware() -> None:
    g = load_glossary(str(ROOT / "data" / "glossary" / "legal_glossary.json"))

    src_en = [
        "Pursuant to Decree No. 54/2003/ND-CP of May 15, 2020, Article 5 and Clause 2, "
        "the investor shall not transfer land use right. The investor shall register land use right."
    ]
    # Ban dich tot (khop ngay xuyen ngon ngu, ma ND->NĐ, tham chieu, lap thuat ngu nhat quan)
    pred_vi = [
        "Căn cứ Nghị định số 54/2003/NĐ-CP ngày 15 tháng 5 năm 2020, Điều 5 và Khoản 2, "
        "chủ đầu tư không được chuyển nhượng quyền sử dụng đất. Chủ đầu tư phải đăng ký quyền sử dụng đất."
    ]
    ref_vi = list(pred_vi)

    tc = compute_terminology_correctness(src_en, pred_vi, g, "en2vi", refs=ref_vi)
    assert tc["micro"] >= 0.8 and "ref_aware" in tc and tc["ref_aware"]["micro"] == 1.0, tc

    tcon = compute_terminology_consistency(src_en, pred_vi, g, "en2vi", refs=ref_vi)
    assert tcon["macro"] >= 0.9 and "ref_aware" in tcon and tcon["repeated_term_instances"] >= 1, tcon

    legal = compute_legal_auto_accuracy(src_en, pred_vi, "en2vi")
    assert legal["doc_codes"] == 1.0, legal
    assert legal["dates_only"] == 1.0, legal
    assert legal["cross_references"] == 1.0, legal
    assert legal["modals_conditions"] >= 0.9, legal
    assert legal["overall"] >= 0.9, legal

    # Kiem tra ban dich xau bi phat diem ro rang
    bad_vi = ["Văn bản không có nội dung liên quan."]
    legal_bad = compute_legal_auto_accuracy(src_en, bad_vi, "en2vi")
    assert legal_bad["doc_codes"] == 0.0 and legal_bad["cross_references"] == 0.0
    print(f"[PASS] test_eval_metrics_contract_and_ref_aware | good overall={legal['overall']}, ref_aware_tc={tc['ref_aware']['micro']}")


def test_aligned_datasets_zero_leakage_and_schema() -> None:
    expected_cols = [
        "aug_id",
        "parent_sample_id",
        "domain",
        "granularity",
        "direction",
        "source_text",
        "target_text",
    ]
    val_df = pd.read_csv(ROOT / "data" / "splits" / "val_split.csv", encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    val_ids = set(val_df["sample_id"])

    base_df = pd.read_csv(ROOT / "data" / "splits" / "train_aligned_base.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    aug_df = pd.read_csv(ROOT / "data" / "augmented" / "aug_bidirectional.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

    for name, df, allowed_g in (
        ("train_aligned_base.csv", base_df, {"clause", "section"}),
        ("aug_bidirectional.csv", aug_df, {"doc", "section", "clause", "window"}),
    ):
        assert list(df.columns) == expected_cols, f"{name}: bad cols"
        assert len(set(df["parent_sample_id"]) & val_ids) == 0, f"{name}: val leakage!"
        assert set(df["granularity"]).issubset(allowed_g)
        assert df["domain"].nunique() == 7
        vc = df["direction"].value_counts().to_dict()
        assert vc.get("en2vi") == vc.get("vi2en") and vc["en2vi"] > 0

    assert (ROOT / "data" / "augmented" / "data_card.md").is_file()
    print(f"[PASS] test_aligned_datasets_zero_leakage_and_schema | base={len(base_df)}, aug={len(aug_df)}, 7 domains, 0 leakage")


if __name__ == "__main__":
    test_glossary_loading_and_may_filter()
    test_eval_metrics_contract_and_ref_aware()
    test_aligned_datasets_zero_leakage_and_schema()
    print("\nALL TV1 PIPELINE TESTS PASSED!")
