"""Comprehensive unit & real-corpus verification tests for `src/chunker.py`."""

from __future__ import annotations

import random
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chunker import (
    _count_tokens,
    postprocess_translation,
    reconstruct_markdown,
    split_markdown_chunks,
    split_structural_units,
)

UNIT_KEYS = {"unit_id", "subdoc_idx", "article_num", "text", "leading_sep", "trailing_sep", "is_table"}
CHUNK_KEYS = {"chunk_id", "article_num", "text", "leading_sep", "trailing_sep", "is_table"}


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def test_empty_inputs() -> None:
    assert split_structural_units("") == []
    assert split_structural_units("   \n\n\t  ") == []
    assert split_markdown_chunks("") == []
    assert split_markdown_chunks("   \n\n  ") == []
    assert reconstruct_markdown([]) == ""
    print("[PASS] test_empty_inputs")


def test_real_corpus_roundtrip_and_alignment() -> None:
    datasets = [
        ROOT / "data" / "splits" / "val_split.csv",
        ROOT / "data" / "splits" / "public_test.csv",
    ]
    total_docs = 0
    total_pairs = 0
    perfect_align = 0
    total_en_keys = 0
    total_matched_keys = 0
    max_chunk_tok_seen = 0

    for path in datasets:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
        for _, row in df.iterrows():
            sid = row["sample_id"]
            total_pairs += 1
            pair_keys = {}
            for lang, col in (("EN", "english_markdown"), ("VI", "vietnamese_markdown")):
                raw = row[col]
                expected = norm(raw)
                total_docs += 1

                # Tier 1
                units = split_structural_units(raw)
                assert units, f"Empty units for {sid} {lang}"
                for idx, u in enumerate(units):
                    assert set(u.keys()) == UNIT_KEYS, f"Bad unit keys: {u.keys()}"
                    assert u["unit_id"] == idx
                joined_t1 = "".join(u["leading_sep"] + u["text"] + u["trailing_sep"] for u in units)
                assert joined_t1 == expected, f"Tier 1 roundtrip mismatch for {sid} {lang}"

                art_keys = {(u["subdoc_idx"], u["article_num"]) for u in units if u["article_num"] is not None}
                pair_keys[lang] = art_keys

                # Tier 2
                chunks = split_markdown_chunks(raw, tokenizer=None, max_chunk_tokens=1024)
                assert chunks, f"Empty chunks for {sid} {lang}"
                for idx, c in enumerate(chunks):
                    assert set(c.keys()) == CHUNK_KEYS, f"Bad chunk keys: {c.keys()}"
                    assert c["chunk_id"] == idx
                    tok = _count_tokens(c["text"])
                    if tok > max_chunk_tok_seen:
                        max_chunk_tok_seen = tok
                    assert tok <= 1200, f"Oversized chunk ({tok} toks) in {sid} {lang}"

                rebuilt = reconstruct_markdown(chunks)
                assert rebuilt == expected, f"Tier 2 roundtrip mismatch for {sid} {lang}"

            if pair_keys["EN"] or pair_keys["VI"]:
                en_k, vi_k = pair_keys["EN"], pair_keys["VI"]
                total_en_keys += len(en_k)
                total_matched_keys += len(en_k & vi_k)
                if en_k == vi_k:
                    perfect_align += 1

    print(
        f"[PASS] test_real_corpus_roundtrip_and_alignment | docs={total_docs} "
        f"| max_chunk_tok={max_chunk_tok_seen} "
        f"| exact_key_match_docs={perfect_align}/{total_pairs} "
        f"| article_key_overlap={total_matched_keys}/{total_en_keys} "
        f"({(100.0 * total_matched_keys / max(1, total_en_keys)):.2f}%)"
    )


def test_real_edge_cases() -> None:
    val_df = pd.read_csv(
        ROOT / "data" / "splits" / "val_split.csv",
        encoding="utf-8-sig",
        dtype={"sample_id": str},
        keep_default_na=False,
    )
    pub_df = pd.read_csv(
        ROOT / "data" / "splits" / "public_test.csv",
        encoding="utf-8-sig",
        dtype={"sample_id": str},
        keep_default_na=False,
    )

    def get_row(df: pd.DataFrame, sid: str) -> pd.Series:
        return df[df["sample_id"] == sid].iloc[0]

    # 1. Reset Article 1 / Điều 1 (Decision + Regulation)
    for df, sid in ((val_df, "Quyen_dan_su/303"), (pub_df, "Bat_dong_san/155")):
        row = get_row(df, sid)
        en_u = split_structural_units(row["english_markdown"])
        vi_u = split_structural_units(row["vietnamese_markdown"])
        en_keys = [(u["subdoc_idx"], u["article_num"]) for u in en_u if u["article_num"] is not None]
        vi_keys = [(u["subdoc_idx"], u["article_num"]) for u in vi_u if u["article_num"] is not None]
        assert {k[0] for k in en_keys} >= {0, 1}, f"{sid} EN missing subdoc reset: {en_keys}"
        assert {k[0] for k in vi_keys} >= {0, 1}, f"{sid} VI missing subdoc reset: {vi_keys}"
        assert set(en_keys) == set(vi_keys), f"{sid} key mismatch: {en_keys} vs {vi_keys}"

    # 2. Out-of-order citations must NOT become article_num
    citation_checks = [
        (val_df, "Dich_vu_phap_ly/73", "english_markdown", {"31"}),
        (val_df, "So_huu_tri_tue/146", "vietnamese_markdown", {"69"}),
        (val_df, "Vi_pham_hanh_chinh/354", "english_markdown", {"40", "57"}),
        (pub_df, "Trach_nhiem_hinh_su/27", "vietnamese_markdown", {"341", "262"}),
    ]
    for df, sid, col, forbidden in citation_checks:
        row = get_row(df, sid)
        found = {u["article_num"] for u in split_structural_units(row[col]) if u["article_num"] is not None}
        bad = found & forbidden
        assert not bad, f"{sid} accepted spurious citation article(s): {bad} (all={sorted(found)})"

    # 3. Non-Article fallback documents
    for sid in ("So_huu_tri_tue/121", "Bat_dong_san/139"):
        row = get_row(val_df, sid)
        for col in ("english_markdown", "vietnamese_markdown"):
            units = split_structural_units(row[col])
            assert len(units) >= 2, f"{sid} {col} expected >=2 fallback units, got {len(units)}"
            assert all(u["article_num"] is None for u in units), f"{sid} {col} should have article_num=None"

    # So_huu_tri_tue/144: Circular with Roman sections + 3 appended model contracts
    # (VI omits `Điều 1:` lines so falls back to Roman sections; EN has clean `Article 1:`..`10:` resets)
    row_144 = get_row(val_df, "So_huu_tri_tue/144")
    vi_144 = split_structural_units(row_144["vietnamese_markdown"])
    en_144 = split_structural_units(row_144["english_markdown"])
    assert len(vi_144) >= 2 and all(u["article_num"] is None for u in vi_144)
    assert {u["subdoc_idx"] for u in en_144 if u["article_num"] is not None} == {0, 1, 2}

    print("[PASS] test_real_edge_cases")


def test_pipe_tables_and_oversized_split() -> None:
    doc = (
        "Article 1. Summary\n"
        "Introductory clause.\n\n"
        "| Code | Description | Amount |\n"
        "| --- | --- | --- |\n"
        "| A1 | Item one | 100 |\n"
        "| A2 | Item two | 200 |\n\n"
        "Article 2. Closing\n"
        "Final clause."
    )
    chunks = split_markdown_chunks(doc, tokenizer=None, max_chunk_tokens=1024)
    tbl_chunks = [c for c in chunks if c["is_table"]]
    assert len(tbl_chunks) == 1, f"Expected 1 atomic table chunk, got {len(tbl_chunks)}"
    assert "| A1 | Item one | 100 |" in tbl_chunks[0]["text"]
    assert "| A2 | Item two | 200 |" in tbl_chunks[0]["text"]
    assert reconstruct_markdown(chunks) == norm(doc)

    # Oversized table should split into multiple is_table=True chunks repeating header+sep
    rows = [f"| R{i} | Description of obligation item number {i} for legal entity | {i * 1000} |" for i in range(1, 35)]
    big_tbl = "| ID | Legal Obligation | Fee (VND) |\n| --- | --- | --- |\n" + "\n".join(rows)
    big_chunks = split_markdown_chunks(big_tbl, tokenizer=None, max_chunk_tokens=120)
    assert len(big_chunks) >= 3, f"Expected >=3 split table chunks, got {len(big_chunks)}"
    for c in big_chunks:
        assert c["is_table"] is True
        lines = c["text"].split("\n")
        assert lines[0] == "| ID | Legal Obligation | Fee (VND) |"
        assert lines[1] == "| --- | --- | --- |"
    print(f"[PASS] test_pipe_tables_and_oversized_split | split_parts={len(big_chunks)}")


def test_shuffled_reconstruction() -> None:
    doc = "Preamble line 1.\n\nArticle 1. One\nText one.\n\nArticle 2. Two\nText two.\n\nArticle 3. Three\nText three."
    chunks = split_markdown_chunks(doc, tokenizer=None, max_chunk_tokens=20)
    rng = random.Random(42)
    shuffled = list(chunks)
    rng.shuffle(shuffled)
    assert reconstruct_markdown(shuffled) == norm(doc)
    print("[PASS] test_shuffled_reconstruction")


def test_postprocess_translation() -> None:
    # 1. Clean <think>, code fence, and preamble; doc code & date normalization must pass cleanly
    src = (
        "Căn cứ Nghị định số 123/2015/NĐ-CP ngày 15 tháng 3 năm 2020 quy định tại Điều 15 "
        "với mức phạt 50.000 đồng."
    )
    raw = (
        "<think>Let me translate carefully.</think>\n"
        "Here is the translation:\n"
        "```markdown\n"
        "Pursuant to Decree No. 123/2015/ND-CP dated March 15, 2020 specified in Article 15 "
        "with a fine of 50,000 VND.\n"
        "```"
    )
    cleaned, warnings = postprocess_translation(raw, src, direction="vi2en")
    assert "<think>" not in cleaned
    assert "```" not in cleaned
    assert "Here is the translation" not in cleaned
    assert warnings == [], f"Expected no warnings, got {warnings}"

    # 2. Missing doc code, wrong year, missing cross-ref, missing number
    bad_raw = "Pursuant to Decree dated March 15, 2021."
    _, bad_warnings = postprocess_translation(bad_raw, src, direction="vi2en")
    joined_w = " | ".join(bad_warnings)
    assert "missing_doc_codes" in joined_w, bad_warnings
    assert "missing_dates" in joined_w, bad_warnings
    assert "missing_cross_refs" in joined_w, bad_warnings
    assert "missing_numbers" in joined_w, bad_warnings

    # 3. Vietnamese preamble removal
    vi_raw = "Dưới đây là bản dịch:\nĐiều 1. Quy định chung."
    vi_cleaned, vi_w = postprocess_translation(vi_raw, "Article 1. General provisions.", direction="en2vi")
    assert vi_cleaned == "Điều 1. Quy định chung."
    assert vi_w == [], vi_w

    # 4. Pipe table column mismatch
    tbl_src = "| Col A | Col B | Col C |\n| --- | --- | --- |\n| 1 | 2 | 3 |"
    tbl_bad = "| Cot A | Cot B |\n| --- | --- |\n| 1 | 2 |"
    _, tbl_w = postprocess_translation(tbl_bad, tbl_src, direction="en2vi")
    assert any("table_col_mismatch" in w for w in tbl_w), tbl_w

    print("[PASS] test_postprocess_translation")


if __name__ == "__main__":
    test_empty_inputs()
    test_real_corpus_roundtrip_and_alignment()
    test_real_edge_cases()
    test_pipe_tables_and_oversized_split()
    test_shuffled_reconstruction()
    test_postprocess_translation()
    print("\nALL CHUNKER TESTS PASSED!")
