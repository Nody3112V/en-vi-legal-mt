"""Can chinh song song En<->Vi dung chung tang 1 `split_structural_units` cua `src/chunker.py`.

Sinh ra 2 bo du lieu huan luyen cung schema 7 cot (zero leakage voi val_split):
1. `data/splits/train_aligned_base.csv` (Run 1: clause + section, subsampled phan tang)
2. `data/augmented/aug_bidirectional.csv` (Run 2: doc + section + clause + window, subsampled phan tang)
3. `data/augmented/data_card.md` (ho so bat buoc theo de bai voi so lieu thong ke that)
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chunker import split_structural_units

OUTPUT_COLS = [
    "aug_id",
    "parent_sample_id",
    "domain",
    "granularity",
    "direction",
    "source_text",
    "target_text",
]

CLAUSE_NUM_RE = re.compile(r"(?m)^[ \t]*(\d+)\.[ \t]+")
ROMAN_HEAD_RE = re.compile(r"^\s*(?:\*\*)?(?:(?:Part|Phần|Chapter|Chương)\s+)?([IVXLCDM]+)\b", re.I)
TOP_NUM_HEAD_RE = re.compile(r"^\s*(\d+)\.\s+")
NUM_EXTRACT_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
PIPE_ROW_RE = re.compile(r"(?m)^[ \t]*\|.*\|[ \t]*$")

MIN_CHAR_LEN = 40
CHAR_RATIO_MIN = 0.62
CHAR_RATIO_MAX = 1.45
PROMPT_OVERHEAD_TOKENS = 350
MAX_SEQ_TOKENS = 3072


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _norm_art_num(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip().lower().replace("đ", "d")
    return s or None


def _extract_core_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for m in NUM_EXTRACT_RE.findall(text):
        cleaned = m.replace(",", "").replace(".", "")
        cleaned = cleaned.lstrip("0") or "0"
        nums.add(cleaned)
    return nums


def _count_tokens_fast(text: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _passes_quality_gates(
    en_text: str,
    vi_text: str,
    tokenizer: Any,
    max_seq_tokens: int = MAX_SEQ_TOKENS,
) -> tuple[bool, int, int]:
    en_s = en_text.strip()
    vi_s = vi_text.strip()
    if len(en_s) < MIN_CHAR_LEN or len(vi_s) < MIN_CHAR_LEN:
        return False, 0, 0

    ratio = len(vi_s) / len(en_s)
    if not (CHAR_RATIO_MIN <= ratio <= CHAR_RATIO_MAX):
        return False, 0, 0

    # Kiem tra lech bang Markdown pipe (neu xuat hien)
    en_pipes = len(PIPE_ROW_RE.findall(en_s))
    vi_pipes = len(PIPE_ROW_RE.findall(vi_s))
    if (en_pipes > 0 or vi_pipes > 0) and abs(en_pipes - vi_pipes) > 2:
        return False, 0, 0

    # Kiem tra khop chu so/ma so co ban de loai cap ghep truot dieu khoan
    en_nums = _extract_core_numbers(en_s)
    vi_nums = _extract_core_numbers(vi_s)
    if len(en_nums) >= 3 and len(vi_nums) >= 3:
        overlap = len(en_nums & vi_nums)
        min_len = min(len(en_nums), len(vi_nums))
        if overlap / min_len < 0.45:
            return False, 0, 0

    # Cat nhanh cap qua dai truoc khi goi tokenizer (tranh encode van ban 150k token)
    if len(en_s) + len(vi_s) > max_seq_tokens * 6:
        return False, max_seq_tokens + 1, max_seq_tokens + 1

    en_toks = _count_tokens_fast(en_s, tokenizer)
    vi_toks = _count_tokens_fast(vi_s, tokenizer)
    if en_toks + vi_toks + PROMPT_OVERHEAD_TOKENS > max_seq_tokens:
        return False, en_toks, vi_toks

    return True, en_toks, vi_toks


def _split_numbered_clauses(text: str) -> dict[str, str]:
    """Tach mot dieu khoan dai thanh dict {so_khoan: noi_dung} de dong tach ca 2 ben EN-VI."""
    matches = list(CLAUSE_NUM_RE.finditer(text))
    if len(matches) < 2:
        return {}
    out: dict[str, str] = {}
    for i, m in enumerate(matches):
        num = m.group(1)
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        # Giu khoan xuat hien dau tien neu bi trung so trong trich dan
        if num not in out:
            out[num] = text[start:end].strip()
    return out


def align_document_units(
    en_text: str,
    vi_text: str,
    tokenizer: Any,
    max_seq_tokens: int = MAX_SEQ_TOKENS,
) -> list[dict[str, Any]]:
    """Can chinh song song cap don vi cau truc tu `split_structural_units` cua `src/chunker.py`."""
    en_units = split_structural_units(en_text)
    vi_units = split_structural_units(vi_text)
    if not en_units or not vi_units:
        return []

    raw_pairs: list[tuple[int, str, str, str]] = []  # (subdoc_idx, granularity, en, vi)

    en_has_art = any(u["article_num"] is not None for u in en_units)
    vi_has_art = any(u["article_num"] is not None for u in vi_units)

    if en_has_art and vi_has_art:
        # Ghep cap 1-1 theo khoa kep (subdoc_idx, article_num) xu ly 34-35 bai reset Dieu 1
        vi_by_key: dict[tuple[int, str | None], str] = {}
        for u in vi_units:
            key = (int(u["subdoc_idx"]), _norm_art_num(u["article_num"]))
            if key not in vi_by_key:
                vi_by_key[key] = u["text"]

        for u in en_units:
            key = (int(u["subdoc_idx"]), _norm_art_num(u["article_num"]))
            if key in vi_by_key:
                gran = "clause" if key[1] is not None else "section"
                raw_pairs.append((key[0], gran, u["text"], vi_by_key[key]))
    elif len(en_units) == len(vi_units):
        # Khop cung so luong khoi cau truc (Chapter / Roman / numbered / paragraph)
        for eu, vu in zip(en_units, vi_units):
            raw_pairs.append((0, "section", eu["text"], vu["text"]))
    else:
        # Fallback cho bai khong co Dieu & lech so don vi: khop theo Roman (I., II.) hoac so (1., 2.)
        def _extract_label(txt: str) -> str | None:
            m = ROMAN_HEAD_RE.match(txt)
            if m:
                return f"R:{m.group(1).upper()}"
            m = TOP_NUM_HEAD_RE.match(txt)
            if m:
                return f"N:{m.group(1)}"
            return None

        vi_by_lbl: dict[str, str] = {}
        for u in vi_units:
            lbl = _extract_label(u["text"])
            if lbl and lbl not in vi_by_lbl:
                vi_by_lbl[lbl] = u["text"]
        for u in en_units:
            lbl = _extract_label(u["text"])
            if lbl and lbl in vi_by_lbl:
                raw_pairs.append((0, "section", u["text"], vi_by_lbl[lbl]))

    # Loc chat luong & dong tach ca 2 ben theo khoan (1., 2.) neu 1 dieu vuot tran 3072 tokens
    aligned: list[dict[str, Any]] = []
    for subdoc_idx, gran, en_u, vi_u in raw_pairs:
        en_s = normalize_nfc(en_u).strip()
        vi_s = normalize_nfc(vi_u).strip()
        ok, en_toks, vi_toks = _passes_quality_gates(en_s, vi_s, tokenizer, max_seq_tokens)
        if ok:
            aligned.append(
                {
                    "subdoc_idx": subdoc_idx,
                    "granularity": gran,
                    "en_text": en_s,
                    "vi_text": vi_s,
                    "en_toks": en_toks,
                    "vi_toks": vi_toks,
                }
            )
            continue

        # Chi thu dong tach neu ly do loai la vuot tran token (khong phai lech ty le nghiem trong)
        if (
            len(en_s) >= MIN_CHAR_LEN
            and len(vi_s) >= MIN_CHAR_LEN
            and CHAR_RATIO_MIN <= (len(vi_s) / len(en_s)) <= CHAR_RATIO_MAX
            and (en_toks + vi_toks + PROMPT_OVERHEAD_TOKENS > max_seq_tokens)
        ):
            en_clauses = _split_numbered_clauses(en_s)
            vi_clauses = _split_numbered_clauses(vi_s)
            for c_num, en_c in en_clauses.items():
                if c_num in vi_clauses:
                    c_ok, c_en_t, c_vi_t = _passes_quality_gates(
                        en_c, vi_clauses[c_num], tokenizer, max_seq_tokens
                    )
                    if c_ok:
                        aligned.append(
                            {
                                "subdoc_idx": subdoc_idx,
                                "granularity": "clause",
                                "en_text": en_c,
                                "vi_text": vi_clauses[c_num],
                                "en_toks": c_en_t,
                                "vi_toks": c_vi_t,
                            }
                        )
    return aligned


def build_window_pairs(
    aligned_units: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_tokens: int = MAX_SEQ_TOKENS,
) -> list[dict[str, Any]]:
    """Gop 2-3 dieu khoan lien ke cung subdoc trong nguong 3072 tokens (stride=2 giam trung lap)."""
    windows: list[dict[str, Any]] = []
    n = len(aligned_units)
    i = 0
    while i + 1 < n:
        s_idx = aligned_units[i]["subdoc_idx"]
        picked_len = 0
        # Thu gop 3 dieu truoc, neu vuot tran token thi ha xuong 2 dieu
        for win_k in (3, 2):
            if i + win_k > n:
                continue
            grp = aligned_units[i : i + win_k]
            if any(g["subdoc_idx"] != s_idx for g in grp):
                continue
            # Chi gop cac dieu/muc (khong gop Preamble voi Dieu)
            if any(g["granularity"] == "section" for g in grp) and any(g["granularity"] == "clause" for g in grp):
                continue
            en_join = "\n\n".join(g["en_text"] for g in grp)
            vi_join = "\n\n".join(g["vi_text"] for g in grp)
            # Uoc luong nhanh tong token truoc khi goi tokenizer
            if sum(g["en_toks"] + g["vi_toks"] for g in grp) + PROMPT_OVERHEAD_TOKENS + 20 > max_seq_tokens:
                continue
            ok, en_t, vi_t = _passes_quality_gates(en_join, vi_join, tokenizer, max_seq_tokens)
            if ok:
                windows.append(
                    {
                        "subdoc_idx": s_idx,
                        "granularity": "window",
                        "en_text": en_join,
                        "vi_text": vi_join,
                        "en_toks": en_t,
                        "vi_toks": vi_t,
                    }
                )
                picked_len = win_k
                break
        i += max(2, picked_len) if picked_len else 1
    return windows


def stratified_subsample_pairs(
    pairs: list[dict[str, Any]],
    target_pairs_per_dir: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Lay mau con phan tang deu theo 7 linh vuc (uu tien giu ty le tu nhien, bao dam du 7 linh vuc)."""
    if len(pairs) <= target_pairs_per_dir:
        return list(pairs)

    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_domain[p["domain"]].append(p)

    total = len(pairs)
    sampled: list[dict[str, Any]] = []
    # Chia han muc theo ty le linh vuc, giu toi thieu min(len, floor(target / (2*7))) moi linh vuc
    min_floor = max(1, target_pairs_per_dir // 14)
    quotas: dict[str, int] = {}
    for dom, items in sorted(by_domain.items()):
        q = max(min_floor, round(target_pairs_per_dir * len(items) / total))
        quotas[dom] = min(len(items), q)

    # Dieu chinh tong quotas ve dung target_pairs_per_dir
    diff = sum(quotas.values()) - target_pairs_per_dir
    doms_sorted = sorted(by_domain.keys(), key=lambda d: quotas[d], reverse=(diff > 0))
    idx = 0
    while diff != 0 and doms_sorted:
        d = doms_sorted[idx % len(doms_sorted)]
        if diff > 0 and quotas[d] > min_floor:
            quotas[d] -= 1
            diff -= 1
        elif diff < 0 and quotas[d] < len(by_domain[d]):
            quotas[d] += 1
            diff += 1
        idx += 1
        if idx > len(doms_sorted) * 100:
            break

    for dom in sorted(by_domain.keys()):
        items = list(by_domain[dom])
        rng.shuffle(items)
        sampled.extend(items[: quotas[dom]])

    rng.shuffle(sampled)
    return sampled


def to_bidirectional_df(pairs: list[dict[str, Any]], prefix: str) -> pd.DataFrame:
    rows = []
    seq = 0
    for p in pairs:
        seq += 1
        rows.append(
            {
                "aug_id": f"{prefix}_{seq:06d}_en2vi",
                "parent_sample_id": p["parent_sample_id"],
                "domain": p["domain"],
                "granularity": p["granularity"],
                "direction": "en2vi",
                "source_text": p["en_text"],
                "target_text": p["vi_text"],
            }
        )
        rows.append(
            {
                "aug_id": f"{prefix}_{seq:06d}_vi2en",
                "parent_sample_id": p["parent_sample_id"],
                "domain": p["domain"],
                "granularity": p["granularity"],
                "direction": "vi2en",
                "source_text": p["vi_text"],
                "target_text": p["en_text"],
            }
        )
    return pd.DataFrame(rows, columns=OUTPUT_COLS)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)


def verify_output(df: pd.DataFrame, val_ids: set[str], allowed_granularities: set[str], name: str) -> None:
    assert list(df.columns) == OUTPUT_COLS, f"{name}: sai cot {list(df.columns)}"
    assert len(set(df["parent_sample_id"]) & val_ids) == 0, f"{name}: RO RI DU LIEU VOI VAL!"
    assert set(df["granularity"]).issubset(allowed_granularities), f"{name}: sai granularity {set(df['granularity'])}"
    assert set(df["direction"]) == {"en2vi", "vi2en"}, f"{name}: thieu chieu dich"
    counts = df["direction"].value_counts()
    assert counts["en2vi"] == counts["vi2en"], f"{name}: lech 2 chieu {counts.to_dict()}"
    assert (df["source_text"].str.strip().str.len() > 0).all() and (df["target_text"].str.strip().str.len() > 0).all()


def write_data_card(
    out_path: Path,
    base_df: pd.DataFrame,
    aug_df: pd.DataFrame,
    stats: dict[str, Any],
) -> None:
    def _gran_table(df: pd.DataFrame) -> str:
        cols = ["doc", "section", "clause", "window"]
        ct = pd.crosstab(df["direction"], df["granularity"]).reindex(index=["en2vi", "vi2en"], columns=cols, fill_value=0)
        lines = [
            "| Chiều | `doc` | `section` | `clause` | `window` | Tổng |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for d in ("en2vi", "vi2en"):
            vals = [int(ct.loc[d, c]) for c in cols]
            lines.append(f"| `{d}` | {vals[0]:,} | {vals[1]:,} | {vals[2]:,} | {vals[3]:,} | **{sum(vals):,}** |")
        return "\n".join(lines)

    dom_ct = pd.crosstab(aug_df["domain"], aug_df["direction"]).sort_index()
    dom_lines = [
        "| Lĩnh vực (`domain`) | `en2vi` | `vi2en` | Tổng |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for dom, row in dom_ct.iterrows():
        e, v = int(row.get("en2vi", 0)), int(row.get("vi2en", 0))
        dom_lines.append(f"| `{dom}` | {e:,} | {v:,} | {e + v:,} |")

    card = f"""# Data Card — Bộ Dữ Liệu Huấn Luyện Tạo Ra (`train_aligned_base.csv` & `aug_bidirectional.csv`)

## 1. Nguồn dữ liệu & Tệp đầu ra (Data Source & Files)
- **Nguồn duy nhất:** `data/splits/train_split.csv` (**{stats['train_docs']} cặp tài liệu duy nhất** sau khi khử 18 cặp trùng nội dung từ 854 dòng gốc, thuộc đủ 7 lĩnh vực trong cột `category`).
- Tuyệt đối **KHÔNG** sử dụng `val_split.csv` (84 cặp), `en-vi-public_test.csv` (50 cặp) hay bất kỳ dữ liệu/API bên ngoài nào.
- Hai tệp dữ liệu được tạo ra bằng `src/aligner.py` (cùng schema 7 cột `aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text`):
  - `data/splits/train_aligned_base.csv` (dùng cho **Run 1 — LoRA Base**): **{len(base_df):,} mẫu** (`clause` & `section`, ước tính ~**{stats['base_tokens_m']:.2f}M tokens**/epoch 2 chiều).
  - `data/augmented/aug_bidirectional.csv` (dùng cho **Run 2 — LoRA + Intrinsic Aug + Static Glossary**): **{len(aug_df):,} mẫu** (`doc`, `section`, `clause`, `window`, ước tính ~**{stats['aug_tokens_m']:.2f}M tokens**/epoch 2 chiều).

## 2. Phương pháp tạo dữ liệu (Creation Method)
- Chuẩn hóa **Unicode NFC** cho cả tiếng Anh và tiếng Việt (giữ nguyên bố cục công văn/Markdown).
- **Căn chỉnh song song dùng chung tầng 1 (`src/chunker.py:split_structural_units`):**
  - Với văn bản chia Điều: ghép cặp 1-1 theo khóa kép **`(subdoc_idx, article_num)`** để xử lý đúng các văn bản Quyết định kèm Quy chế reset `Điều 1`/`Article 1`.
  - Với cặp Điều vượt trần `3072` tokens: đồng tách cả 2 phía theo số khoản (`1., 2.`) rồi ghép cặp lại.
  - Với văn bản không chia Điều: ghép theo thứ tự khối cấu trúc (khi khớp số đơn vị) hoặc theo chỉ mục La Mã/số (`I., II., 1., 2.`).
- **4 mức `granularity`:**
  - `doc`: Toàn bộ cặp văn bản ngắn thỏa `src_tokens + tgt_tokens + 350 <= 3072` (**{stats['raw_doc_pairs']} cặp gốc**).
  - `section` / `clause`: Các cặp đơn vị cấu trúc & điều khoản đã qua bộ lọc chất lượng (**{stats['raw_unit_pairs']:,} cặp gốc** từ {stats['aligned_docs']}/{stats['train_docs']} tài liệu).
  - `window`: Cửa sổ gộp 2–3 điều khoản liên tiếp cùng `subdoc_idx` thỏa trần `3072` tokens (**{stats['raw_window_pairs']:,} cặp gốc**).
- **Lấy mẫu con phân tầng (Stratified Subsampling, `seed=42`):** Cân bằng 50/50 giữa `en2vi` và `vi2en`, bảo đảm đủ 7 lĩnh vực và phù hợp ngân sách **1 epoch trên Kaggle T4**.

## 3. Bộ lọc chất lượng & Chống rò rỉ (Filtering & Leakage Check)
- Loại bỏ cặp độ dài `< 40` ký tự (chỉ có tiêu đề), cặp có tỷ lệ `vi_chars / en_chars` ngoài **`[0.62, 1.45]`**, cặp lệch số dòng bảng pipe `|...|`, cặp có tỷ lệ khớp chữ số cốt lõi `< 0.45`, và mọi cặp vượt trần **`src_tokens + tgt_tokens + 350 > 3072`** (đo bằng tokenizer `Qwen/Qwen2.5-1.5B-Instruct`, không `truncate`).
- **Kiểm định chống rò rỉ tự động:** `set(parent_sample_id) ∩ set(val_split.sample_id) == ∅` (đã pass `assert` trên cả hai tệp).
- **Kiểm định thủ công (spot-check):** Thực hiện trên ≥ 20 cặp ngẫu nhiên phân tầng 7 lĩnh vực trong `notebooks/eda_and_align.ipynb`.

## 4. Thống kê số lượng mẫu

### Run 1 — `data/splits/train_aligned_base.csv`
{_gran_table(base_df)}

### Run 2 — `data/augmented/aug_bidirectional.csv`
{_gran_table(aug_df)}

### Phân bố 7 lĩnh vực trong `aug_bidirectional.csv`
{chr(10).join(dom_lines)}

## 5. Cách sử dụng khi huấn luyện (Usage in Training)
- **Run 1 (`LoRA Base`):** `src/train_qlora.py --data_path data/splits/train_aligned_base.csv --epochs 1 --max_seq_len 3072`
- **Run 2 (`LoRA + Intrinsic Aug + Static Glossary`):** `src/train_qlora.py --data_path data/augmented/aug_bidirectional.csv --use_glossary --glossary_dropout 0.15 --epochs 1 --max_seq_len 3072`
- Luôn đánh giá trên tập cố định `data/splits/val_split.csv` (84 cặp) và `data/splits/val_fast.csv` (21 cặp) chưa qua tăng cường.
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(card, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Can chinh song song & tao du lieu Run 1 + Run 2.")
    parser.add_argument("--train_csv", type=Path, default=Path("data/splits/train_split.csv"))
    parser.add_argument("--val_csv", type=Path, default=Path("data/splits/val_split.csv"))
    parser.add_argument("--base_out", type=Path, default=Path("data/splits/train_aligned_base.csv"))
    parser.add_argument("--aug_out", type=Path, default=Path("data/augmented/aug_bidirectional.csv"))
    parser.add_argument("--card_out", type=Path, default=Path("data/augmented/data_card.md"))
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--base_pairs_per_dir", type=int, default=4000)
    parser.add_argument("--window_pairs_per_dir", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    train_df = pd.read_csv(args.train_csv, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    val_df = pd.read_csv(args.val_csv, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    val_ids = set(val_df["sample_id"].tolist())

    all_unit_pairs: list[dict[str, Any]] = []
    all_window_pairs: list[dict[str, Any]] = []
    all_doc_pairs: list[dict[str, Any]] = []
    aligned_docs = 0

    for row in train_df.itertuples(index=False):
        sid = row.sample_id
        dom = row.domain
        en_txt = normalize_nfc(row.english_markdown)
        vi_txt = normalize_nfc(row.vietnamese_markdown)

        # 1. Muc doc (toan van ban ngan <= 3072 tokens)
        ok_doc, en_t, vi_t = _passes_quality_gates(en_txt, vi_txt, tokenizer)
        if ok_doc:
            all_doc_pairs.append(
                {
                    "parent_sample_id": sid,
                    "domain": dom,
                    "granularity": "doc",
                    "en_text": en_txt.strip(),
                    "vi_text": vi_txt.strip(),
                    "en_toks": en_t,
                    "vi_toks": vi_t,
                }
            )

        # 2. Muc clause / section tu tang 1 split_structural_units
        units = align_document_units(en_txt, vi_txt, tokenizer)
        if units:
            aligned_docs += 1
            for u in units:
                u["parent_sample_id"] = sid
                u["domain"] = dom
            all_unit_pairs.extend(units)

            # 3. Muc window gop 2-3 dieu khoan lien ke cung subdoc
            wins = build_window_pairs(units, tokenizer)
            for w in wins:
                w["parent_sample_id"] = sid
                w["domain"] = dom
            all_window_pairs.extend(wins)

    print(
        f"Raw aligned from {aligned_docs}/{len(train_df)} docs: "
        f"unit_pairs={len(all_unit_pairs):,}, window_pairs={len(all_window_pairs):,}, doc_pairs={len(all_doc_pairs):,}"
    )

    # Subsampling phan tang cho Run 1 (clause + section) va Run 2 (base + doc + window)
    base_pairs = stratified_subsample_pairs(all_unit_pairs, args.base_pairs_per_dir, seed=args.seed)
    sampled_windows = stratified_subsample_pairs(all_window_pairs, args.window_pairs_per_dir, seed=args.seed + 1)
    aug_pairs = list(base_pairs) + list(all_doc_pairs) + list(sampled_windows)
    random.Random(args.seed + 2).shuffle(aug_pairs)

    base_df = to_bidirectional_df(base_pairs, prefix="base")
    aug_df = to_bidirectional_df(aug_pairs, prefix="aug")

    verify_output(base_df, val_ids, {"clause", "section"}, "train_aligned_base.csv")
    verify_output(aug_df, val_ids, {"doc", "section", "clause", "window"}, "aug_bidirectional.csv")

    write_csv(base_df, args.base_out)
    write_csv(aug_df, args.aug_out)

    # Tong token 2 chieu (bao gom prompt ~200 tokens/mau)
    base_tokens_m = sum(2 * (p["en_toks"] + p["vi_toks"] + 200) for p in base_pairs) / 1e6
    aug_tokens_m = sum(2 * (p["en_toks"] + p["vi_toks"] + 200) for p in aug_pairs) / 1e6

    stats = {
        "train_docs": len(train_df),
        "aligned_docs": aligned_docs,
        "raw_unit_pairs": len(all_unit_pairs),
        "raw_window_pairs": len(all_window_pairs),
        "raw_doc_pairs": len(all_doc_pairs),
        "base_tokens_m": base_tokens_m,
        "aug_tokens_m": aug_tokens_m,
    }
    write_data_card(args.card_out, base_df, aug_df, stats)

    print(f"\n[OK] Run 1 -> {args.base_out} ({len(base_df):,} rows, ~{base_tokens_m:.2f}M tokens/epoch)")
    print(base_df.groupby(["direction", "granularity"]).size().to_string())
    print(f"\n[OK] Run 2 -> {args.aug_out} ({len(aug_df):,} rows, ~{aug_tokens_m:.2f}M tokens/epoch)")
    print(aug_df.groupby(["direction", "granularity"]).size().to_string())
    print(f"\n[OK] Data Card -> {args.card_out}")


if __name__ == "__main__":
    main()
