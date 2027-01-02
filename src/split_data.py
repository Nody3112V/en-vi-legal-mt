"""Khu trung lap noi dung, chuan hoa Unicode NFC va chia phan tang 90/10 theo category (seed=42)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_COLS = ["sample_id", "domain", "english_markdown", "vietnamese_markdown"]
PUBLIC_COLS = ["sample_id", "english_markdown", "vietnamese_markdown"]


def resolve_input_file(filename: str, raw_dir: Path, fallback_xlsx: str | None = None) -> Path:
    search_dirs = (Path("data"), raw_dir, Path("."))
    for d in search_dirs:
        p = d / filename
        if p.is_file():
            return p
    if fallback_xlsx:
        for d in search_dirs:
            p = d / fallback_xlsx
            if p.is_file():
                return p
    raise FileNotFoundError(f"Khong tim thay {filename} trong data/, {raw_dir} hoac thu muc goc.")


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, dtype={"sample_id": str}, keep_default_na=False)
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)


def normalize_nfc(value: object) -> str:
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value))


def content_hash(text: str) -> str:
    compact = re.sub(r"\s+", " ", normalize_nfc(text)).strip()
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def extract_domain(df: pd.DataFrame) -> pd.Series:
    if "category" in df.columns and (df["category"].astype(str).str.strip() != "").all():
        return df["category"].astype(str).str.strip()
    return df["sample_id"].astype(str).str.split("/").str[0].str.strip()


def deduplicate_train(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Loai bo cac cap trung noi dung theo thanh phan lien thong tren (en_hash, vi_hash)."""
    n = len(df)
    en_hashes = [content_hash(s) for s in df["english_markdown"]]
    vi_hashes = [content_hash(s) for s in df["vietnamese_markdown"]]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_en: dict[str, int] = {}
    seen_vi: dict[str, int] = {}
    for i, (eh, vh) in enumerate(zip(en_hashes, vi_hashes)):
        if eh in seen_en:
            union(seen_en[eh], i)
        else:
            seen_en[eh] = i
        if vh in seen_vi:
            union(seen_vi[vh], i)
        else:
            seen_vi[vh] = i

    keep_idx = [i for i in range(n) if find(i) == i]
    dropped_ids = [df["sample_id"].iloc[i] for i in range(n) if find(i) != i]
    return df.iloc[keep_idx].reset_index(drop=True), dropped_ids


def select_val_fast(val_df: pd.DataFrame, per_domain: int = 3) -> pd.DataFrame:
    """Chon 3 bai dai dien (ngan - vua - dai) cho moi linh vuc tu ben trong val_split."""
    picked_parts = []
    for _, group in val_df.groupby("domain", sort=True):
        if len(group) < per_domain:
            raise ValueError(f"Linh vuc chi co {len(group)} bai, khong du {per_domain} bai.")
        ranked = group.assign(
            _total_len=group["english_markdown"].str.len() + group["vietnamese_markdown"].str.len()
        ).sort_values(["_total_len", "sample_id"], kind="mergesort")
        n = len(ranked)
        idxs = [round(q * (n - 1)) for q in (0.15, 0.50, 0.85)]
        if len(set(idxs)) < per_domain:
            idxs = [0, n // 2, n - 1]
        picked_parts.append(ranked.iloc[idxs].drop(columns=["_total_len"]))
    return pd.concat(picked_parts, ignore_index=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )


def verify_splits(out_dir: Path, unique_train_len: int, raw_public_ids: list[str]) -> None:
    tr = pd.read_csv(out_dir / "train_split.csv", encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    va = pd.read_csv(out_dir / "val_split.csv", encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    vf = pd.read_csv(out_dir / "val_fast.csv", encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    pt = pd.read_csv(out_dir / "public_test.csv", encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)

    assert list(tr.columns) == SPLIT_COLS
    assert list(va.columns) == SPLIT_COLS
    assert list(vf.columns) == SPLIT_COLS
    assert list(pt.columns) == PUBLIC_COLS

    assert len(tr) + len(va) == unique_train_len
    assert len(set(tr["sample_id"]) & set(va["sample_id"])) == 0
    # Chong ro ri noi dung giua train va val theo hash EN & VI
    assert len({content_hash(s) for s in tr["english_markdown"]} & {content_hash(s) for s in va["english_markdown"]}) == 0
    assert len({content_hash(s) for s in tr["vietnamese_markdown"]} & {content_hash(s) for s in va["vietnamese_markdown"]}) == 0

    assert set(vf["sample_id"]).issubset(set(va["sample_id"]))
    assert len(vf) == 21 and (vf["domain"].value_counts() == 3).all()
    assert tr["domain"].nunique() == 7 and va["domain"].nunique() == 7
    assert len(pt) == 50 and pt["sample_id"].tolist() == raw_public_ids

    for name, df in (("train", tr), ("val", va), ("val_fast", vf), ("public_test", pt)):
        for col in ("english_markdown", "vietnamese_markdown"):
            assert (df[col].str.len() > 0).all(), f"Con o rong trong {name}.{col}"
            nfd = sum(unicodedata.normalize("NFC", s) != s for s in df[col])
            assert nfd == 0, f"Con {nfd} bai chua chuan NFC trong {name}.{col}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Khu trung lap, chuan hoa NFC & chia train/val phan tang.")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = resolve_input_file("en-vi-train.csv", args.raw_dir)
    public_path = resolve_input_file("en-vi-public_test.csv", args.raw_dir, fallback_xlsx="en-vi-public_test.xlsx")

    raw_train = read_table(train_path)
    raw_public = read_table(public_path)

    for df in (raw_train, raw_public):
        for col in ("english_markdown", "vietnamese_markdown"):
            df[col] = df[col].map(normalize_nfc)

    dedup_train, dropped_ids = deduplicate_train(raw_train)
    dedup_train["domain"] = extract_domain(dedup_train)

    train_df, val_df = train_test_split(
        dedup_train[SPLIT_COLS],
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=dedup_train["domain"],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    val_fast_df = select_val_fast(val_df, per_domain=3)
    public_df = raw_public[PUBLIC_COLS].reset_index(drop=True)

    write_csv(train_df, args.out_dir / "train_split.csv")
    write_csv(val_df, args.out_dir / "val_split.csv")
    write_csv(val_fast_df, args.out_dir / "val_fast.csv")
    write_csv(public_df, args.out_dir / "public_test.csv")

    verify_splits(args.out_dir, len(dedup_train), raw_public["sample_id"].tolist())

    vf_char_ratio = (
        (val_fast_df["english_markdown"].str.len().sum() + val_fast_df["vietnamese_markdown"].str.len().sum())
        / (val_df["english_markdown"].str.len().sum() + val_df["vietnamese_markdown"].str.len().sum())
    )
    print(f"Split v3.2 OK -> {args.out_dir}")
    print(f"  raw_train   : {len(raw_train)} -> dedup {len(dedup_train)} (da loai {len(dropped_ids)} cap trung)")
    print(f"  dropped_ids : {dropped_ids}")
    print(f"  train_split : {len(train_df)} rows")
    print(f"  val_split   : {len(val_df)} rows")
    print(f"  val_fast    : {len(val_fast_df)} rows ({vf_char_ratio:.1%} ky tu cua val_split)")
    print(f"  public_test : {len(public_df)} rows")
    print("\nPhan bo 7 linh vuc (train / val / val_fast):")
    summary = pd.DataFrame({
        "train": train_df["domain"].value_counts(),
        "val": val_df["domain"].value_counts(),
        "val_fast": val_fast_df["domain"].value_counts(),
    }).sort_index()
    print(summary.to_string())


if __name__ == "__main__":
    main()
