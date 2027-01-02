"""Tra cuu Static Legal Glossary 2 chieu (chuan hoa Unicode NFC, loc 'May <ngay/nam>').

Giao uoc dung chung cho `src/train_qlora.py` (TV2), `inference.py` (TV3) va `src/eval.py` (TV3):
- `load_glossary(path="data/glossary/legal_glossary.json") -> dict`
- `match_glossary_for_chunk(chunk_text, direction, glossary_data, domain=None, max_items=15) -> list[tuple[str, str]]`
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

# Phat hien thang "May" trong tieng Anh de khong khop nham dong tu tinh thai "may"
EN_MONTH_MAY_RE = re.compile(
    r"\b(?:May\.?[ \t]+\d{1,2}(?:st|nd|rd|th)?\b|"
    r"\d{1,2}(?:st|nd|rd|th)?[ \t]+(?:of[ \t]+)?May\b|"
    r"May,?[ \t]+(?:19|20)\d{2}\b|"
    r"(?:in|of|during|before|after|until|by|from|to)[ \t]+May\b)"
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def _collapse_lower(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().lower()


def _compile_term_regex(term: str, is_english: bool) -> re.Pattern[str]:
    low = _collapse_lower(term)
    escaped = re.escape(low)
    # Khong de "shall" khop chong len "shall not"
    if is_english and low == "shall":
        return re.compile(r"(?<!\w)shall(?!\s+not\b)(?!\w)")
    if is_english and low == "must":
        return re.compile(r"(?<!\w)must(?!\s+not\b)(?!\w)")
    return re.compile(rf"(?<!\w){escaped}(?!\w)")


def mask_english_month_may(text: str) -> str:
    """Thay the thang 'May' (thang 5) truoc khi khop dong tu tinh thai 'may'."""
    return EN_MONTH_MAY_RE.sub(" __MONTH__ ", text)


def _compile_glossary(data: dict[str, Any]) -> dict[str, Any]:
    """Chuan hoa NFC va tien bien dich regex cho tra cuu nhanh (khong thay doi schema JSON goc)."""
    compiled_modals = []
    for item in data.get("modals_and_conditions", []):
        en = _nfc(str(item.get("en", "")))
        vi = _nfc(str(item.get("vi", "")))
        if not en or not vi:
            continue
        en_vars = [_nfc(v) for v in item.get("en_variants", []) if str(v).strip()]
        vi_vars = [_nfc(v) for v in item.get("vi_variants", []) if str(v).strip()]
        compiled_modals.append(
            {
                "en": en,
                "vi": vi,
                "en_sub": _collapse_lower(en),
                "vi_sub": _collapse_lower(vi),
                "en_re": _compile_term_regex(en, is_english=True),
                "vi_re": _compile_term_regex(vi, is_english=False),
                "en_variants": [en] + [v for v in en_vars if v.lower() != en.lower()],
                "vi_variants": [vi] + [v for v in vi_vars if v.lower() != vi.lower()],
                "is_en_may": en.lower() == "may",
            }
        )
    compiled_modals.sort(key=lambda x: -len(x["en"]))

    compiled_terms = []
    for item in data.get("terms", []):
        en = _nfc(str(item.get("en", "")))
        vi = _nfc(str(item.get("vi", "")))
        if not en or not vi:
            continue
        domains = {_nfc(str(d)) for d in item.get("domains", []) if str(d).strip()}
        priority = int(item.get("priority", 2))
        en_vars = [_nfc(v) for v in item.get("en_variants", []) if str(v).strip()]
        vi_vars = [_nfc(v) for v in item.get("vi_variants", []) if str(v).strip()]
        compiled_terms.append(
            {
                "en": en,
                "vi": vi,
                "domains": domains,
                "priority": priority,
                "en_sub": _collapse_lower(en),
                "vi_sub": _collapse_lower(vi),
                "en_re": _compile_term_regex(en, is_english=True),
                "vi_re": _compile_term_regex(vi, is_english=False),
                "en_variants": [en] + [v for v in en_vars if v.lower() != en.lower()],
                "vi_variants": [vi] + [v for v in vi_vars if v.lower() != vi.lower()],
                "is_en_may": False,
            }
        )

    data["_compiled"] = {
        "modals": compiled_modals,
        "terms": compiled_terms,
    }
    return data


def load_glossary(path: str = "data/glossary/legal_glossary.json") -> dict[str, Any]:
    """Doc file JSON Glossary UTF-8, chuan hoa Unicode NFC va tien bien dich khoa tra cuu."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    # Chuan hoa NFC toan bo gia tri text trong dict goc
    for section in ("modals_and_conditions", "terms"):
        for item in raw.get(section, []):
            for key in ("en", "vi", "note"):
                if key in item and isinstance(item[key], str):
                    item[key] = _nfc(item[key])
            if "domains" in item and isinstance(item["domains"], list):
                item["domains"] = [_nfc(str(d)) for d in item["domains"]]
    return _compile_glossary(raw)


def ensure_compiled(glossary_data: dict[str, Any]) -> dict[str, Any]:
    if "_compiled" not in glossary_data:
        _compile_glossary(glossary_data)
    return glossary_data["_compiled"]


def match_glossary_for_chunk(
    chunk_text: str,
    direction: str,
    glossary_data: dict[str, Any],
    domain: str | None = None,
    max_items: int = 15,
) -> list[tuple[str, str]]:
    """Tim toi da `max_items` cap (source_term, target_term) xuat hien trong `chunk_text`.

    Thu tu uu tien:
    1. `modals_and_conditions` xuat hien trong chunk (loai 'May <ngay/nam>').
    2. `terms` khop dung `domain` (theo priority tang dan, cum dai truoc).
    3. `terms` chung (theo priority tang dan, cum dai truoc).
    """
    if not chunk_text or not chunk_text.strip() or max_items <= 0:
        return []
    if direction not in ("en2vi", "vi2en"):
        raise ValueError(f"Chieu dich khong hop le: {direction!r}")

    compiled = ensure_compiled(glossary_data)
    norm_text = unicodedata.normalize("NFC", chunk_text)
    norm_low = re.sub(r"\s+", " ", norm_text).lower()
    masked_may_low = re.sub(r"\s+", " ", mask_english_month_may(norm_text)).lower() if direction == "en2vi" else norm_low
    norm_domain = _nfc(domain) if domain else None

    src_key, tgt_key, sub_key, re_key = (
        ("en", "vi", "en_sub", "en_re") if direction == "en2vi" else ("vi", "en", "vi_sub", "vi_re")
    )

    results: list[tuple[str, str]] = []
    seen_src: set[str] = set()

    def _try_add(entry: dict[str, Any]) -> bool:
        src_term = entry[src_key]
        src_low = src_term.lower()
        if src_low in seen_src:
            return False
        haystack = masked_may_low if (direction == "en2vi" and entry.get("is_en_may")) else norm_low
        if entry[sub_key] in haystack and entry[re_key].search(haystack):
            seen_src.add(src_low)
            results.append((src_term, entry[tgt_key]))
            return True
        return False

    # 1. Modals & conditions (uu tien cum dai truoc theo chieu nguon)
    modals_sorted = sorted(compiled["modals"], key=lambda e: -len(e[src_key]))
    for entry in modals_sorted:
        if len(results) >= max_items:
            return results
        _try_add(entry)

    # 2. Terms khop domain truoc, sau do terms chung
    terms = compiled["terms"]
    if norm_domain:
        domain_terms = [t for t in terms if norm_domain in t["domains"]]
        other_terms = [t for t in terms if norm_domain not in t["domains"]]
    else:
        domain_terms = []
        other_terms = terms

    for bucket in (domain_terms, other_terms):
        bucket_sorted = sorted(bucket, key=lambda e: (e["priority"], -len(e[src_key])))
        for entry in bucket_sorted:
            if len(results) >= max_items:
                return results
            _try_add(entry)

    return results
