"""Bo metric danh gia thuat ngu va do chinh xac phap ly tu dong (TV1 -> TV3 `src/eval.py`).

Giao uoc v3.2:
- `compute_terminology_correctness(sources, preds, glossary_data, direction, refs=None) -> dict`
- `compute_terminology_consistency(sources, preds, glossary_data, direction, refs=None) -> dict`
- `compute_legal_auto_accuracy(sources, preds, direction) -> dict`
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.glossary import _collapse_lower, _compile_term_regex, ensure_compiled, mask_english_month_may

# ---------------------------------------------------------------------------
# Compiled patterns for Legal Translation Accuracy (v3.2)
# ---------------------------------------------------------------------------

DOC_CODE_RE = re.compile(
    r"\b(\d+/(?:[ \t]*\d{4}/)?[ \t]*[A-ZĐa-zđ0-9]+-[A-ZĐa-zđ0-9]+(?:-[A-ZĐa-zđ0-9]+)*)\b"
)

# Dates: cross-lingual canonicalization to (day, month, year) or (0, month, year)
VI_DATE_DMY_RE = re.compile(
    r"(?:ngày[ \t]+)?(\d{1,2})[ \t]+tháng[ \t]+(\d{1,2})[ \t]+năm[ \t]+(\d{4})",
    re.IGNORECASE,
)
VI_DATE_MY_RE = re.compile(
    r"tháng[ \t]+(\d{1,2})[ \t]+năm[ \t]+(\d{4})",
    re.IGNORECASE,
)
NUMERIC_DATE_DMY_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")

EN_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(EN_MONTHS.keys(), key=len, reverse=True))
EN_DATE_MDY_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?[ \t]+(\d{{1,2}})(?:st|nd|rd|th)?(?:,[ \t]*|[ \t]+)(\d{{4}})\b",
    re.IGNORECASE,
)
EN_DATE_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[ \t]+(?:of[ \t]+)?({_MONTH_ALT})\.?[ \t]+(\d{{4}})\b",
    re.IGNORECASE,
)
EN_DATE_MY_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?[ \t]+(\d{{4}})\b",
    re.IGNORECASE,
)

NUMBER_RE = re.compile(r"(?<![A-Za-zÀ-ỹ\d])(\d+(?:[.,]\d+)*%?)(?![A-Za-zÀ-ỹ\d])")

# Cross-references (Article/Điều, Clause/Khoản, Point/Điểm)
XREF_ART_RE = re.compile(r"\b(?:Article|Điều)[ \t]+(\d+[a-zA-ZđĐ]?)\b", re.IGNORECASE)
XREF_CLAUSE_RE = re.compile(r"\b(?:Clause|Khoản)[ \t]+(\d+)\b", re.IGNORECASE)
XREF_POINT_RE = re.compile(r"\b(?:Point|Điểm)[ \t]+([a-zđ])\b", re.IGNORECASE)

# Semantic modality & condition buckets (5 buckets)
MODAL_BUCKETS: dict[str, dict[str, re.Pattern[str]]] = {
    "obligation": {
        "en": re.compile(r"(?<!\w)(?:shall(?!\s+not\b)|must(?!\s+not\b)|have\s+the\s+obligation\s+to|is\s+obliged\s+to|are\s+obliged\s+to|is\s+responsible\s+for|are\s+responsible\s+for)(?!\w)", re.I),
        "vi": re.compile(r"(?<!\w)(?:phải|có\s+nghĩa\s+vụ|có\s+trách\s+nhiệm|bắt\s+buộc)(?!\w)", re.I),
    },
    "prohibition": {
        "en": re.compile(r"(?<!\w)(?:shall\s+not|must\s+not|may\s+not|(?:is|are)\s+prohibited\s+from|strictly\s+prohibited|forbidden)(?!\w)", re.I),
        "vi": re.compile(r"(?<!\w)(?:không\s+được|bị\s+nghiêm\s+cấm|nghiêm\s+cấm|bị\s+cấm)(?!\w)", re.I),
    },
    "permission": {
        "en": re.compile(r"(?<!\w)(?:may(?!\s+not\b)|(?:is|are)\s+entitled\s+to|(?:has|have)\s+the\s+right\s+to|(?:is|are)\s+permitted\s+to|(?:is|are)\s+allowed\s+to)(?!\w)", re.I),
        "vi": re.compile(r"(?<!\w)(?:có\s+quyền|được\s+phép|được\s+quyền|có\s+thể)(?!\w)", re.I),
    },
    "exception": {
        "en": re.compile(r"(?<!\w)(?:unless(?:\s+otherwise\s+provided)?|except(?:\s+(?:where|when|for|as))?|save\s+for)(?!\w)", re.I),
        "vi": re.compile(r"(?<!\w)(?:trừ\s+trường\s+hợp|trừ\s+khi|ngoại\s+trừ)(?!\w)", re.I),
    },
    "condition_override": {
        "en": re.compile(r"(?<!\w)(?:notwithstanding|provided\s+that|subject\s+to|on\s+condition\s+that)(?!\w)", re.I),
        "vi": re.compile(r"(?<!\w)(?:bất\s+kể|mặc\s+dù|với\s+điều\s+kiện(?:\s+là)?|tùy\s+thuộc\s+vào|tuân\s+theo)(?!\w)", re.I),
    },
}

# Structural patterns matching real legal corpus + Private Test Markdown fallbacks
BLANK_SEP_RE = re.compile(r"\n[ \t]*\n+")
ARTICLE_LINE_RE = re.compile(r"(?m)^[ \t]*(?:\*\*)?(?:Article|Điều)[ \t]+\d+[a-zA-ZđĐ]?(?:[ \t]*[\.:]|[ \t]*$)", re.I)
CHAPTER_LINE_RE = re.compile(r"(?m)^[ \t]*(?:\*\*)?(?:Chapter|Chương)[ \t]+(?:[IVXLCDM]+|\d+)\b", re.I)
CLAUSE_LINE_RE = re.compile(r"(?m)^[ \t]*\d+\.[ \t]+\S")
DECOR_LINE_RE = re.compile(r"(?m)^[ \t]*(?:-{4,}|\*{4,})[ \t]*")
QUOC_HIEU_RE = re.compile(r"CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM|SOCIALIST REPUBLIC OF VIET\s*NAM", re.I)
MD_HEADING_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+\S")
PIPE_TABLE_ROW_RE = re.compile(r"(?m)^[ \t]*\|.+\|[ \t]*$")


def _nfc(text: Any) -> str:
    if text is None:
        return ""
    return unicodedata.normalize("NFC", str(text))


def _ratio_sim(a: int, b: int) -> float:
    if a == 0 and b == 0:
        return 1.0
    if a == 0 or b == 0:
        return 0.0
    return min(a, b) / max(a, b)


def _strip_vi_diacritics_upper(s: str) -> str:
    s = s.replace("Đ", "D").replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", s)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", "", stripped).upper()


def _extract_doc_codes(text: str) -> set[str]:
    return {_strip_vi_diacritics_upper(m) for m in DOC_CODE_RE.findall(text)}


def _extract_dates_and_residual_numbers(text: str) -> tuple[set[tuple[int, int, int]], set[str]]:
    """Trich tap ngay chuan hoa xuyen ngon ngu (d, m, y) va tap so con lai."""
    dates: set[tuple[int, int, int]] = set()
    masked = text

    def _add_dmy(d: int, m: int, y: int) -> None:
        if 1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100:
            dates.add((d, m, y))

    for d_s, m_s, y_s in VI_DATE_DMY_RE.findall(masked):
        _add_dmy(int(d_s), int(m_s), int(y_s))
    masked = VI_DATE_DMY_RE.sub(" ", masked)

    for m_name, d_s, y_s in EN_DATE_MDY_RE.findall(masked):
        _add_dmy(int(d_s), EN_MONTHS[m_name.lower()], int(y_s))
    masked = EN_DATE_MDY_RE.sub(" ", masked)

    for d_s, m_name, y_s in EN_DATE_DMY_RE.findall(masked):
        _add_dmy(int(d_s), EN_MONTHS[m_name.lower()], int(y_s))
    masked = EN_DATE_DMY_RE.sub(" ", masked)

    for d_s, m_s, y_s in NUMERIC_DATE_DMY_RE.findall(masked):
        _add_dmy(int(d_s), int(m_s), int(y_s))
    masked = NUMERIC_DATE_DMY_RE.sub(" ", masked)

    for m_s, y_s in VI_DATE_MY_RE.findall(masked):
        m_i, y_i = int(m_s), int(y_s)
        if 1 <= m_i <= 12 and 1900 <= y_i <= 2100:
            dates.add((0, m_i, y_i))
    masked = VI_DATE_MY_RE.sub(" ", masked)

    for m_name, y_s in EN_DATE_MY_RE.findall(masked):
        y_i = int(y_s)
        if 1900 <= y_i <= 2100:
            dates.add((0, EN_MONTHS[m_name.lower()], y_i))
    masked = EN_DATE_MY_RE.sub(" ", masked)

    # Bo ma van ban truoc khi lay so de khong dem trung voi doc_codes
    masked = DOC_CODE_RE.sub(" ", masked)

    nums: set[str] = set()
    for raw_n in NUMBER_RE.findall(masked):
        has_pct = raw_n.endswith("%")
        core = raw_n[:-1] if has_pct else raw_n
        # Chuan hoa phan cach nghin / so 0 o dau (vd: 06 -> 6, 1.000.000 <-> 1,000,000)
        digits_only = re.sub(r"[.,]", "", core).lstrip("0") or "0"
        nums.add(digits_only + ("%" if has_pct else ""))

    return dates, nums


def _extract_cross_references(text: str) -> set[tuple[str, str]]:
    refs: set[tuple[str, str]] = set()
    for m in XREF_ART_RE.findall(text):
        refs.add(("art", m.lower().replace("đ", "d")))
    for m in XREF_CLAUSE_RE.findall(text):
        refs.add(("clause", m.lstrip("0") or "0"))
    for m in XREF_POINT_RE.findall(text):
        refs.add(("point", m.lower().replace("đ", "d")))
    return refs


def _iter_glossary_entries(glossary_data: dict[str, Any], direction: str) -> list[dict[str, Any]]:
    compiled = ensure_compiled(glossary_data)
    all_entries = compiled["modals"] + compiled["terms"]
    src_is_en = direction == "en2vi"
    tgt_is_en = not src_is_en

    prepared = []
    for e in all_entries:
        src_sub = e["en_sub"] if src_is_en else e["vi_sub"]
        src_re = e["en_re"] if src_is_en else e["vi_re"]
        tgt_vars = e["vi_variants"] if src_is_en else e["en_variants"]
        cache_key = "_vi_var_pairs" if src_is_en else "_en_var_pairs"
        if cache_key not in e:
            e[cache_key] = [(_collapse_lower(v), _compile_term_regex(v, is_english=tgt_is_en)) for v in tgt_vars]
        prepared.append(
            {
                "src_sub": src_sub,
                "src_re": src_re,
                "tgt_pairs": e[cache_key],
                "is_en_may": bool(e.get("is_en_may") and src_is_en),
            }
        )
    return prepared


# ---------------------------------------------------------------------------
# 1. Terminology Correctness (with optional ref_aware)
# ---------------------------------------------------------------------------

def compute_terminology_correctness(
    sources: list[str],
    preds: list[str],
    glossary_data: dict[str, Any],
    direction: str,
    refs: list[str] | None = None,
) -> dict[str, Any]:
    """Do ty le xuat hien dung thuat ngu dich tu Glossary khi thuat ngu nguon xuat hien."""
    if direction not in ("en2vi", "vi2en"):
        raise ValueError(f"Chieu dich khong hop le: {direction!r}")

    entries = _iter_glossary_entries(glossary_data, direction)
    matched_total = 0
    total_all = 0
    doc_scores: list[float] = []

    ref_matched_total = 0
    ref_total_all = 0
    ref_doc_scores: list[float] = []

    for idx, (raw_src, raw_pred) in enumerate(zip(sources, preds)):
        src_nfc = _nfc(raw_src)
        src_low = _collapse_lower(src_nfc)
        src_masked_low = _collapse_lower(mask_english_month_may(src_nfc)) if direction == "en2vi" else src_low
        pred_low = _collapse_lower(_nfc(raw_pred))
        ref_low = _collapse_lower(_nfc(refs[idx])) if refs is not None else None

        doc_m = doc_t = 0
        rdoc_m = rdoc_t = 0

        for e in entries:
            hay_src = src_masked_low if e["is_en_may"] else src_low
            if e["src_sub"] not in hay_src or not e["src_re"].search(hay_src):
                continue

            hit_pred = any(sub in pred_low and r.search(pred_low) for sub, r in e["tgt_pairs"])
            doc_t += 1
            if hit_pred:
                doc_m += 1

            if ref_low is not None:
                hit_ref = any(sub in ref_low and r.search(ref_low) for sub, r in e["tgt_pairs"])
                if hit_ref:
                    rdoc_t += 1
                    if hit_pred:
                        rdoc_m += 1

        if doc_t > 0:
            matched_total += doc_m
            total_all += doc_t
            doc_scores.append(doc_m / doc_t)

        if ref_low is not None and rdoc_t > 0:
            ref_matched_total += rdoc_m
            ref_total_all += rdoc_t
            ref_doc_scores.append(rdoc_m / rdoc_t)

    result: dict[str, Any] = {
        "micro": round(matched_total / total_all, 4) if total_all else 0.0,
        "macro": round(sum(doc_scores) / len(doc_scores), 4) if doc_scores else 0.0,
        "matched": matched_total,
        "total": total_all,
        "docs_evaluated": len(doc_scores),
    }
    if refs is not None:
        result["ref_aware"] = {
            "micro": round(ref_matched_total / ref_total_all, 4) if ref_total_all else 0.0,
            "macro": round(sum(ref_doc_scores) / len(ref_doc_scores), 4) if ref_doc_scores else 0.0,
            "matched": ref_matched_total,
            "total": ref_total_all,
            "docs_evaluated": len(ref_doc_scores),
        }
    return result


# ---------------------------------------------------------------------------
# 2. Terminology Consistency (deterministic formula V5 + optional ref_aware)
# ---------------------------------------------------------------------------

def compute_terminology_consistency(
    sources: list[str],
    preds: list[str],
    glossary_data: dict[str, Any],
    direction: str,
    refs: list[str] | None = None,
) -> dict[str, Any]:
    """Cong thuc tat dinh (khong can word aligner):
    - Loc thuat ngu nguon co c_src >= 2 trong tai lieu -> ty le khop lap min(c_tgt, c_src) / c_src.
    - Tinh them ty le bien the chiem da so max_variant_count / total_variant_count khi co nhieu bien the.
    - Neu truyen `refs`, tra them `ref_aware` chi tinh cac thuat ngu dich thuc su xuat hien trong `refs`.
    """
    if direction not in ("en2vi", "vi2en"):
        raise ValueError(f"Chieu dich khong hop le: {direction!r}")

    entries = _iter_glossary_entries(glossary_data, direction)

    doc_cons: list[float] = []
    all_term_ratios: list[float] = []
    variant_doms: list[float] = []

    ref_doc_cons: list[float] = []
    ref_term_ratios: list[float] = []

    for idx, (raw_src, raw_pred) in enumerate(zip(sources, preds)):
        src_nfc = _nfc(raw_src)
        src_low = _collapse_lower(src_nfc)
        src_masked_low = _collapse_lower(mask_english_month_may(src_nfc)) if direction == "en2vi" else src_low
        pred_low = _collapse_lower(_nfc(raw_pred))
        ref_low = _collapse_lower(_nfc(refs[idx])) if refs is not None else None

        doc_ratios: list[float] = []
        rdoc_ratios: list[float] = []

        for e in entries:
            hay_src = src_masked_low if e["is_en_may"] else src_low
            if e["src_sub"] not in hay_src:
                continue
            c_src = len(e["src_re"].findall(hay_src))
            if c_src < 2:
                continue

            var_counts = [len(r.findall(pred_low)) if sub in pred_low else 0 for sub, r in e["tgt_pairs"]]
            c_tgt_total = sum(var_counts)
            ratio = min(c_tgt_total, c_src) / c_src

            doc_ratios.append(ratio)
            all_term_ratios.append(ratio)

            if len(var_counts) >= 2 and c_tgt_total >= 2:
                variant_doms.append(max(var_counts) / c_tgt_total)

            if ref_low is not None:
                if any(sub in ref_low and r.search(ref_low) for sub, r in e["tgt_pairs"]):
                    rdoc_ratios.append(ratio)
                    ref_term_ratios.append(ratio)

        if doc_ratios:
            doc_cons.append(sum(doc_ratios) / len(doc_ratios))
        if ref_low is not None and rdoc_ratios:
            ref_doc_cons.append(sum(rdoc_ratios) / len(rdoc_ratios))

    result: dict[str, Any] = {
        "macro": round(sum(doc_cons) / len(doc_cons), 4) if doc_cons else 0.0,
        "micro": round(sum(all_term_ratios) / len(all_term_ratios), 4) if all_term_ratios else 0.0,
        "variant_dominance": round(sum(variant_doms) / len(variant_doms), 4) if variant_doms else 1.0,
        "repeated_term_instances": len(all_term_ratios),
        "docs_evaluated": len(doc_cons),
    }
    if refs is not None:
        result["ref_aware"] = {
            "macro": round(sum(ref_doc_cons) / len(ref_doc_cons), 4) if ref_doc_cons else 0.0,
            "micro": round(sum(ref_term_ratios) / len(ref_term_ratios), 4) if ref_term_ratios else 0.0,
            "repeated_term_instances": len(ref_term_ratios),
            "docs_evaluated": len(ref_doc_cons),
        }
    return result


# ---------------------------------------------------------------------------
# 3. Legal Translation Accuracy (Auto — 5 v3.2 axes)
# ---------------------------------------------------------------------------

def compute_legal_auto_accuracy(
    sources: list[str],
    preds: list[str],
    direction: str,
) -> dict[str, Any]:
    """Do ty le bao toan 5 khia canh phap ly: modals_conditions, numbers_dates,
    doc_codes, cross_references va markdown_structure."""
    if direction not in ("en2vi", "vi2en"):
        raise ValueError(f"Chieu dich khong hop le: {direction!r}")

    src_lang, tgt_lang = ("en", "vi") if direction == "en2vi" else ("vi", "en")

    modal_scores: list[float] = []
    num_date_scores: list[float] = []
    date_scores: list[float] = []
    code_scores: list[float] = []
    xref_scores: list[float] = []
    struct_scores: list[float] = []

    for raw_src, raw_pred in zip(sources, preds):
        src = _nfc(raw_src)
        pred = _nfc(raw_pred)

        # 1. Modals & conditions (5 nhom nghia; tinh den dac thu 'shall' thuong an trong tieng Viet)
        src_m = mask_english_month_may(src) if src_lang == "en" else src
        pred_m = mask_english_month_may(pred) if tgt_lang == "en" else pred
        b_sims = []
        for bname, patterns in MODAL_BUCKETS.items():
            cs = len(patterns[src_lang].findall(src_m))
            cp = len(patterns[tgt_lang].findall(pred_m))
            if cs == 0 and cp == 0:
                continue
            if bname in ("obligation", "permission"):
                if cs > 0 and cp > 0:
                    # Tieng Anh dung 'shall'/'may' day hon tieng Viet ~3-4 lan -> chuan hoa nguong de khong phat oan ban dich chuan
                    if direction == "en2vi":
                        b_sims.append(0.5 + 0.5 * min(1.0, cp / max(1.0, cs * 0.25)))
                    else:
                        b_sims.append(0.5 + 0.5 * min(1.0, cp / max(1.0, cs)))
                else:
                    b_sims.append(0.0)
            else:
                # Prohibition, exception, condition_override: yeu cau can bang so luong chat hon
                b_sims.append(_ratio_sim(cs, cp))
        if b_sims:
            modal_scores.append(sum(b_sims) / len(b_sims))

        # 2. Numbers & cross-lingual dates
        s_dates, s_nums = _extract_dates_and_residual_numbers(src)
        p_dates, p_nums = _extract_dates_and_residual_numbers(pred)
        nd_parts = []
        if s_dates:
            d_rec = len(s_dates & p_dates) / len(s_dates)
            date_scores.append(d_rec)
            nd_parts.append(d_rec)
        if s_nums:
            nd_parts.append(len(s_nums & p_nums) / len(s_nums))
        if nd_parts:
            num_date_scores.append(sum(nd_parts) / len(nd_parts))

        # 3. Document codes (chuan hoa bo dau tieng Viet ND<->NĐ, QD<->QĐ, CD<->CĐ)
        s_codes = _extract_doc_codes(src)
        if s_codes:
            p_codes = _extract_doc_codes(pred)
            code_scores.append(len(s_codes & p_codes) / len(s_codes))

        # 4. Cross-references (Article/Dieu, Clause/Khoan, Point/Diem + so)
        s_xrefs = _extract_cross_references(src)
        if s_xrefs:
            p_xrefs = _extract_cross_references(pred)
            xref_scores.append(len(s_xrefs & p_xrefs) / len(s_xrefs))

        # 5. Markdown & legal layout structure
        st_parts = [
            _ratio_sim(len(BLANK_SEP_RE.findall(src)), len(BLANK_SEP_RE.findall(pred))),
        ]
        for pat in (ARTICLE_LINE_RE, CHAPTER_LINE_RE, CLAUSE_LINE_RE, DECOR_LINE_RE, MD_HEADING_RE, PIPE_TABLE_ROW_RE):
            cs = len(pat.findall(src))
            cp = len(pat.findall(pred))
            if cs > 0 or cp > 0:
                st_parts.append(_ratio_sim(cs, cp))
        if QUOC_HIEU_RE.search(src):
            st_parts.append(1.0 if QUOC_HIEU_RE.search(pred) else 0.0)
        struct_scores.append(sum(st_parts) / len(st_parts))

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 1.0

    axes = {
        "modals_conditions": _avg(modal_scores),
        "numbers_dates": _avg(num_date_scores),
        "dates_only": _avg(date_scores),
        "doc_codes": _avg(code_scores),
        "cross_references": _avg(xref_scores),
        "markdown_structure": _avg(struct_scores),
    }
    core_keys = ("modals_conditions", "numbers_dates", "doc_codes", "cross_references", "markdown_structure")
    axes["overall"] = round(sum(axes[k] for k in core_keys) / len(core_keys), 4)
    axes["docs_evaluated"] = len(sources)
    return axes
