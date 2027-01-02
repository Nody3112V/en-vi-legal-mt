"""Two-tier legal document chunker, lossless reconstructor, and post-processor.

Tier 1 (`split_structural_units`): Pure structural segmentation shared with TV1's
`src/aligner.py` (NO token-budget merging or splitting) to prevent EN-VI boundary
drift caused by token length differences.

Tier 2 (`split_markdown_chunks`): Calls Tier 1, isolates Markdown pipe tables,
splits oversized units, and merges short consecutive units to fit `max_chunk_tokens`
for TV3's `inference.py`.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# ---------------------------------------------------------------------------
# Compiled structural regexes (grounded in real corpus inspection v3.2)
# ---------------------------------------------------------------------------

# Candidate Article / Điều lines:
# - No mandatory blank line before (real data often omits blank lines between clauses)
# - Supports optional bold `**`, `.`, `:`, `.-`, `:-`, or end-of-line
# - Rejects closing-quote citations like `Article 31."`
ARTICLE_RE = re.compile(
    r"(?m)^[ \t]*(?:\*\*)?(?:Article|Điều|ARTICLE|ĐIỀU)[ \t]+"
    r"(\d+[a-zA-ZđĐ]?)(?:[ \t]*[\.:]-?(?![\"”\u201d])|[ \t]*$)"
)

CHAPTER_RE = re.compile(
    r"(?m)^[ \t]*(?:\*\*)?(?:Chapter|Chương|CHAPTER|CHƯƠNG)[ \t]+"
    r"(?:[IVXLCDM]+|\d+)\b"
)

ROMAN_SECTION_RE = re.compile(
    r"(?m)^[ \t]*(?:\*\*)?(?:(?:Part|Phần|PART|PHẦN)[ \t]+)?([IVXLCDM]+)\.[ \t]+\S"
)

NUMBERED_CLAUSE_RE = re.compile(r"(?m)^[ \t]*(\d+)\.[ \t]+\S")
CLAUSE_SPLIT_RE = re.compile(r"(?m)^[ \t]*\d+\.[ \t]+")
POINT_SPLIT_RE = re.compile(r"(?m)^[ \t]*[a-zđ]\)[ \t]+")
BLANK_LINE_SPLIT_RE = re.compile(r"\n[ \t]*\n+")

# Structural heading prefix used to prevent orphan headings before Article/Điều
STRUCT_HEADING_PREFIX_RE = re.compile(
    r"^[ \t]*(?:\*\*)?(?:Chapter|Chương|CHAPTER|CHƯƠNG|"
    r"Part|Phần|PART|PHẦN|"
    r"Section|Mục|SECTION|MỤC|"
    r"Subsection|Tiểu mục|SUBSECTION|TIỂU MỤC|"
    r"Annex|Appendix|Phụ lục|ANNEX|APPENDIX|PHỤ LỤC|"
    r"Regulation|Regulations|Quy chế|Quy định|REGULATION|REGULATIONS|QUY CHẾ|QUY ĐỊNH)\b",
    re.IGNORECASE,
)

# Markdown ATX heading line (fallback / Private Test)
MD_HEADING_LINE_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+\S")

# Sub-document reset markers (Decision + attached Regulation/Charter/Annex)
SUBDOC_MARKER_RE = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:Chapter[ \t]+I\b|Chương[ \t]+I\b|"
    r"QUY CHẾ\b|QUY ĐỊNH\b|REGULATIONS?\b|CHARTER\b|ĐIỀU LỆ\b|"
    r"PHỤ LỤC\b|ANNEX\b|APPENDIX\b)"
)

# Markdown list item line (bullet or numbered)
LIST_ITEM_LINE_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.|[a-zđ]\))[ \t]+")

# Markdown pipe table separator row: e.g. `| --- | :---: | ---: |` or `--- | ---`
TABLE_SEP_LINE_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*$"
)

# Post-processing regexes
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
THINK_DANGLING_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
OUTER_FENCE_RE = re.compile(
    r"\A[ \t]*```(?:markdown|md|text)?[ \t]*\n(.*?)\n[ \t]*```[ \t]*\Z",
    re.DOTALL | re.IGNORECASE,
)
PREAMBLE_LINE_RE = re.compile(
    r"\A[ \t]*(?:"
    r"dưới đây là bản dịch[^\n:]*:|"
    r"bản dịch(?:\s+tiếng\s+(?:việt|anh))?[^\n:]*:|"
    r"here is the(?:\s+(?:vietnamese|english))?\s+translation[^\n:]*:|"
    r"the(?:\s+(?:vietnamese|english))?\s+translation(?:\s+is)?[^\n:]*:|"
    r"(?:vietnamese|english)\s+translation[^\n:]*:|"
    r"translation[^\n:]*:"
    r")[ \t]*\n+",
    re.IGNORECASE,
)

# Document codes: e.g., `123/2015/NĐ-CP`, `54/2003/ ND-CP`, `09/2004/QĐ-BNG`, `11/CT-TTg`
DOC_CODE_RE = re.compile(
    r"\b(\d+/(?:[ \t]*\d{4}/)?[ \t]*[A-ZĐa-zđ0-9]+-[A-ZĐa-zđ0-9]+(?:-[A-ZĐa-zđ0-9]+)*)\b"
)

# Cross-references to articles
CROSS_REF_RE = re.compile(r"\b(?:Article|Điều)[ \t]+(\d+[a-zA-ZđĐ]?)\b", re.IGNORECASE)

# Date patterns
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
    rf"\b({_MONTH_ALT})\.?[ \t]+(\d{{1,2}})(?:st|nd|rd|th)?,?[ \t]+(\d{{4}})\b",
    re.IGNORECASE,
)
EN_DATE_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[ \t]+(?:of[ \t]+)?({_MONTH_ALT})\.?[ \t]+(\d{{4}})\b",
    re.IGNORECASE,
)

# Numbers (with optional decimal/thousands separators and optional `%`)
NUMBER_RE = re.compile(r"(?<![A-Za-zÀ-ỹ\d])(\d+(?:[.,]\d+)*%?)(?![A-Za-zÀ-ỹ\d])")

LEADING_SEP_RE = re.compile(r"^(?:[ \t]*\n)+")
TRAILING_SEP_RE = re.compile(r"(?:\n[ \t]*)+$")


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    if not text:
        return ""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", norm)


def _split_separators(raw: str) -> tuple[str, str, str]:
    """Split raw slice into (leading_sep, core_text, trailing_sep).

    Preserves ALL horizontal indentation spaces on content lines (crucial for
    two-column Quốc hiệu – Tiêu ngữ headers) and guarantees:
        leading_sep + core_text + trailing_sep == raw
    """
    if not raw:
        return "", "", ""
    lead_m = LEADING_SEP_RE.match(raw)
    lead_end = lead_m.end() if lead_m else 0
    leading_sep = raw[:lead_end]
    rest = raw[lead_end:]

    trail_m = TRAILING_SEP_RE.search(rest)
    if trail_m:
        trailing_sep = rest[trail_m.start():]
        core_text = rest[:trail_m.start()]
    else:
        trailing_sep = ""
        core_text = rest
    return leading_sep, core_text, trailing_sep


def _parse_article_base(raw_num: str) -> int:
    m = re.match(r"\d+", raw_num)
    return int(m.group(0)) if m else -1


def _roman_to_int(roman: str) -> int | None:
    roman = roman.upper()
    if not roman or not re.fullmatch(r"[IVXLCDM]+", roman):
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(roman):
        val = values[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if 1 <= total <= 100 else None


def _count_tokens(text: str, tokenizer: Any = None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    # Heuristic fallback (~4 chars/token) when tokenizer is omitted in unit tests
    return max(1, (len(text) + 3) // 4)


def _count_pipe_cols(line: str) -> int:
    """Count columns in a Markdown pipe table line, ignoring escaped pipes."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    parts = re.split(r"(?<!\\)\|", stripped)
    return len(parts)


def _is_pipe_table_block(text: str) -> bool:
    """Return True if `text` is primarily a Markdown pipe table."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return False
    has_sep = any(TABLE_SEP_LINE_RE.match(ln) for ln in lines)
    if not has_sep:
        return False
    pipe_lines = sum(1 for ln in lines if "|" in ln)
    return pipe_lines == len(lines)


def _is_standalone_heading(text: str) -> bool:
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines or len(lines) > 3:
        return False
    first = lines[0].strip()
    if MD_HEADING_LINE_RE.match(first):
        return True
    if STRUCT_HEADING_PREFIX_RE.match(first) and len(text) <= 220:
        return True
    return False


# ---------------------------------------------------------------------------
# Tier 1 helpers: Article / subdoc filtering & orphan heading pulling
# ---------------------------------------------------------------------------

def _is_valid_subdoc_reset(
    candidates: list[re.Match[str]],
    idx: int,
    last_int: int,
    prev_end: int,
    text: str,
) -> bool:
    """Check whether a candidate `Article 1` / `Điều 1` resets into a sub-document."""
    between = text[prev_end:candidates[idx].start()]
    has_marker = bool(SUBDOC_MARKER_RE.search(between))

    lookahead_ints = [
        _parse_article_base(candidates[j].group(1))
        for j in range(idx + 1, min(idx + 4, len(candidates)))
    ]

    # Case 1: Next sequential candidate continues the new sub-document (e.g. 1 -> 2)
    # before resuming the old numbering (last_int + 1)
    for nxt in lookahead_ints:
        if nxt == 2 and nxt != last_int + 1:
            return True
        if nxt == last_int + 1:
            return False

    # Case 2: Clear sub-document heading marker (Chapter I / QUY CHẾ / PHỤ LỤC)
    # and the immediately next candidate is NOT last_int + 1
    if has_marker and (not lookahead_ints or lookahead_ints[0] != last_int + 1):
        return True

    # Case 3: Last article in document and preceded by a sub-doc marker (1-article annex)
    if has_marker and idx == len(candidates) - 1:
        return True

    return False


def _filter_article_candidates(
    candidates: list[re.Match[str]],
    text: str,
) -> list[tuple[re.Match[str], int, str]]:
    """Filter raw Article/Điều matches into a monotonic sequence with `subdoc_idx`.

    Returns list of `(match, subdoc_idx, raw_article_num)`.
    """
    if not candidates:
        return []

    # Require the first valid article to start at 1 (prevents Circulars quoting
    # Điều 2..9 inside Roman-numeral sections from being misclassified).
    start_idx: int | None = None
    for i, m in enumerate(candidates):
        if _parse_article_base(m.group(1)) == 1:
            start_idx = i
            break
    if start_idx is None:
        return []

    accepted: list[tuple[re.Match[str], int, str]] = []
    subdoc_idx = 0
    first_m = candidates[start_idx]
    last_raw = first_m.group(1)
    last_int = _parse_article_base(last_raw)
    accepted.append((first_m, subdoc_idx, last_raw))
    prev_end = first_m.end()

    for i in range(start_idx + 1, len(candidates)):
        m = candidates[i]
        raw_num = m.group(1)
        base_int = _parse_article_base(raw_num)

        # Normal monotonic progression (allows e.g. 12 -> 12a -> 12b or minor skips up to +3)
        if (last_int < base_int <= last_int + 3) or (
            base_int == last_int and raw_num.lower() != last_raw.lower()
        ):
            accepted.append((m, subdoc_idx, raw_num))
            last_raw = raw_num
            last_int = base_int
            prev_end = m.end()
            continue

        # Valid reset to Article 1 / Điều 1 (Decision + attached Regulation/Charter)
        if base_int == 1 and last_int >= 1:
            if _is_valid_subdoc_reset(candidates, i, last_int, prev_end, text):
                subdoc_idx += 1
                accepted.append((m, subdoc_idx, raw_num))
                last_raw = raw_num
                last_int = base_int
                prev_end = m.end()
                continue

        # Otherwise treat as an out-of-order quoted reference and skip.

    # Guard against a single stray "Article 1." in a long non-Article document
    if len(accepted) == 1 and len(text) > 15_000:
        return []
    return accepted


def _is_heading_block(block: str) -> bool:
    """Return True if a short text block is a Chapter/Part/Section/Regulation heading."""
    stripped = block.strip()
    if not stripped or len(stripped) > 260:
        return False
    lines = [ln.strip() for ln in stripped.split("\n") if ln.strip()]
    if len(lines) > 4:
        return False
    if STRUCT_HEADING_PREFIX_RE.match(lines[0]):
        return True
    if MD_HEADING_LINE_RE.match(lines[0]):
        return True
    return False


def _pull_heading_boundary(text: str, art_start: int, prev_split: int) -> int:
    """Pull a split boundary upward to include attached Chapter/Section/Regulation headings."""
    if art_start <= prev_split:
        return art_start

    prefix = text[prev_split:art_start]
    # Collect spans of non-empty blocks separated by blank lines
    block_spans: list[tuple[int, int]] = []
    pos = 0
    for sep_m in BLANK_LINE_SPLIT_RE.finditer(prefix):
        if sep_m.start() > pos:
            block_spans.append((pos, sep_m.start()))
        pos = sep_m.end()
    if pos < len(prefix):
        block_spans.append((pos, len(prefix)))

    if not block_spans:
        return art_start

    # Check up to 2 short blocks immediately preceding the article.
    # Also support the common pattern where `Chapter I\nGENERAL PROVISIONS\nArticle 1.`
    # shares no blank line between heading and Article line.
    last_start, last_end = block_spans[-1]
    if last_end == len(prefix):
        # The last block touches art_start directly (no blank line before Article)
        inline_lines = prefix[last_start:last_end].splitlines(keepends=True)
        heading_start_rel = None
        offset = last_start
        # Scan up to 3 lines immediately above Article
        check_from = max(0, len(inline_lines) - 4)
        for ln_idx, ln in enumerate(inline_lines):
            if ln_idx >= check_from and STRUCT_HEADING_PREFIX_RE.match(ln.strip()):
                heading_start_rel = offset
                break
            offset += len(ln)
        if heading_start_rel is not None:
            # Verify lines between heading and Article are short title lines
            mid_text = prefix[heading_start_rel:last_end]
            if len(mid_text) <= 300 and len([l for l in mid_text.splitlines() if l.strip()]) <= 4:
                candidate = prev_split + heading_start_rel
                # Also look 1 block further up if it's another heading (e.g. QUY CHẾ above Chương I)
                if len(block_spans) >= 2:
                    b_s, b_e = block_spans[-2]
                    if _is_heading_block(prefix[b_s:b_e]):
                        candidate = prev_split + b_s
                return candidate
        return art_start

    # Normal case: blank line(s) between previous block and Article
    chosen_rel = art_start - prev_split
    pulled = 0
    for b_s, b_e in reversed(block_spans):
        if pulled >= 2:
            break
        block = prefix[b_s:b_e]
        if _is_heading_block(block):
            chosen_rel = b_s
            pulled += 1
        else:
            break
    return prev_split + chosen_rel


def _build_units_from_spans(
    text: str,
    spans: list[tuple[int, int, int, str | None]],
) -> list[dict]:
    """Convert `(start, end, subdoc_idx, article_num)` spans into Tier 1 dicts."""
    units: list[dict] = []
    for start, end, subdoc_idx, article_num in spans:
        raw = text[start:end]
        if not raw.strip():
            continue
        leading_sep, core_text, trailing_sep = _split_separators(raw)
        if not core_text:
            continue
        units.append(
            {
                "unit_id": len(units),
                "subdoc_idx": subdoc_idx,
                "article_num": article_num,
                "text": core_text,
                "leading_sep": leading_sep,
                "trailing_sep": trailing_sep,
                "is_table": _is_pipe_table_block(core_text),
            }
        )
    return units


def _filter_monotonic_roman(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    start_idx = None
    for i, m in enumerate(matches):
        if _roman_to_int(m.group(1)) == 1:
            start_idx = i
            break
    if start_idx is None:
        return []
    accepted = [matches[start_idx]]
    last_val = 1
    for m in matches[start_idx + 1:]:
        val = _roman_to_int(m.group(1))
        if val is not None and last_val < val <= last_val + 3:
            accepted.append(m)
            last_val = val
    return accepted


def _filter_monotonic_int(matches: list[re.Match[str]], max_jump: int = 2) -> list[re.Match[str]]:
    start_idx = None
    for i, m in enumerate(matches):
        if int(m.group(1)) == 1:
            start_idx = i
            break
    if start_idx is None:
        return []
    accepted = [matches[start_idx]]
    last_val = 1
    for m in matches[start_idx + 1:]:
        val = int(m.group(1))
        if last_val < val <= last_val + max_jump:
            accepted.append(m)
            last_val = val
    return accepted


def _spans_from_boundary_matches(
    text: str,
    matches: list[re.Match[str]],
) -> list[tuple[int, int, int, str | None]]:
    spans: list[tuple[int, int, int, str | None]] = []
    if matches[0].start() > 0 and text[:matches[0].start()].strip():
        spans.append((0, matches[0].start(), 0, None))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        spans.append((m.start(), end, 0, None))
    return spans


def split_structural_units(text: str) -> list[dict]:
    """Tier 1 (shared with TV1's `src/aligner.py`): pure structural segmentation.

    Does NOT merge or split by token budget. Splits real Vietnamese/English legal
    documents into Preamble + Articles (`(subdoc_idx, article_num)`) supporting
    resetting to `Article 1`/`Điều 1` in Decisions with attached Regulations,
    while filtering out-of-order citations. Falls back cleanly for non-Article
    documents: Chapter/Chương -> Roman sections (I., II.) -> numbered clauses
    (1., 2.) -> blank-line paragraphs.

    Each returned dict has keys:
        {"unit_id", "subdoc_idx", "article_num", "text",
         "leading_sep", "trailing_sep", "is_table"}
    """
    norm = _normalize_text(text)
    if not norm.strip():
        return []

    # Primary strategy: Article / Điều monotonic sequence with subdoc reset detection
    raw_art_matches = list(ARTICLE_RE.finditer(norm))
    accepted_arts = _filter_article_candidates(raw_art_matches, norm)
    if accepted_arts:
        split_points: list[tuple[int, int, str]] = []
        prev_boundary = 0
        for m, s_idx, art_num in accepted_arts:
            boundary = _pull_heading_boundary(norm, m.start(), prev_boundary)
            if boundary < prev_boundary:
                boundary = m.start()
            split_points.append((boundary, s_idx, art_num))
            prev_boundary = m.end()

        spans: list[tuple[int, int, int, str | None]] = []
        first_start = split_points[0][0]
        if first_start > 0:
            spans.append((0, first_start, 0, None))
        for i, (start, s_idx, art_num) in enumerate(split_points):
            end = split_points[i + 1][0] if i + 1 < len(split_points) else len(norm)
            if end > start:
                spans.append((start, end, s_idx, art_num))
        return _build_units_from_spans(norm, spans)

    # Fallback 1: Chapter / Chương headings
    chap_matches = list(CHAPTER_RE.finditer(norm))
    if len(chap_matches) >= 2:
        return _build_units_from_spans(norm, _spans_from_boundary_matches(norm, chap_matches))

    # Fallback 2: Roman numeral sections (I., II., III., ...)
    roman_matches = _filter_monotonic_roman(list(ROMAN_SECTION_RE.finditer(norm)))
    if len(roman_matches) >= 2:
        return _build_units_from_spans(norm, _spans_from_boundary_matches(norm, roman_matches))

    # Fallback 3: Top-level numbered clauses (1., 2., 3., ...)
    num_matches = _filter_monotonic_int(list(NUMBERED_CLAUSE_RE.finditer(norm)), max_jump=2)
    if len(num_matches) >= 2:
        return _build_units_from_spans(norm, _spans_from_boundary_matches(norm, num_matches))

    # Fallback 4: Blank-line paragraphs
    spans = []
    pos = 0
    for sep_m in BLANK_LINE_SPLIT_RE.finditer(norm):
        if sep_m.start() > pos:
            spans.append((pos, sep_m.end(), 0, None))
            pos = sep_m.end()
    if pos < len(norm):
        spans.append((pos, len(norm), 0, None))
    return _build_units_from_spans(norm, spans)


# ---------------------------------------------------------------------------
# Tier 2 helpers: Pipe tables, progressive splitting & token-budget merging
# ---------------------------------------------------------------------------

def _isolate_pipe_tables(raw_text: str) -> list[tuple[str, bool]]:
    """Split a text segment into alternating `(segment_text, is_table)` slices.

    Guarantees `"".join(seg for seg, _ in result) == raw_text`.
    """
    lines = raw_text.splitlines(keepends=True)
    if len(lines) < 2:
        return [(raw_text, False)]

    segments: list[tuple[str, bool]] = []
    buf: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        # A pipe table begins with a header line containing `|`, followed by a separator line
        if (
            i + 1 < n
            and "|" in lines[i]
            and TABLE_SEP_LINE_RE.match(lines[i + 1].rstrip("\n"))
        ):
            if buf:
                segments.append(("".join(buf), False))
                buf = []
            tbl_lines = [lines[i], lines[i + 1]]
            j = i + 2
            while j < n and lines[j].strip() and "|" in lines[j]:
                tbl_lines.append(lines[j])
                j += 1
            segments.append(("".join(tbl_lines), True))
            i = j
        else:
            buf.append(lines[i])
            i += 1

    if buf:
        segments.append(("".join(buf), False))
    return segments


def _split_oversized_table(
    table_text: str,
    leading_sep: str,
    trailing_sep: str,
    article_num: str | None,
    tokenizer: Any,
    max_chunk_tokens: int,
) -> list[dict]:
    """Split a Markdown pipe table > max_chunk_tokens repeating header + separator."""
    lines = table_text.split("\n")
    if len(lines) <= 2:
        return [
            {
                "article_num": article_num,
                "text": table_text,
                "leading_sep": leading_sep,
                "trailing_sep": trailing_sep,
                "is_table": True,
            }
        ]

    header_lines = lines[:2]
    header_block = "\n".join(header_lines)
    data_rows = lines[2:]

    groups: list[list[str]] = []
    cur_rows: list[str] = []
    for row in data_rows:
        candidate = header_block + "\n" + "\n".join(cur_rows + [row])
        if cur_rows and _count_tokens(candidate, tokenizer) > max_chunk_tokens:
            groups.append(cur_rows)
            cur_rows = [row]
        else:
            cur_rows.append(row)
    if cur_rows:
        groups.append(cur_rows)

    chunks: list[dict] = []
    for idx, grp in enumerate(groups):
        part_text = header_block + "\n" + "\n".join(grp)
        chunks.append(
            {
                "article_num": article_num,
                "text": part_text,
                "leading_sep": leading_sep if idx == 0 else "\n\n",
                "trailing_sep": trailing_sep if idx == len(groups) - 1 else "",
                "is_table": True,
            }
        )
    return chunks


def _split_by_match_starts(raw: str, pattern: re.Pattern[str]) -> list[str]:
    """Split `raw` right before regex match starts, keeping separators intact."""
    starts = [m.start() for m in pattern.finditer(raw) if m.start() > 0]
    if not starts:
        return [raw]
    parts: list[str] = []
    prev = 0
    for s in starts:
        parts.append(raw[prev:s])
        prev = s
    parts.append(raw[prev:])
    return parts


def _split_paragraphs_keep_lists(raw: str) -> list[str]:
    """Split on blank lines while keeping contiguous Markdown list blocks atomic."""
    pieces: list[str] = []
    pos = 0
    for m in BLANK_LINE_SPLIT_RE.finditer(raw):
        pieces.append(raw[pos:m.end()])
        pos = m.end()
    if pos < len(raw):
        pieces.append(raw[pos:])
    if len(pieces) <= 1:
        return pieces

    def _is_list_block(p: str) -> bool:
        non_empty = [ln for ln in p.split("\n") if ln.strip()]
        return bool(non_empty) and bool(LIST_ITEM_LINE_RE.match(non_empty[0]))

    grouped: list[str] = [pieces[0]]
    for p in pieces[1:]:
        if _is_list_block(grouped[-1]) and _is_list_block(p):
            grouped[-1] += p
        else:
            grouped.append(p)
    return grouped


def _split_hard_words(raw: str, tokenizer: Any, max_chunk_tokens: int) -> list[str]:
    """Last-resort word-boundary split preserving exact whitespace."""
    tokens = re.findall(r"\S+\s*|\s+", raw)
    if len(tokens) <= 1:
        return [raw]
    parts: list[str] = []
    buf = ""
    for tok in tokens:
        cand = buf + tok
        if buf and _count_tokens(cand, tokenizer) > max_chunk_tokens:
            parts.append(buf)
            buf = tok
        else:
            buf = cand
    if buf:
        parts.append(buf)
    return parts


def _split_raw_oversized(
    raw: str,
    tokenizer: Any,
    max_chunk_tokens: int,
    level: int = 0,
) -> list[str]:
    """Recursively split a non-table raw slice so every piece fits `max_chunk_tokens`."""
    if not raw or _count_tokens(raw, tokenizer) <= max_chunk_tokens:
        return [raw]

    if level == 0:
        parts = _split_by_match_starts(raw, CLAUSE_SPLIT_RE)
    elif level == 1:
        parts = _split_by_match_starts(raw, POINT_SPLIT_RE)
    elif level == 2:
        parts = _split_paragraphs_keep_lists(raw)
    elif level == 3:
        # Plain blank-line split (breaks oversized list blocks)
        parts = []
        pos = 0
        for m in BLANK_LINE_SPLIT_RE.finditer(raw):
            parts.append(raw[pos:m.end()])
            pos = m.end()
        if pos < len(raw):
            parts.append(raw[pos:])
    elif level == 4:
        parts = raw.splitlines(keepends=True)
    else:
        return _split_hard_words(raw, tokenizer, max_chunk_tokens)

    if len(parts) <= 1:
        return _split_raw_oversized(raw, tokenizer, max_chunk_tokens, level + 1)

    # Greedily pack adjacent small sub-parts, recursing on any single oversized sub-part
    result: list[str] = []
    buf = ""
    for p in parts:
        if _count_tokens(p, tokenizer) > max_chunk_tokens:
            if buf:
                result.append(buf)
                buf = ""
            result.extend(_split_raw_oversized(p, tokenizer, max_chunk_tokens, level + 1))
        elif buf and _count_tokens(buf + p, tokenizer) > max_chunk_tokens:
            result.append(buf)
            buf = p
        else:
            buf += p
    if buf:
        result.append(buf)
    return result


def split_markdown_chunks(
    text: str,
    tokenizer: Any = None,
    max_chunk_tokens: int = 1024,
) -> list[dict]:
    """Tier 2 (for TV3's `inference.py`): token-budgeted, structure-preserving chunks.

    Calls `split_structural_units(text)`, isolates Markdown pipe tables (repeating
    header + separator if a single table exceeds `max_chunk_tokens`), recursively
    splits oversized units, and merges short consecutive non-table pieces up to
    `max_chunk_tokens`.

    Each returned dict has keys:
        {"chunk_id", "article_num", "text", "leading_sep", "trailing_sep", "is_table"}
    """
    norm = _normalize_text(text)
    if not norm.strip():
        return []

    units = split_structural_units(norm)
    has_articles = any(u["article_num"] is not None for u in units)

    # Step A: Isolate pipe tables & split oversized units
    pieces: list[dict] = []
    for u_idx, unit in enumerate(units):
        raw_unit = unit["leading_sep"] + unit["text"] + unit["trailing_sep"]
        unit_tok = _count_tokens(unit["text"], tokenizer)
        is_preamble_standalone = (
            u_idx == 0
            and has_articles
            and unit["article_num"] is None
            and unit_tok >= 80
        )

        segments = _isolate_pipe_tables(raw_unit)
        # Fast path: single non-table segment already fits budget
        if len(segments) == 1 and not segments[0][1] and unit_tok <= max_chunk_tokens:
            pieces.append(
                {
                    "article_num": unit["article_num"],
                    "text": unit["text"],
                    "leading_sep": unit["leading_sep"],
                    "trailing_sep": unit["trailing_sep"],
                    "is_table": False,
                    "_standalone": is_preamble_standalone,
                }
            )
            continue

        for seg_raw, is_tbl in segments:
            if not seg_raw.strip():
                # Attach pure whitespace separator to previous piece if present
                if pieces:
                    pieces[-1]["trailing_sep"] += seg_raw
                continue
            lead, core, trail = _split_separators(seg_raw)
            if not core:
                continue

            if is_tbl:
                if _count_tokens(core, tokenizer) > max_chunk_tokens:
                    sub_tables = _split_oversized_table(
                        core, lead, trail, unit["article_num"], tokenizer, max_chunk_tokens
                    )
                    for st in sub_tables:
                        st["_standalone"] = True
                        pieces.append(st)
                else:
                    pieces.append(
                        {
                            "article_num": unit["article_num"],
                            "text": core,
                            "leading_sep": lead,
                            "trailing_sep": trail,
                            "is_table": True,
                            "_standalone": True,
                        }
                    )
            else:
                if _count_tokens(core, tokenizer) <= max_chunk_tokens:
                    pieces.append(
                        {
                            "article_num": unit["article_num"],
                            "text": core,
                            "leading_sep": lead,
                            "trailing_sep": trail,
                            "is_table": False,
                            "_standalone": is_preamble_standalone,
                        }
                    )
                else:
                    # Keep original leading/trailing separators exact across sub-splits
                    sub_raws = _split_raw_oversized(seg_raw, tokenizer, max_chunk_tokens)
                    carry_sep = ""
                    for sr in sub_raws:
                        if not sr.strip():
                            carry_sep += sr
                            continue
                        s_lead, s_core, s_trail = _split_separators(carry_sep + sr)
                        carry_sep = ""
                        if not s_core:
                            continue
                        pieces.append(
                            {
                                "article_num": unit["article_num"],
                                "text": s_core,
                                "leading_sep": s_lead,
                                "trailing_sep": s_trail,
                                "is_table": False,
                                "_standalone": is_preamble_standalone,
                            }
                        )
                    if carry_sep and pieces:
                        pieces[-1]["trailing_sep"] += carry_sep

    # Step B: Greedily merge consecutive short non-table pieces up to max_chunk_tokens
    merged: list[dict] = []
    for p in pieces:
        if not merged:
            merged.append(p)
            continue

        prev = merged[-1]
        can_merge = (
            not prev["is_table"]
            and not p["is_table"]
            and not prev.get("_standalone", False)
            and not p.get("_standalone", False)
        )
        if can_merge:
            candidate_text = prev["text"] + prev["trailing_sep"] + p["leading_sep"] + p["text"]
            if _count_tokens(candidate_text, tokenizer) <= max_chunk_tokens:
                prev["text"] = candidate_text
                prev["trailing_sep"] = p["trailing_sep"]
                if prev["article_num"] is None and p["article_num"] is not None:
                    prev["article_num"] = p["article_num"]
                continue

        # Avoid leaving a standalone heading as the previous chunk when merging is blocked only by budget?
        # (Already merged whenever it fits; for non-table standalone preamble we leave it clean.)
        if (
            not prev["is_table"]
            and not p["is_table"]
            and _is_standalone_heading(prev["text"])
            and not p.get("_standalone", False)
        ):
            candidate_text = prev["text"] + prev["trailing_sep"] + p["leading_sep"] + p["text"]
            if _count_tokens(candidate_text, tokenizer) <= int(max_chunk_tokens * 1.15):
                prev["text"] = candidate_text
                prev["trailing_sep"] = p["trailing_sep"]
                if prev["article_num"] is None and p["article_num"] is not None:
                    prev["article_num"] = p["article_num"]
                continue

        merged.append(p)

    # Final schema normalization
    return [
        {
            "chunk_id": idx,
            "article_num": c["article_num"],
            "text": c["text"],
            "leading_sep": c["leading_sep"],
            "trailing_sep": c["trailing_sep"],
            "is_table": c["is_table"],
        }
        for idx, c in enumerate(merged)
    ]


def reconstruct_markdown(translated_chunks: list[dict]) -> str:
    """Reassemble chunks ordered by `chunk_id`, preserving original separators."""
    if not translated_chunks:
        return ""
    ordered = sorted(translated_chunks, key=lambda c: c["chunk_id"])
    joined = "".join(
        f"{c.get('leading_sep', '')}{c.get('text', '')}{c.get('trailing_sep', '')}"
        for c in ordered
    )
    return _normalize_text(joined)


# ---------------------------------------------------------------------------
# Post-processing & deterministic fidelity verification
# ---------------------------------------------------------------------------

def _normalize_doc_code(code: str) -> str:
    """Strip Vietnamese diacritics (Đ->D, NFKD), spaces, and uppercase for matching."""
    cleaned = code.replace("Đ", "D").replace("đ", "d")
    cleaned = unicodedata.normalize("NFKD", cleaned)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned.upper()


def _normalize_number(num_str: str) -> str:
    """Normalize decimal/thousands separators for cross-locale comparison."""
    has_pct = num_str.endswith("%")
    core = num_str[:-1] if has_pct else num_str
    # Strip trailing punctuation edge cases handled by regex; normalize `,` and `.`
    if "." in core and "," in core:
        # Assume the rightmost separator is decimal
        if core.rfind(",") > core.rfind("."):
            core = core.replace(".", "").replace(",", ".")
        else:
            core = core.replace(",", "")
    elif "," in core:
        parts = core.split(",")
        if all(len(p) == 3 for p in parts[1:]):
            core = "".join(parts)
        elif len(parts) == 2:
            core = ".".join(parts)
        else:
            core = "".join(parts)
    elif "." in core:
        parts = core.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3):
            # Likely thousands grouping (e.g. 1.000.000 or 1.500)
            core = "".join(parts)
    # Remove redundant leading zeros on integer part
    if "." in core:
        ip, dp = core.split(".", 1)
        ip = ip.lstrip("0") or "0"
        dp = dp.rstrip("0")
        core = f"{ip}.{dp}" if dp else ip
    else:
        core = core.lstrip("0") or "0"
    return f"{core}%" if has_pct else core


def _extract_dates(text: str) -> set[tuple[int, ...]]:
    """Extract normalized numeric date tuples `(d, m, y)` or `(m, y)`."""
    dates: set[tuple[int, ...]] = set()
    for m in VI_DATE_DMY_RE.finditer(text):
        dates.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in NUMERIC_DATE_DMY_RE.finditer(text):
        dates.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in EN_DATE_MDY_RE.finditer(text):
        month = EN_MONTHS[m.group(1).lower()]
        dates.add((int(m.group(2)), month, int(m.group(3))))
    for m in EN_DATE_DMY_RE.finditer(text):
        month = EN_MONTHS[m.group(2).lower()]
        dates.add((int(m.group(1)), month, int(m.group(3))))
    # Month-year only (if not already covered by a full dmy date)
    for m in VI_DATE_MY_RE.finditer(text):
        mo, yr = int(m.group(1)), int(m.group(2))
        if not any(len(d) == 3 and d[1] == mo and d[2] == yr for d in dates):
            dates.add((mo, yr))
    return dates


def _extract_doc_codes(text: str) -> set[str]:
    return {_normalize_doc_code(m.group(1)) for m in DOC_CODE_RE.finditer(text)}


def _extract_cross_refs(text: str) -> set[str]:
    return {m.group(1).lower() for m in CROSS_REF_RE.finditer(text)}


def _extract_numbers(text: str) -> set[str]:
    # Strip doc codes first so numbers inside codes aren't double-counted noisily
    without_codes = DOC_CODE_RE.sub(" ", text)
    return {_normalize_number(m.group(1)) for m in NUMBER_RE.finditer(without_codes)}


def _check_pipe_table_columns(source_text: str, pred_text: str) -> list[str]:
    warnings: list[str] = []
    src_segs = [seg for seg, is_tbl in _isolate_pipe_tables(source_text) if is_tbl]
    if not src_segs:
        return warnings
    pred_segs = [seg for seg, is_tbl in _isolate_pipe_tables(pred_text) if is_tbl]
    if len(pred_segs) != len(src_segs):
        warnings.append(
            f"table_count_mismatch: source={len(src_segs)}, pred={len(pred_segs)}"
        )
        return warnings
    for idx, (s_tbl, p_tbl) in enumerate(zip(src_segs, pred_segs)):
        s_cols = [_count_pipe_cols(ln) for ln in s_tbl.split("\n") if ln.strip()]
        p_cols = [_count_pipe_cols(ln) for ln in p_tbl.split("\n") if ln.strip()]
        if s_cols and p_cols:
            if s_cols[0] != p_cols[0] or any(c != p_cols[0] for c in p_cols):
                warnings.append(
                    f"table_col_mismatch[{idx}]: source_header={s_cols[0]}, pred_cols={p_cols[:5]}"
                )
    return warnings


def postprocess_translation(
    raw_output: str,
    source_chunk: str,
    direction: str = "en2vi",
) -> tuple[str, list[str]]:
    """Clean raw LLM output and emit deterministic legal-fidelity warnings.

    Returns `(cleaned_text, warnings)`.
    """
    cleaned = _normalize_text(raw_output)
    src = _normalize_text(source_chunk)
    warnings: list[str] = []

    # 1. Remove any stray <think>...</think> reasoning blocks
    if "<think>" in cleaned.lower():
        cleaned = THINK_BLOCK_RE.sub("", cleaned)
        cleaned = THINK_DANGLING_RE.sub("", cleaned)
    _, cleaned, _ = _split_separators(cleaned)

    # 2. Strip common LLM preamble lines
    cleaned = PREAMBLE_LINE_RE.sub("", cleaned)

    # 3. Strip outer markdown code fence if source does not start with one
    src_stripped = src.lstrip()
    if not src_stripped.startswith("```"):
        fence_m = OUTER_FENCE_RE.match(cleaned.strip("\n"))
        if fence_m:
            cleaned = fence_m.group(1)

    # Trim outer blank lines introduced by LLM while preserving horizontal indentation
    _, cleaned, _ = _split_separators(cleaned)

    if not cleaned:
        warnings.append("empty_output")
        return cleaned, warnings

    # 4. Deterministic fidelity checks
    src_codes = _extract_doc_codes(src)
    pred_codes = _extract_doc_codes(cleaned)
    missing_codes = sorted(src_codes - pred_codes)
    if missing_codes:
        warnings.append(f"missing_doc_codes({direction}): {missing_codes[:5]}")

    src_dates = _extract_dates(src)
    pred_dates = _extract_dates(cleaned)
    missing_dates = sorted(src_dates - pred_dates)
    if missing_dates:
        warnings.append(f"missing_dates({direction}): {missing_dates[:5]}")

    src_refs = _extract_cross_refs(src)
    pred_refs = _extract_cross_refs(cleaned)
    missing_refs = sorted(src_refs - pred_refs)
    if missing_refs:
        warnings.append(f"missing_cross_refs({direction}): {missing_refs[:5]}")

    src_nums = _extract_numbers(src)
    pred_nums = _extract_numbers(cleaned)
    # Exclude day/month/year numbers already covered cleanly by matching dates
    date_nums = {str(x) for d in src_dates for x in d}
    missing_nums = sorted((src_nums - pred_nums) - date_nums)
    if missing_nums:
        warnings.append(f"missing_numbers({direction}): {missing_nums[:8]}")

    warnings.extend(_check_pipe_table_columns(src, cleaned))

    return cleaned, warnings
