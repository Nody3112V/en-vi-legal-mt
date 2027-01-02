"""Nguồn sự thật duy nhất để dựng prompt dịch máy văn bản pháp luật Anh – Việt hai chiều.

Được import và dùng chung giống hệt nhau bởi cả huấn luyện QLoRA (`src/train_qlora.py`)
và suy luận local (`inference.py`) nhằm tránh sai lệch định dạng train/inference.
"""

from __future__ import annotations

import inspect
import unicodedata
from typing import Any

VALID_DIRECTIONS = ("en2vi", "vi2en")

_SYSTEM_PROMPTS: dict[str, str] = {
    "en2vi": (
        "You are a professional English-to-Vietnamese legal translator. "
        "Translate accurately, preserving legal rights, obligations, conditions, exceptions, "
        "numbers, dates/deadlines, document codes, cross-references, and original Markdown/whitespace layout. "
        "Use consistent legal terminology. Output ONLY the Vietnamese translation without preamble, notes, or code fences."
    ),
    "vi2en": (
        "You are a professional Vietnamese-to-English legal translator. "
        "Translate accurately, preserving legal rights, obligations, conditions, exceptions, "
        "numbers, dates/deadlines, document codes, cross-references, and original Markdown/whitespace layout. "
        "Use consistent legal terminology. Output ONLY the English translation without preamble, notes, or code fences."
    ),
}

_DIRECTION_HEADERS: dict[str, str] = {
    "en2vi": "Translate the following legal text from English to Vietnamese:",
    "vi2en": "Translate the following legal text from Vietnamese to English:",
}


def _normalize_nfc(text: str) -> str:
    """Chuẩn hóa chuỗi về dạng Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def _validate_direction(direction: str) -> str:
    """Kiểm tra chiều dịch hợp lệ ('en2vi' hoặc 'vi2en')."""
    if direction not in VALID_DIRECTIONS:
        raise ValueError(
            f"Chiều dịch không hợp lệ: {direction!r}. Chỉ chấp nhận một trong {VALID_DIRECTIONS}."
        )
    return direction


def build_messages(
    source_text: str,
    direction: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Tạo danh sách messages chuẩn cho bài toán dịch pháp luật hai chiều.

    Tham số:
        source_text: Đoạn văn bản nguồn cần dịch.
        direction: Chiều dịch ('en2vi' hoặc 'vi2en').
        glossary_pairs: Danh sách cặp thuật ngữ pháp lý tĩnh (từ_nguồn, từ_đích) tùy chọn.

    Trả về:
        Danh sách 2 dict gồm role `system` và `user` tương thích với `apply_chat_template`.
    """
    direction = _validate_direction(direction)
    clean_source = _normalize_nfc(source_text)

    user_parts: list[str] = [_DIRECTION_HEADERS[direction]]

    # Chèn khối thuật ngữ pháp lý tĩnh nếu chunk có khớp từ điển
    if glossary_pairs:
        glossary_lines = [
            f"- {_normalize_nfc(src).strip()} -> {_normalize_nfc(tgt).strip()}"
            for src, tgt in glossary_pairs
            if src and tgt and str(src).strip() and str(tgt).strip()
        ]
        if glossary_lines:
            user_parts.append("Legal Glossary (follow strictly):\n" + "\n".join(glossary_lines))

    user_parts.append(clean_source)
    user_content = "\n\n".join(user_parts)

    return [
        {"role": "system", "content": _SYSTEM_PROMPTS[direction]},
        {"role": "user", "content": user_content},
    ]


def build_training_example(
    source_text: str,
    target_text: str,
    direction: str,
    glossary_pairs: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Tạo mẫu hội thoại huấn luyện đầy đủ gồm `system`, `user` và bản dịch đích `assistant`."""
    messages = build_messages(
        source_text=source_text,
        direction=direction,
        glossary_pairs=glossary_pairs,
    )
    messages.append({"role": "assistant", "content": _normalize_nfc(target_text)})
    return messages


def format_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Định dạng messages bằng chat template của tokenizer; tự tắt chế độ thinking trên họ Qwen3."""
    apply_fn = tokenizer.apply_chat_template
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }

    # Tự động phát hiện xem apply_chat_template có hỗ trợ enable_thinking hay không (họ Qwen3)
    supports_thinking = False
    try:
        sig = inspect.signature(apply_fn)
        params = sig.parameters
        if "enable_thinking" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            supports_thinking = True
    except (TypeError, ValueError):
        supports_thinking = False

    if supports_thinking:
        try:
            return apply_fn(messages, enable_thinking=False, **kwargs)
        except TypeError:
            pass

    return apply_fn(messages, **kwargs)
