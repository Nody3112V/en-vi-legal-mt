"""Bộ kiểm thử giao ước (contract tests) cho `src/prompt_builder.py`."""

from __future__ import annotations

import unicodedata
import unittest

from src.prompt_builder import (
    build_messages,
    build_training_example,
    format_prompt,
)


class _DummyQwen25Tokenizer:
    """Tokenizer giả lập không có tham số `enable_thinking` (đại diện cho họ Qwen2.5)."""

    def __init__(self) -> None:
        self.last_kwargs: dict = {}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.last_kwargs = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        }
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)


class _DummyQwen3Tokenizer:
    """Tokenizer giả lập có hỗ trợ tham số `enable_thinking` (đại diện cho họ Qwen3)."""

    def __init__(self) -> None:
        self.last_kwargs: dict = {}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        self.last_kwargs = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
        }
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)


class TestPromptBuilder(unittest.TestCase):
    """Kiểm thử 3 hàm giao ước `build_messages`, `build_training_example` và `format_prompt`."""

    def test_build_messages_en2vi_without_glossary(self) -> None:
        msgs = build_messages("Article 1. Scope of application", direction="en2vi")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn("English", msgs[0]["content"])
        self.assertIn("Vietnamese", msgs[0]["content"])
        self.assertIn("Article 1. Scope of application", msgs[1]["content"])
        self.assertNotIn("Glossary", msgs[1]["content"])

    def test_build_messages_vi2en_with_glossary_and_nfc(self) -> None:
        nfd_text = unicodedata.normalize("NFD", "Điều 1. Phạm vi điều chỉnh")
        nfd_term = unicodedata.normalize("NFD", "bất khả kháng")
        msgs = build_messages(
            nfd_text,
            direction="vi2en",
            glossary_pairs=[(nfd_term, "force majeure")],
        )
        self.assertEqual(len(msgs), 2)
        user_content = msgs[1]["content"]
        self.assertEqual(user_content, unicodedata.normalize("NFC", user_content))
        self.assertIn("bất khả kháng -> force majeure", user_content)
        self.assertIn("Điều 1. Phạm vi điều chỉnh", user_content)

    def test_build_messages_invalid_direction_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_messages("hello", direction="fr2vi")

    def test_build_training_example_appends_assistant_nfc(self) -> None:
        nfd_target = unicodedata.normalize("NFD", "Điều 1. Phạm vi áp dụng")
        msgs = build_training_example(
            source_text="Article 1. Scope of application",
            target_text=nfd_target,
            direction="en2vi",
            glossary_pairs=[("shall", "phải")],
        )
        self.assertEqual(len(msgs), 3)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
        self.assertEqual(
            msgs[2]["content"],
            unicodedata.normalize("NFC", nfd_target),
        )

    def test_format_prompt_qwen25_without_enable_thinking(self) -> None:
        tok = _DummyQwen25Tokenizer()
        msgs = build_messages("Article 1.", direction="en2vi")
        out = format_prompt(tok, msgs, add_generation_prompt=True)
        self.assertFalse(tok.last_kwargs["tokenize"])
        self.assertTrue(tok.last_kwargs["add_generation_prompt"])
        self.assertTrue(out.endswith("<assistant>"))

    def test_format_prompt_qwen3_forces_enable_thinking_false(self) -> None:
        tok = _DummyQwen3Tokenizer()
        msgs = build_messages("Article 1.", direction="en2vi")
        out = format_prompt(tok, msgs, add_generation_prompt=True)
        self.assertFalse(tok.last_kwargs["tokenize"])
        self.assertTrue(tok.last_kwargs["add_generation_prompt"])
        self.assertIs(tok.last_kwargs["enable_thinking"], False)
        self.assertTrue(out.endswith("<assistant>"))

    def test_format_prompt_training_no_generation_prompt(self) -> None:
        tok = _DummyQwen3Tokenizer()
        msgs = build_training_example("Article 1.", "Điều 1.", direction="en2vi")
        out = format_prompt(tok, msgs, add_generation_prompt=False)
        self.assertFalse(tok.last_kwargs["add_generation_prompt"])
        self.assertIs(tok.last_kwargs["enable_thinking"], False)
        self.assertFalse(out.endswith("<assistant>"))


if __name__ == "__main__":
    unittest.main()
