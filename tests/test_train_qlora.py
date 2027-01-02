"""Bộ kiểm thử đơn vị (TDD unit tests) cho `src/train_qlora.py` và `scripts/merge_lora_fp16.py`.

Chạy hoàn toàn offline trên CPU, kiểm chứng:
1. `load_aligned_dataset`: đọc đúng schema 7 cột, chuẩn hóa NFC, chặn rò rỉ với `val_split.csv`,
   và lấy mẫu con phân tầng cân bằng theo `(direction, domain)`.
2. `tokenize_completion_only`: tách ranh giới BPE chính xác giữa prompt và bản dịch thụt lề
   khoảng trắng, gán `labels = -100` cho toàn bộ prompt, giữ `eos_token_id` ở cuối completion,
   và filter-drop (trả về `None`) thay vì cắt cụt khi vượt `max_seq_len`.
3. `prepare_tokenized_records`: tích hợp `src/glossary.py` và áp dụng `glossary_dropout` tất định theo `seed`.
4. `CompletionOnlyCollator`: right-padding chuẩn cho `input_ids`, `attention_mask` (`0`) và `labels` (`-100`).
5. `assert_param_limit` & kiểm tra chặn merge trên mô hình 4-bit/8-bit trong `scripts/merge_lora_fp16.py`.
"""

from __future__ import annotations

import csv
import tempfile
import unicodedata
import unittest
from pathlib import Path

import pandas as pd

from scripts.merge_lora_fp16 import (
    assert_not_quantized_base,
    assert_param_limit,
    build_model_card,
)
from src.train_qlora import (
    CompletionOnlyCollator,
    load_aligned_dataset,
    prepare_tokenized_records,
    tokenize_completion_only,
)


class _WhitespaceCharTokenizer:
    """Tokenizer giả lập tái hiện bẫy gộp BPE giữa '\\n' cuối prompt và dấu cách đầu bản dịch."""

    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Mô phỏng gộp token "\n  " thành 1 ID đặc biệt (999) nếu không tách ranh giới trước
        merged = text.replace("\n  ", "\u2581")
        ids: list[int] = []
        i = 0
        while i < len(merged):
            if merged.startswith("<|im_end|>\n", i):
                ids.append(self.eos_token_id)
                i += len("<|im_end|>\n")
            elif merged[i] == "\u2581":
                ids.append(999)
                i += 1
            else:
                ids.append((ord(merged[i]) % 200) + 10)
                i += 1
        return ids


class _FakeParam:
    def __init__(self, count: int) -> None:
        self._count = count

    def numel(self) -> int:
        return self._count


class _FakeModel:
    def __init__(
        self,
        param_counts: list[int],
        is_loaded_in_4bit: bool = False,
        is_loaded_in_8bit: bool = False,
    ) -> None:
        self._params = [_FakeParam(c) for c in param_counts]
        self.is_loaded_in_4bit = is_loaded_in_4bit
        self.is_loaded_in_8bit = is_loaded_in_8bit

    def parameters(self):
        return iter(self._params)


class TestTrainQLoRAAndMerge(unittest.TestCase):
    """Kiểm thử giao ước offline cho `src/train_qlora.py` và `scripts/merge_lora_fp16.py`."""

    def _write_csv(self, path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_load_aligned_dataset_nfc_and_leakage_guard(self) -> None:
        cols = [
            "aug_id",
            "parent_sample_id",
            "domain",
            "granularity",
            "direction",
            "source_text",
            "target_text",
        ]
        val_cols = ["sample_id", "domain", "english_markdown", "vietnamese_markdown"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_csv = tmp_dir / "train.csv"
            val_csv = tmp_dir / "val.csv"

            nfd_vi = unicodedata.normalize("NFD", "Điều 1. Phạm vi điều chỉnh")
            self._write_csv(
                train_csv,
                [
                    {
                        "aug_id": "a1",
                        "parent_sample_id": "Quyen_dan_su/1",
                        "domain": "Quyen_dan_su",
                        "granularity": "clause",
                        "direction": "en2vi",
                        "source_text": "Article 1. Governing scope",
                        "target_text": nfd_vi,
                    },
                    {
                        "aug_id": "a2",
                        "parent_sample_id": "Quyen_dan_su/1",
                        "domain": "Quyen_dan_su",
                        "granularity": "clause",
                        "direction": "vi2en",
                        "source_text": nfd_vi,
                        "target_text": "Article 1. Governing scope",
                    },
                ],
                cols,
            )
            self._write_csv(
                val_csv,
                [
                    {
                        "sample_id": "Quyen_dan_su/999",
                        "domain": "Quyen_dan_su",
                        "english_markdown": "EN",
                        "vietnamese_markdown": "VI",
                    }
                ],
                val_cols,
            )

            df = load_aligned_dataset(train_csv, val_split_path=val_csv, seed=42)
            self.assertEqual(len(df), 2)
            for txt in df["target_text"]:
                self.assertEqual(txt, unicodedata.normalize("NFC", txt))

            # Gài mẫu rò rỉ trùng sample_id với tập val -> bắt buộc ném ValueError
            self._write_csv(
                val_csv,
                [
                    {
                        "sample_id": "Quyen_dan_su/1",
                        "domain": "Quyen_dan_su",
                        "english_markdown": "EN",
                        "vietnamese_markdown": "VI",
                    }
                ],
                val_cols,
            )
            with self.assertRaises(ValueError):
                load_aligned_dataset(train_csv, val_split_path=val_csv, seed=42)

    def test_load_aligned_dataset_stratified_subsampling(self) -> None:
        cols = [
            "aug_id",
            "parent_sample_id",
            "domain",
            "granularity",
            "direction",
            "source_text",
            "target_text",
        ]
        rows = []
        for idx in range(20):
            dom = "Bat_dong_san" if idx < 10 else "So_huu_tri_tue"
            for direction in ("en2vi", "vi2en"):
                rows.append(
                    {
                        "aug_id": f"{idx}_{direction}",
                        "parent_sample_id": f"{dom}/{idx}",
                        "domain": dom,
                        "granularity": "clause",
                        "direction": direction,
                        "source_text": f"Source {idx}",
                        "target_text": f"Target {idx}",
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "sub.csv"
            self._write_csv(csv_path, rows, cols)
            sub_df = load_aligned_dataset(csv_path, max_samples=12, seed=42)
            self.assertEqual(len(sub_df), 12)
            self.assertEqual(sub_df["direction"].value_counts().to_dict(), {"en2vi": 6, "vi2en": 6})

    def test_tokenize_completion_only_preserves_leading_spaces_and_masks_prompt(self) -> None:
        tok = _WhitespaceCharTokenizer()
        # Bản dịch bắt đầu bằng 2 dấu cách thụt đầu dòng kiểu công văn pháp luật
        feat = tokenize_completion_only(
            source_text="  Article 1. Scope",
            target_text="  Điều 1. Phạm vi",
            direction="en2vi",
            tokenizer=tok,
            glossary_pairs=[("shall", "phải")],
            max_seq_len=2048,
        )
        self.assertIsNotNone(feat)
        assert feat is not None
        input_ids = feat["input_ids"]
        labels = feat["labels"]
        self.assertEqual(len(input_ids), len(labels))
        self.assertEqual(len(input_ids), len(feat["attention_mask"]))
        # Phần prompt phải bị gán -100, phần completion phải > 0 và kết thúc bằng eos_token_id
        masked_count = sum(1 for x in labels if x == -100)
        unmasked = [x for x in labels if x != -100]
        self.assertGreater(masked_count, 50)
        self.assertGreater(len(unmasked), 5)
        self.assertEqual(labels[:masked_count], [-100] * masked_count)
        self.assertEqual(input_ids[masked_count:], unmasked)
        self.assertEqual(unmasked[-1], tok.eos_token_id)
        # Không được xuất hiện token gộp BPE 999 ở ngay vị trí đầu tiên của completion
        self.assertNotEqual(unmasked[0], 999)

    def test_tokenize_completion_only_filter_drops_over_max_seq_len(self) -> None:
        tok = _WhitespaceCharTokenizer()
        dropped = tokenize_completion_only(
            source_text="Article 1. " * 40,
            target_text="Điều 1. " * 40,
            direction="en2vi",
            tokenizer=tok,
            max_seq_len=100,
        )
        self.assertIsNone(dropped)

    def test_prepare_tokenized_records_glossary_dropout(self) -> None:
        tok = _WhitespaceCharTokenizer()
        df = pd.DataFrame(
            [
                {
                    "aug_id": f"id_{i}",
                    "parent_sample_id": f"Quyen_dan_su/{i}",
                    "domain": "Quyen_dan_su",
                    "granularity": "clause",
                    "direction": "en2vi",
                    "source_text": "The party shall comply unless force majeure occurs.",
                    "target_text": "Các bên phải tuân thủ trừ trường hợp bất khả kháng.",
                }
                for i in range(20)
            ]
        )
        glossary_data = {
            "modals_and_conditions": [{"en": "shall", "vi": "phải"}],
            "terms": [
                {
                    "en": "force majeure",
                    "vi": "bất khả kháng",
                    "domains": ["Quyen_dan_su"],
                    "priority": 1,
                }
            ],
        }
        recs_no_drop, stats_no_drop = prepare_tokenized_records(
            df,
            tokenizer=tok,
            max_seq_len=2048,
            use_glossary=True,
            glossary_data=glossary_data,
            glossary_dropout=0.0,
            seed=42,
        )
        recs_all_drop, stats_all_drop = prepare_tokenized_records(
            df,
            tokenizer=tok,
            max_seq_len=2048,
            use_glossary=True,
            glossary_data=glossary_data,
            glossary_dropout=1.0,
            seed=42,
        )
        self.assertEqual(len(recs_no_drop), 20)
        self.assertEqual(stats_no_drop["glossary_injected_count"], 20)
        self.assertEqual(stats_all_drop["glossary_injected_count"], 0)
        # Khi nhúng glossary thì chuỗi input_ids phải dài hơn khi dropout 100%
        self.assertGreater(len(recs_no_drop[0]["input_ids"]), len(recs_all_drop[0]["input_ids"]))

    def test_completion_only_collator_right_pads_with_minus_100(self) -> None:
        collator = CompletionOnlyCollator(pad_token_id=0, return_pt=False)
        batch = collator(
            [
                {"input_ids": [11, 12, 2], "attention_mask": [1, 1, 1], "labels": [-100, 12, 2]},
                {"input_ids": [11, 12, 13, 14, 2], "attention_mask": [1, 1, 1, 1, 1], "labels": [-100, -100, 13, 14, 2]},
            ]
        )
        self.assertEqual(batch["input_ids"][0], [11, 12, 2, 0, 0])
        self.assertEqual(batch["attention_mask"][0], [1, 1, 1, 0, 0])
        self.assertEqual(batch["labels"][0], [-100, 12, 2, -100, -100])

    def test_merge_guards_param_limit_and_quantized_base(self) -> None:
        ok_model = _FakeModel([1_000_000_000, 543_714_304])
        self.assertEqual(assert_param_limit(ok_model), 1_543_714_304)
        assert_not_quantized_base(ok_model)

        over_3b_model = _FakeModel([2_000_000_000, 1_085_938_688])
        with self.assertRaises(ValueError):
            assert_param_limit(over_3b_model)

        quant_4bit_model = _FakeModel([1_500_000_000], is_loaded_in_4bit=True)
        with self.assertRaises(ValueError):
            assert_not_quantized_base(quant_4bit_model)

        card = build_model_card(
            repo_id="demo/qwen2.5-1.5b-legal-mt",
            base_model_id="Qwen/Qwen2.5-1.5B-Instruct",
            total_params=1_543_714_304,
            config={"en2vi": {"max_chunk_tokens": 1024, "length_ratio": 1.6}, "vi2en": {"max_chunk_tokens": 1024, "length_ratio": 1.4}},
        )
        self.assertIn("1,543,714,304", card)
        self.assertIn("en2vi", card)
        self.assertIn("vi2en", card)


if __name__ == "__main__":
    unittest.main()
