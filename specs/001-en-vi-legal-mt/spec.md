# Feature Specification: Bidirectional English-Vietnamese Legal Document Machine Translation

**Feature Branch**: `001-en-vi-legal-mt`

**Created**: 2027-01-02

**Status**: Draft

**Input**: Build a local bidirectional English-Vietnamese legal document machine translation system (`<= 3B` parameters per model, no external APIs) for 7 legal domains, preserving rights/obligations, conditions/exceptions, consistent legal terminology, numbers, deadlines, document codes, cross-references, and original Markdown/layout formatting, with full evaluation and submission deliverables by 2027-01-12.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Bidirectional Legal Document Translation via Standard CLI (Priority: P1)

An evaluator or user runs the translation command on a CSV file containing legal documents (`sample_id` and at least one of `english_markdown` or `vietnamese_markdown`) using locally stored model weights, and receives a UTF-8 CSV file containing accurate, layout-preserving translations in `vi_prediction` (English to Vietnamese) and `en_prediction` (Vietnamese to English).

**Why this priority**: This is the primary deliverable evaluated during grading (`public_test_submission.csv` and hidden `private.csv` execution). Without reliable, compliant CLI translation, the project fails core acceptance.

**Independent Test**: Run the CLI against a 50-document public test CSV and 4 edge-case mock CSVs (English-only column, Vietnamese-only column, mixed empty/missing cells, and multiline formatted Markdown with quotes/commas), then verify output row count, column order, UTF-8 integrity, and layout preservation.

**Acceptance Scenarios**:

1. **Given** a UTF-8 CSV with `sample_id`, `english_markdown`, and `vietnamese_markdown`, **When** the translation CLI runs against local model weights, **Then** it outputs a UTF-8 CSV preserving exact `sample_id` order with `vi_prediction` and `en_prediction` populated independently.
2. **Given** a `private.csv` containing only `english_markdown` (or only `vietnamese_markdown`), **When** the CLI executes, **Then** it translates the present column and leaves the missing direction empty (`""`) without errors.
3. **Given** a legal document spanning tens of thousands of words with two-column headers, numbered articles/clauses, and cross-references, **When** translated, **Then** all numbers, dates/deadlines, document codes, cross-references, and structural formatting are preserved intact.

---

### User Story 2 - Consistent Legal Terminology & Obligation Fidelity (Priority: P2)

A legal reviewer or automated evaluator inspects translations across 7 legal domains (`Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`) and verifies that binding obligations, rights, prohibitions, conditions, exceptions, and domain-specific terms are translated accurately and consistently throughout each entire document.

**Why this priority**: Legal translation errors in modal verbs (e.g., "shall" vs "may"), exceptions ("unless", "notwithstanding"), or inconsistent terminology invalidate legal meaning even when surface fluency looks high.

**Independent Test**: Compare translated outputs against reference documents using automated terminology correctness/consistency checks, legal accuracy checks, and a stratified 21-excerpt Human Rubric across all 7 legal domains.

**Acceptance Scenarios**:

1. **Given** a legal clause containing obligation, permission, prohibition, or exception phrases, **When** translated in either direction, **Then** the target text accurately reflects the exact legal modality and conditionality.
2. **Given** a key legal term appearing multiple times across a long document, **When** translated across multiple segments, **Then** the same target legal term is used consistently throughout the document.

---

### User Story 3 - Multi-Criteria Evaluation, Ablation & Submission Packaging (Priority: P3)

The 3-member project team evaluates baseline and fine-tuned models across all 5 required criteria (Translation Quality, Terminology Correctness, Terminology Consistency, Legal Translation Accuracy, Inference Time & Peak Memory), documents data augmentation and ablation results in a PDF report, publishes the final checkpoint publicly, and delivers a verified `.zip` submission package.

**Why this priority**: Required by project grading rules for complete reproducibility, empirical justification of design choices, and clean-machine verification before the 2027-01-12 deadline.

**Independent Test**: Unpack the final `.zip` archive into a clean directory, install listed dependencies, download the public checkpoint into the local model directory, and execute the CLI command on the public test file without modifying any source code.

**Acceptance Scenarios**:

1. **Given** model predictions and reference translations, **When** the evaluation suite runs, **Then** it reports both directions across all 5 criteria including peak GPU and host memory usage, and exports a stratified Human Rubric sheet.
2. **Given** the final `.zip` package and `README.md`, **When** tested in a fresh environment, **Then** installation, public model download, and CLI inference succeed end-to-end with zero manual code edits.

---

### Edge Cases

- What happens when an input CSV uses UTF-8 with BOM (common from Excel/Windows) or contains Vietnamese text encoded in Unicode NFD?
- What happens when a document lacks `Article`/`Điều` headings (e.g., Directives or Plans using Roman numerals `I.`, `II.` or Arabic numerals `1.`, `2.`) or has a single article exceeding normal segment limits?
- What happens when cross-references (e.g., `Article 36`) appear at the start of a wrapped line inside a sentence?
- What happens when an input document contains multiline Markdown with embedded commas, double quotes, or pipe tables?
- What happens when a GPU hits out-of-memory on an unusually dense segment during local execution?

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST translate complete legal documents bidirectionally between English and Vietnamese (`en2vi` and `vi2en`), running 100% locally without calling external APIs.
- **FR-002**: Every translation model used in the system MUST contain at most 3 billion (`<= 3,000,000,000`) parameters.
- **FR-003**: System MUST preserve legal rights, obligations, conditions, exceptions, numbers, dates/deadlines, document codes, cross-references, and original document/Markdown formatting.
- **FR-004**: System MUST use legal terminology accurately and consistently across the entire length of each translated document.
- **FR-005**: System MUST expose a root CLI entry point accepting `--input`, `--model_dir`, and `--output` that runs without source code edits once dependencies are installed and model weights are placed in `./models`.
- **FR-006**: System MUST handle `private.csv` inputs containing only `english_markdown`, only `vietnamese_markdown`, or both columns with arbitrary empty/`NaN` cells, translating each non-empty cell independently and preserving exact `sample_id` ordering.
- **FR-007**: System MUST read UTF-8 inputs (including BOM) and output valid UTF-8 CSVs (`sample_id,vi_prediction,en_prediction`) safe for multiline Markdown with commas and quotes.
- **FR-008**: Training and data preparation MUST isolate validation and test sets (no data leakage into glossaries or augmented data) and document any augmented dataset's source, creation method, and training usage.
- **FR-009**: Evaluation MUST measure both translation directions on Translation Quality (SacreBLEU), Terminology Correctness, Terminology Consistency, Legal Translation Accuracy (automated + Human Rubric), average Inference Time, and Peak Memory usage.
- **FR-010**: Final model weights MUST be publicly accessible on Hugging Face with repository link, per-direction configuration, installation steps, and library versions documented in `README.md`.

### Key Entities

- **Legal Document Pair**: Identified by `sample_id`, belongs to one of 7 `category` legal domains, containing `english_markdown` and `vietnamese_markdown` content.
- **Structural Segment / Chunk**: A logically bounded unit of a legal document (two-column header/preamble, chapter, article/clause, or table/list block) preserving formatting separators for lossless reconstruction.
- **Legal Glossary Entry**: A bidirectional term or modality/condition mapping (`en`, `vi`, `domains`, `priority`) used to guide consistent legal translation and automated terminology evaluation.
- **Prediction Record**: Output row keyed by `sample_id` with `vi_prediction` (En->Vi) and `en_prediction` (Vi->En).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `public_test_submission.csv` contains exactly 50 valid, non-empty prediction rows matching `en-vi-public_test.csv` `sample_id` order with zero encoding or CSV parsing errors.
- **SC-002**: Every model used passes automated verification of `<= 3,000,000,000` parameters and executes offline with zero external network calls during inference.
- **SC-003**: Fine-tuned system outperforms both traditional NMT and zero-shot baselines across SacreBLEU, Terminology Correctness, Terminology Consistency, and Legal Translation Accuracy on the held-out validation split.
- **SC-004**: Local inference processes the 50-document public test set within practical local GPU memory (`<= 6 GB` VRAM) and time limits without crashing on edge-case inputs.
- **SC-005**: Clean-machine unpacking of the final `.zip` submission passes dependency installation, public checkpoint download, and CLI inference verification before `2027-01-12 20:00`.

## Assumptions

- The workspace provides `en-vi-train.csv` (854 pairs) and `en-vi-public_test.csv` (50 pairs) in UTF-8 CSV format across 7 legal domains.
- Local inference and verification run on Windows (Python 3.12) with an NVIDIA 6 GB VRAM GPU; heavy fine-tuning runs on 3 free Kaggle GPU accounts.
- A 3-member team executes data preparation, model training/ablation, and inference/evaluation/packaging in parallel along agreed interface contracts.
