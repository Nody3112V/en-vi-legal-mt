# Data Card — Bộ Dữ Liệu Huấn Luyện Tạo Ra (`train_aligned_base.csv` & `aug_bidirectional.csv`)

## 1. Nguồn dữ liệu & Tệp đầu ra (Data Source & Files)
- **Nguồn duy nhất:** `data/splits/train_split.csv` (**752 cặp tài liệu duy nhất** sau khi khử 18 cặp trùng nội dung từ 854 dòng gốc, thuộc đủ 7 lĩnh vực trong cột `category`).
- Tuyệt đối **KHÔNG** sử dụng `val_split.csv` (84 cặp), `en-vi-public_test.csv` (50 cặp) hay bất kỳ dữ liệu/API bên ngoài nào.
- Hai tệp dữ liệu được tạo ra bằng `src/aligner.py` (cùng schema 7 cột `aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text`):
  - `data/splits/train_aligned_base.csv` (dùng cho **Run 1 — LoRA Base**): **8,000 mẫu** (`clause` & `section`, ước tính ~**6.50M tokens**/epoch 2 chiều).
  - `data/augmented/aug_bidirectional.csv` (dùng cho **Run 2 — LoRA + Intrinsic Aug + Static Glossary**): **11,706 mẫu** (`doc`, `section`, `clause`, `window`, ước tính ~**12.84M tokens**/epoch 2 chiều).

## 2. Phương pháp tạo dữ liệu (Creation Method)
- Chuẩn hóa **Unicode NFC** cho cả tiếng Anh và tiếng Việt (giữ nguyên bố cục công văn/Markdown).
- **Căn chỉnh song song dùng chung tầng 1 (`src/chunker.py:split_structural_units`):**
  - Với văn bản chia Điều: ghép cặp 1-1 theo khóa kép **`(subdoc_idx, article_num)`** để xử lý đúng các văn bản Quyết định kèm Quy chế reset `Điều 1`/`Article 1`.
  - Với cặp Điều vượt trần `3072` tokens: đồng tách cả 2 phía theo số khoản (`1., 2.`) rồi ghép cặp lại.
  - Với văn bản không chia Điều: ghép theo thứ tự khối cấu trúc (khi khớp số đơn vị) hoặc theo chỉ mục La Mã/số (`I., II., 1., 2.`).
- **4 mức `granularity`:**
  - `doc`: Toàn bộ cặp văn bản ngắn thỏa `src_tokens + tgt_tokens + 350 <= 3072` (**53 cặp gốc**).
  - `section` / `clause`: Các cặp đơn vị cấu trúc & điều khoản đã qua bộ lọc chất lượng (**27,645 cặp gốc** từ 729/752 tài liệu).
  - `window`: Cửa sổ gộp 2–3 điều khoản liên tiếp cùng `subdoc_idx` thỏa trần `3072` tokens (**9,168 cặp gốc**).
- **Lấy mẫu con phân tầng (Stratified Subsampling, `seed=42`):** Cân bằng 50/50 giữa `en2vi` và `vi2en`, bảo đảm đủ 7 lĩnh vực và phù hợp ngân sách **1 epoch trên Kaggle T4**.

## 3. Bộ lọc chất lượng & Chống rò rỉ (Filtering & Leakage Check)
- Loại bỏ cặp độ dài `< 40` ký tự (chỉ có tiêu đề), cặp có tỷ lệ `vi_chars / en_chars` ngoài **`[0.62, 1.45]`**, cặp lệch số dòng bảng pipe `|...|`, cặp có tỷ lệ khớp chữ số cốt lõi `< 0.45`, và mọi cặp vượt trần **`src_tokens + tgt_tokens + 350 > 3072`** (đo bằng tokenizer `Qwen/Qwen2.5-1.5B-Instruct`, không `truncate`).
- **Kiểm định chống rò rỉ tự động:** `set(parent_sample_id) ∩ set(val_split.sample_id) == ∅` (đã pass `assert` trên cả hai tệp).
- **Kiểm định thủ công (spot-check):** Thực hiện trên ≥ 20 cặp ngẫu nhiên phân tầng 7 lĩnh vực trong `notebooks/eda_and_align.ipynb`.

## 4. Thống kê số lượng mẫu

### Run 1 — `data/splits/train_aligned_base.csv`
| Chiều | `doc` | `section` | `clause` | `window` | Tổng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en2vi` | 0 | 148 | 3,852 | 0 | **4,000** |
| `vi2en` | 0 | 148 | 3,852 | 0 | **4,000** |

### Run 2 — `data/augmented/aug_bidirectional.csv`
| Chiều | `doc` | `section` | `clause` | `window` | Tổng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en2vi` | 53 | 148 | 3,852 | 1,800 | **5,853** |
| `vi2en` | 53 | 148 | 3,852 | 1,800 | **5,853** |

### Phân bố 7 lĩnh vực trong `aug_bidirectional.csv`
| Lĩnh vực (`domain`) | `en2vi` | `vi2en` | Tổng |
| :--- | ---: | ---: | ---: |
| `Bat_dong_san` | 791 | 791 | 1,582 |
| `Dich_vu_phap_ly` | 417 | 417 | 834 |
| `Quyen_dan_su` | 896 | 896 | 1,792 |
| `So_huu_tri_tue` | 601 | 601 | 1,202 |
| `Thu_tuc_to_tung` | 566 | 566 | 1,132 |
| `Trach_nhiem_hinh_su` | 502 | 502 | 1,004 |
| `Vi_pham_hanh_chinh` | 2,080 | 2,080 | 4,160 |

## 5. Cách sử dụng khi huấn luyện (Usage in Training)
- **Run 1 (`LoRA Base`):** `src/train_qlora.py --data_path data/splits/train_aligned_base.csv --epochs 1 --max_seq_len 3072`
- **Run 2 (`LoRA + Intrinsic Aug + Static Glossary`):** `src/train_qlora.py --data_path data/augmented/aug_bidirectional.csv --use_glossary --glossary_dropout 0.15 --epochs 1 --max_seq_len 3072`
- Luôn đánh giá trên tập cố định `data/splits/val_split.csv` (84 cặp) và `data/splits/val_fast.csv` (21 cặp) chưa qua tăng cường.
