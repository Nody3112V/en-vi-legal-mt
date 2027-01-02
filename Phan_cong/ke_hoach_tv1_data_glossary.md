# Playbook Thực Chiến — Thành Viên 1 (TV1): Dữ Liệu, Alignment, Glossary Tĩnh, Baseline NMT & Metric Thuật Ngữ (v3.2)

> **Tài liệu liên kết:** [Phan_cong_chung.md](Phan_cong_chung.md)
> **Backbone mặc định (chốt chính thức tại Mốc 1 — Cuối Ngày 3 sau benchmark):** `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B tham số, chắc chắn `≤ 3.00B`; đối chiếu với `Qwen3-1.7B` — ~1.7B theo model card, `sum(p.numel())` thực tế có thể ~2.0B do embedding, xác nhận bằng `assert` — và `vinai/vinai-translate-en2vi-v2` / `vi2en-v2` ~611M/chiều, `mBART-large-50`, ngay Ngày 2–3).
> **Môi trường local tham chiếu:** **Windows, Python 3.12**, PowerShell (`$env:PYTHONUTF8 = "1"`) + CPU xử lý dữ liệu; dùng **Kaggle #3** để chạy Baseline NMT (`vinai-translate-v2` / `EnViT5-base`).
> **Mục tiêu cốt lõi:** Chốt splits + EDA đo token thật (Ngày 2), chạy Baseline NMT & hoàn thiện `aligner.py` dùng chung `chunker.py` (Ngày 3), bàn giao Glossary tĩnh + `aug_bidirectional.csv` (Cuối Ngày 5), và viết `src/eval_metrics.py` (Ngày 6–7).

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & thư mục do TV1 sở hữu
| Đường dẫn | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/split_data.py` | Khử 18 cặp trùng nội dung → chia phân tầng 90/10 theo `category` (`seed=42`) + NFC | **Sáng Ngày 2** |
| `data/splits/train_split.csv` | ~752 cặp tài liệu huấn luyện duy nhất (NFC UTF-8) | **Sáng Ngày 2** |
| `data/splits/val_split.csv` | ~84 cặp tài liệu kiểm thử nội bộ duy nhất (CẤM rò rỉ) | **Sáng Ngày 2** |
| `data/splits/val_fast.csv` | **21 cặp phân tầng** (3 × 7 lĩnh vực, ngắn–vừa–dài) dùng đánh giá nhanh & Human Rubric | **Sáng Ngày 2** |
| `data/splits/public_test.csv` | Đúng **50 bản ghi** chuẩn NFC UTF-8 từ `en-vi-public_test.csv` | **Sáng Ngày 2** |
| `notebooks/eda_and_align.ipynb` | EDA đo **token thật** trên tokenizer, kiểm tra NFC, spot-check alignment | **Ngày 2 → 4** |
| `notebooks/baseline_nmt.ipynb` | *(Chuyển từ TV3)* Baseline NMT (`vinai-translate-v2` / `EnViT5-base`) trên Kaggle #3 | **Benchmark: Ngày 3 / Full val: Ngày 4–5** |
| `src/aligner.py` | **Gọi tầng 1 `split_structural_units()` của `chunker.py`** để căn chỉnh song song En↔Vi + lọc + subsampling | **Cuối Ngày 3** *(đường găng cho Run 1)* |
| `data/splits/train_aligned_base.csv` | Tập dữ liệu đầu vào cố định cho **Run 1** (đúng **7 cột** giống `aug_bidirectional.csv`, đã subsampling; **nộp kèm `.zip`**) | **Cuối Ngày 3** |
| `data/glossary/legal_glossary.json` | Glossary pháp lý **tĩnh** 2 chiều (150–400 mục theo 7 lĩnh vực + modals) | **Cuối Ngày 5** |
| `src/glossary.py` | Tra cứu Glossary tĩnh 2 chiều (gọn **2 hàm**, bỏ Dynamic Glossary) | **Cuối Ngày 5** |
| `data/augmented/aug_bidirectional.csv` | Dữ liệu tăng cường nội tại (tập cha cho Run 2, subsampled gọn trong ngân sách 1 epoch Kaggle) | **Cuối Ngày 5** |
| `data/augmented/data_card.md` | Hồ sơ bắt buộc: nguồn, phương pháp, bộ lọc & cách dùng *(bao quát cả `train_aligned_base.csv` & `aug_bidirectional.csv`)* | **Cuối Ngày 5** |
| `src/eval_metrics.py` | *(Chuyển từ TV3)* Hàm đo Terminology Correctness, Consistency & Legal Auto Accuracy | **Cuối Ngày 7** |
| `report/part1_data_glossary.md` | Phần báo cáo dữ liệu, alignment, glossary tĩnh, augmentation & Baseline NMT | **Cuối Ngày 10** |

### 1.2. Quan hệ phụ thuộc với TV2 & TV3
* **Đầu vào TV1 cần nhận:**
  * Dữ liệu thô thực tế trong zip: `en-vi-train.csv` (~96.7 MB, 6 cột) và `en-vi-public_test.csv` (~5.68 MB, 6 cột — **đã có sẵn dạng CSV**; `split_data.py` vẫn có phương án dự phòng đọc `en-vi-public_test.xlsx` bằng `openpyxl` rồi xuất sang CSV nếu thiếu file CSV). 7 giá trị cột `category`: `Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`.
  * Từ **TV3 (Cuối Ngày 2):** `src/chunker.py` v1 (hàm tầng 1 `split_structural_units`) để `src/aligner.py` gọi trực tiếp, tránh trùng lặp regex và tránh lệch ranh giới chunk EN–VI do chênh lệch số token.
* **Đầu ra TV1 bàn giao:**
  * Cho **TV2 & TV3 (Sáng Ngày 2):** `data/splits/{train_split,val_split,val_fast,public_test}.csv` + số liệu token thật từ EDA.
  * Cho **TV2 & TV3 (Cuối Ngày 3 — Mốc 1):** Kết quả benchmark `vinai-translate-v2` trên 10 bài `val_fast.csv` (BLEU + giây/tài liệu), `src/aligner.py` và **`data/splits/train_aligned_base.csv`** (7 cột, subsampled) cho **Run 1**.
  * Cho **TV2 & TV3 (Cuối Ngày 5):** `data/glossary/legal_glossary.json`, `src/glossary.py`, `data/augmented/aug_bidirectional.csv` và `data_card.md` cho **Run 2**.
  * Cho **TV3 (Cuối Ngày 7):** `src/eval_metrics.py` và dự đoán Baseline NMT trên full `val_split.csv`.
  * Cho **TV3 (Cuối Ngày 10):** `report/part1_data_glossary.md` + kiểm tra chéo `public_test_submission.csv` (Ngày 11).

### 1.3. Quy trình Git
```powershell
git checkout -b feat/tv1-data-glossary
git add src/split_data.py src/aligner.py src/glossary.py src/eval_metrics.py data/glossary/ data/augmented/ notebooks/eda_and_align.ipynb notebooks/baseline_nmt.ipynb report/part1_data_glossary.md
git commit -m "feat(tv1): ..."
git push -u origin feat/tv1-data-glossary
```

---

## 2. Giao ước Schema & API bắt buộc (Khớp 100% với TV2 & TV3)

### 2.1. Schema CSV đầu ra
* **`data/splits/train_split.csv` (~752 dòng), `val_split.csv` (~84 dòng), `val_fast.csv` (21 dòng):**
  ```text
  sample_id,domain,english_markdown,vietnamese_markdown
  ```
  *(trong đó `domain` lấy trực tiếp từ cột `category` có sẵn).*
* **`data/splits/public_test.csv` (đúng 50 dòng, không tính header):**
  ```text
  sample_id,english_markdown,vietnamese_markdown
  ```
* **`data/splits/train_aligned_base.csv` (đầu vào Run 1) & `data/augmented/aug_bidirectional.csv` (đầu vào Run 2) — DÙNG CHUNG ĐÚNG 1 SCHEMA 7 CỘT:**
  ```text
  aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text
  ```
  * Trong `train_aligned_base.csv`: `granularity` chỉ nhận `"clause"` hoặc `"section"` (không gồm `"doc"`, `"window"`).
  * Trong `aug_bidirectional.csv`: `granularity` nhận `"doc"`, `"section"`, `"clause"`, `"window"` *(đã bỏ `"backtrans"`).*
  * `direction` chỉ nhận `"en2vi"` hoặc `"vi2en"`.
  * **Assertion bắt buộc cho cả 2 file:** `set(df["parent_sample_id"]) & set(val_df["sample_id"]) == set()`.

> [!WARNING]
> **Quy chuẩn UTF-8, bảo toàn `sample_id` & Multiline Markdown CSV trên Windows:** Luôn đọc `encoding="utf-8-sig"`, `dtype={"sample_id": str}`, `keep_default_na=False` (kết hợp `.fillna("")`/`.strip()` khi kiểm tra ô rỗng), ghi `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`). Luôn kiểm tra số bản ghi bằng `len(pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False))`, không dùng `wc -l`.

### 2.2. Schema `data/glossary/legal_glossary.json`
```json
{
  "version": "1.0",
  "modals_and_conditions": [
    {"en": "shall", "vi": "phải", "note": "Nghĩa vụ bắt buộc"},
    {"en": "shall not", "vi": "không được", "note": "Nghiêm cấm"},
    {"en": "must", "vi": "phải", "note": "Yêu cầu bắt buộc"},
    {"en": "may", "vi": "có quyền", "note": "Quyền/sự cho phép"},
    {"en": "is entitled to", "vi": "có quyền", "note": "Quyền chủ thể"},
    {"en": "is prohibited from", "vi": "bị nghiêm cấm", "note": "Hành vi cấm"},
    {"en": "unless otherwise provided", "vi": "trừ trường hợp có quy định khác", "note": "Ngoại lệ"},
    {"en": "except where", "vi": "trừ trường hợp", "note": "Ngoại lệ"},
    {"en": "notwithstanding", "vi": "bất kể", "note": "Điều khoản ưu tiên"},
    {"en": "provided that", "vi": "với điều kiện là", "note": "Điều kiện kèm theo"},
    {"en": "subject to", "vi": "tùy thuộc vào", "note": "Ràng buộc bởi điều khoản khác"}
  ],
  "terms": [
    {
      "en": "force majeure",
      "vi": "bất khả kháng",
      "domains": ["Quyen_dan_su", "Bat_dong_san"],
      "priority": 1
    }
  ]
}
```

### 2.3. Chữ ký hàm bắt buộc của `src/glossary.py` (chỉ 2 hàm, gọn sạch)
Cả `src/train_qlora.py` (TV2) và `inference.py` (TV3) import trực tiếp 2 hàm sau:
```python
def load_glossary(path: str = "data/glossary/legal_glossary.json") -> dict:
    """Đọc file JSON Glossary UTF-8, chuẩn hóa Unicode NFC và tạo khóa tra cứu không phân biệt hoa thường."""

def match_glossary_for_chunk(
    chunk_text: str,
    direction: str,
    glossary_data: dict,
    domain: str | None = None,
    max_items: int = 15,
) -> list[tuple[str, str]]:
    """
    Chuẩn hóa NFC cho chunk_text, tìm các cặp (source_term, target_term) xuất hiện trong chunk_text.
    Ưu tiên: (1) modals_and_conditions xuất hiện trong chunk (bỏ qua 'May <năm/ngày>'),
             (2) terms khớp đúng domain rồi tới terms chung theo priority.
    Giới hạn tối đa max_items cặp để không tràn context window.
    """
```

### 2.4. Chữ ký hàm bắt buộc của `src/eval_metrics.py` (TV3 gọi từ `src/eval.py`)
```python
def compute_terminology_correctness(
    sources: list[str],
    preds: list[str],
    glossary_data: dict,
    direction: str,
    refs: list[str] | None = None,
) -> dict:
    """
    Trả về {"micro": float, "macro": float, "matched": int, "total": int}.
    Nếu truyền `refs`, trả thêm khóa `"ref_aware"` (chỉ tính các thuật ngữ mà bản dịch đích mong đợi
    thực sự xuất hiện trong bản tham chiếu `refs`) để tránh vòng lặp đánh giá khi cùng Glossary được bơm vào prompt.
    """

def compute_terminology_consistency(
    sources: list[str],
    preds: list[str],
    glossary_data: dict,
    direction: str,
    refs: list[str] | None = None,
) -> dict:
    """
    Công thức tất định (không cần word aligner):
    - Lọc mọi thuật ngữ nguồn trong legal_glossary.json có số lần xuất hiện c_src >= 2 trong tài liệu.
    - Tính tỷ lệ khớp lặp min(c_tgt, c_src) / c_src (trung bình macro trên các tài liệu có thuật ngữ lặp >= 2).
    - Nếu thuật ngữ có nhiều biến thể đích trong từ điển đồng nghĩa, tính thêm tỷ lệ dùng biến thể chiếm đa số
      max_variant_count / total_variant_count.
    - Nếu truyền `refs`, trả thêm khóa `"ref_aware"` chỉ tính thuật ngữ có bản dịch đích xuất hiện trong `refs`.
    """

def compute_legal_auto_accuracy(
    sources: list[str], preds: list[str], direction: str
) -> dict:
    """
    Trả về tỷ lệ bảo toàn:
    - modals_conditions (quyền/nghĩa vụ/cấm/điều kiện/ngoại lệ)
    - numbers_dates (số liệu & ngày tháng chuẩn hóa xuyên ngôn ngữ, ví dụ 'ngày 15 tháng 3 năm 2020' ↔ 'March 15, 2020', chỉ so phần số)
    - doc_codes (ký hiệu văn bản, chuẩn hóa bỏ dấu tiếng Việt `Đ→D`/NFKD + in hoa để khớp '.../NĐ-CP' ↔ '.../ND-CP', 'QĐ-TTg' ↔ 'QD-TTg', 'CĐ-TCT' ↔ 'CD-TCT')
    - cross_references (tham chiếu giữa điều khoản: Điều/khoản/điểm ↔ Article/Clause/Point kèm số)
    - markdown_structure (bám cấu trúc thực tế: số đoạn ngăn bởi dòng trống, số tiêu đề Điều/Article/Chương/Chapter/khoản, khối Quốc hiệu & dòng kẻ trang trí `-----`/`*****`; giữ dự phòng `#` và bảng pipe `|...|` cho Private Test)
    """
```

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 2 → Ngày 14)

### Ngày 2 (`02/01/2027`) — Split dữ liệu NFC, EDA đo token thật & Khởi chạy Baseline NMT
- [ ] Bật UTF-8 trên Windows PowerShell & cài thư viện (`openpyxl` chỉ dùng cho dự phòng `.xlsx`):
  ```powershell
  $env:PYTHONUTF8 = "1"
  pip install pandas transformers scikit-learn numpy openpyxl
  ```
- [ ] Viết và chạy `src/split_data.py` ngay buổi sáng:
  * Đọc trực tiếp `en-vi-train.csv` và `en-vi-public_test.csv` (ưu tiên tìm tại **`data/`** → `data/raw/` → thư mục gốc, **`dtype={"sample_id": str}`**, `keep_default_na=False`; **dự phòng đọc `en-vi-public_test.xlsx` bằng `openpyxl`** rồi xuất sang CSV nếu thiếu file CSV).
  * Chuẩn hóa **Unicode NFC** (`unicodedata.normalize("NFC", text)`) cho cả `english_markdown` và `vietnamese_markdown` (xử lý `59/854` bài VI + `1/854` bài EN NFD và `4/50` bài VI ở public test).
  * **Khử trùng lặp nội dung trước khi chia split:** Gom nhóm theo thành phần liên thông của hash nội dung chuẩn hóa khoảng trắng `(en_hash, vi_hash)` để loại **18 cặp trùng** trong `en-vi-train.csv` (854 dòng → **836 tài liệu duy nhất**; ghi log 18 `sample_id` bị loại vào EDA/report). Đã xác nhận `0` trùng lặp giữa train và public test.
  * Lấy trực tiếp cột **`category`** làm `domain`, chia `train_split.csv` (90%, **~752 bài**) và `val_split.csv` (10%, **~84 bài**) với `seed=42`, `stratify=df["domain"]`; `assert` giao rỗng **cả `sample_id` lẫn hash nội dung EN & VI** giữa train và val.
  * Trích thêm `val_fast.csv` (**21 bài = 3 × 7 lĩnh vực**, ngắn–vừa–dài) từ bên trong `val_split.csv`.
  * Xuất `data/splits/public_test.csv` chuẩn UTF-8 NFC (lưu ý kiểm tra thực tế chỉ khoảng **~58/854 bài** ngắn gọn vừa trần `3072` tokens cho mức `granularity="doc"`).
  * Chạy kiểm tra:
    ```powershell
    python src/split_data.py
    python -c "import pandas as pd; tr=pd.read_csv('data/splits/train_split.csv', dtype={'sample_id':str}, keep_default_na=False); va=pd.read_csv('data/splits/val_split.csv', dtype={'sample_id':str}, keep_default_na=False); vf=pd.read_csv('data/splits/val_fast.csv', dtype={'sample_id':str}, keep_default_na=False); pt=pd.read_csv('data/splits/public_test.csv', dtype={'sample_id':str}, keep_default_na=False); assert len(tr)+len(va)==836; assert len(set(tr.sample_id)&set(va.sample_id))==0; assert set(vf.sample_id).issubset(set(va.sample_id)); assert len(vf)==21 and len(pt)==50; print('OK:', len(tr), len(va), len(vf), len(pt))"
    ```
- [ ] Chạy EDA trong `notebooks/eda_and_align.ipynb`:
  * Đo **phân bố token thật** (`mean`, `median`, `P90`, `P95`, `P99`, `max`, **tổng số token toàn tập train và public_test**) bằng tokenizer `Qwen/Qwen2.5-1.5B-Instruct`.
  * Tính tỷ lệ `vi_tokens / en_tokens` và gửi ngay số liệu cho TV2 & TV3.
- [ ] Khởi tạo `notebooks/baseline_nmt.ipynb` trên **Kaggle #3** với `vinai/vinai-translate-en2vi-v2` + `vinai/vinai-translate-vi2en-v2` (~611M/chiều, `mBART-large-50`; xác nhận `sum(p.numel()) <= 3e9`; có thể test thêm `EnViT5-base` ~275M):
  * Viết hàm **unwrap hard-wrap + tách câu/đoạn ngắn `≤ 256` tokens**: nối các dòng ngắt cứng ~100 ký tự trong cùng đoạn (ngăn bởi `\n\s*\n`, **trừ phần Quốc hiệu 2 cột**), sau đó tách thành các câu/đoạn ngắn `≤ 256` tokens để dịch batch rồi ghép lại theo `\n\n` gốc (**không đưa chunk 1.024 tokens vào `vinai-translate-v2`** vì mô hình chỉ học dịch câu/đoạn ngắn).

### Ngày 3 (`03/01/2027`) — Hoàn tất Benchmark NMT & `src/aligner.py` v1 (Mốc 1)
- [ ] Chạy `vinai-translate-v2` trên **10 bài đầu của `val_fast.csv`** (cả 2 chiều), ghi nhận **SacreBLEU** và **thời gian trung bình (giây/tài liệu)** → mang vào họp **Mốc 1 (Cuối Ngày 3)** để so trực tiếp với `Qwen` của TV2/TV3 và **chốt backbone chính thức**.
- [ ] Kéo `src/chunker.py` v1 của TV3 về và viết **`src/aligner.py`** *(đường găng cho Run 1)*:
  1. **Gọi trực tiếp `split_structural_units()` (tầng 1 của `src/chunker.py`)** cho cả hai phía EN & VI của `train_split.csv` (chỉ tách thuần cấu trúc, **chưa gộp/cắt theo ngưỡng token** nên không bị lệch ranh giới chunk EN–VI).
  2. Ghép cặp 1-1 theo khóa kép **`(subdoc_idx, article_num)`** (`(subdoc_idx, Article k)` ↔ `(subdoc_idx, Điều k)` để xử lý đúng **34–35 bài reset `Điều 1`/`Article 1`** ở Quyết định kèm Quy chế), Preamble ↔ Preamble, hoặc vị trí tương ứng; nếu cặp điều khoản nào vượt trần `3072` tokens thì **tách nhỏ đồng thời cả 2 bên theo khoản (`1., 2.`)**.
  3. **Bộ lọc chất lượng:** bỏ cặp rỗng/chỉ có tiêu đề, bỏ cặp lệch tỷ lệ `vi_chars / en_chars` ngoài **`[0.62, 1.45]`**, kiểm tra khớp chữ số/mã hiệu cơ bản, và **lọc `src_tokens + tgt_tokens + 350 <= 3072`**.
  4. **Xuất `data/splits/train_aligned_base.csv` cho Run 1 (đúng schema 7 cột):** Lấy mẫu con phân tầng đều 7 lĩnh vực (**~10–20% số chunk sạch**, khoảng 3.000–6.000 cặp/chiều ≈ 6–12M tokens/epoch) để TV2 chạy Run 1 trong 3–5 giờ/epoch trên Kaggle T4.
- [ ] **Manual spot-check ≥ 20 cặp** ngẫu nhiên trên 7 lĩnh vực trong `notebooks/eda_and_align.ipynb` (mục tiêu ≥ 95% ghép đúng).
- [ ] Push nhánh `feat/tv1-data-glossary` để TV2 khởi chạy **Run 1** ngay sáng Ngày 4.

### Ngày 4–5 (`04–05/01/2027`) — Baseline NMT full val, Glossary tĩnh & Augmentation nội tại
- [ ] Chạy xong `notebooks/baseline_nmt.ipynb` trên toàn bộ `val_split.csv` (**84 bài**), xuất `val_preds_baseline_nmt.csv` gửi TV3.
- [ ] Xây dựng `data/glossary/legal_glossary.json` **chỉ từ `train_split.csv`**:
  * Bảng `modals_and_conditions` đầy đủ (quyền, nghĩa vụ, cấm, điều kiện, ngoại lệ).
  * 150–400 thuật ngữ pháp lý cốt lõi, gán đúng 7 tên `category` vào `domains` + `priority`.
- [ ] Hoàn thiện `src/glossary.py` đúng **2 hàm contract** (`load_glossary`, `match_glossary_for_chunk`) + unit test nhỏ cả 2 chiều (chắc chắn không khớp nhầm `"may"` với `"May 2025"`).
- [ ] Tạo `data/augmented/aug_bidirectional.csv` **chỉ từ `train_split.csv`**:
  * Gồm `doc` (toàn văn bản ngắn `<= 3072` tổng tokens), `clause`/`section` (từ `aligner.py`), và `window` (gộp 2–3 điều khoản liên tiếp vẫn thỏa `<= 3072` tokens). *(Không làm `backtrans`.)*
  * **Kiểm soát ngân sách token cho Run 2:** Lấy mẫu phân tầng sao cho tổng dữ liệu Run 2 giữ ở mức **~8–14M tokens/epoch** (chạy gọn 1 epoch trong 1 session Kaggle T4).
  * Chạy kiểm định zero-leakage:
    ```powershell
    python -c "import pandas as pd; aug=pd.read_csv('data/augmented/aug_bidirectional.csv'); va=pd.read_csv('data/splits/val_split.csv'); assert len(set(aug.parent_sample_id)&set(va.sample_id))==0; print('ZERO LEAKAGE OK!'); print(aug.groupby(['direction','granularity']).size())"
    ```
- [ ] Viết `data/augmented/data_card.md` (5 mục theo mẫu Mục 4) và bàn giao TV2 cuối Ngày 5 để chạy **Run 2**.

### Ngày 6–7 (`06–07/01/2027`) — Viết `src/eval_metrics.py` & Đồng bộ Mốc 2
- [ ] Viết `src/eval_metrics.py` đúng 3 hàm contract (`compute_terminology_correctness`, `compute_terminology_consistency` có tham số tùy chọn `refs` trả thêm `ref_aware`, và `compute_legal_auto_accuracy` có `cross_references` + chuẩn hóa ngày xuyên ngôn ngữ), chuẩn hóa NFC ở đầu vào.
- [ ] Test độc lập `src/eval_metrics.py` trên `val_preds_baseline_nmt.csv` và `val_preds_run1.csv`, chỉnh các regex tránh false positive rồi bàn giao TV3 tích hợp vào `src/eval.py`.
- [ ] Tham gia đồng bộ **Mốc 2 (Cuối Ngày 7)** chọn checkpoint tốt nhất.

### Ngày 8–9 (`08–09/01/2027`) — Chấm mù Human Rubric & Phân tích lỗi
- [ ] Nhận `rubric_sheet.csv` gồm **14 đoạn trích × 2 hệ thống Baseline vs Final** (trộn mù ngẫu nhiên, giấu tên hệ thống, mỗi đoạn ~1.000–2.000 ký tự, phân tầng đủ 7 lĩnh vực) do TV3 xuất từ `val_fast.csv`.
- [ ] Chấm mù độc lập thang 1–5 (4 tiêu chí pháp lý) và gửi lại TV3 tổng hợp.
- [ ] Thu thập 3–5 ví dụ lỗi định tính về thuật ngữ, NFC và căn chỉnh để đưa vào báo cáo.
- [ ] Đóng băng dữ liệu, Glossary & `eval_metrics.py` tại **Mốc Freeze (Cuối Ngày 9)**.

### Ngày 10–12 (`10–12/01/2027`) — Viết báo cáo Phần 1 & Kiểm tra chéo submission
- [ ] Viết hoàn chỉnh `report/part1_data_glossary.md` (theo dàn ý Mục 5) gửi TV3 ghép PDF **trước cuối Ngày 10**.
- [ ] Kiểm tra chéo `public_test_submission.csv` (Ngày 11): xác nhận UTF-8, `len(pd.read_csv(...)) == 50`, không đảo ngược `vi_prediction`/`en_prediction`, soi ngẫu nhiên ≥ 5 văn bản về số liệu, thời hạn, ký hiệu văn bản và điều khoản ngoại lệ.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung (60–90 phút, Ngày 13) và ôn kỹ ngân hàng câu hỏi TV1 (Mục 7).

---

## 4. Mẫu chuẩn `data/augmented/data_card.md` (Bắt buộc theo đề bài)

```markdown
# Data Card — Bộ Dữ Liệu Huấn Luyện Tạo Ra (`train_aligned_base.csv` & `aug_bidirectional.csv`)

## 1. Nguồn dữ liệu & Tệp đầu ra (Data Source & Files)
- Nguồn duy nhất: `data/splits/train_split.csv` (**~752 cặp tài liệu duy nhất** sau khi khử 18 cặp trùng nội dung từ 854 dòng gốc, thuộc 7 lĩnh vực trong cột `category`).
- Tuyệt đối KHÔNG sử dụng `val_split.csv`, `en-vi-public_test.csv`/`.xlsx` hay bất kỳ API/dữ liệu bên ngoài nào.
- Hai tệp dữ liệu được tạo ra và nộp kèm `.zip`:
  - `data/splits/train_aligned_base.csv` (dùng cho **Run 1**): chỉ gồm `clause` và `section` đã căn chỉnh + subsampling.
  - `data/augmented/aug_bidirectional.csv` (dùng cho **Run 2** — tập cha): gồm `doc`, `section`, `clause`, `window` + subsampling.

## 2. Phương pháp tạo dữ liệu (Creation Method)
- Chuẩn hóa Unicode NFC cho tiếng Việt (giữ nguyên bố cục công văn/Markdown).
- `doc`: Toàn bộ cặp tài liệu ngắn thỏa `src_tokens + tgt_tokens + 350 <= 3072`.
- `section` / `clause`: Căn chỉnh song song En↔Vi bằng `src/aligner.py` (dùng chung logic cắt tầng 1 của `src/chunker.py`).
- `window`: Gộp 2–3 điều khoản liên tiếp liền kề trong ngưỡng `3072` tokens để học ngữ cảnh và nhất quán thuật ngữ xuyên đoạn.
- Lấy mẫu con phân tầng đều 7 lĩnh vực và cân bằng hai chiều `en2vi` / `vi2en` phù hợp ngân sách 1 epoch Kaggle T4.

## 3. Bộ lọc chất lượng & Chống rò rỉ (Filtering & Leakage Check)
- Lọc bỏ cặp rỗng, chỉ có tiêu đề, tỷ lệ `vi_chars / en_chars` ngoài `[0.62, 1.45]`, lệch chữ số/mã hiệu, hoặc vượt `3072` tokens.
- Kiểm tra tự động cho **cả 2 tệp**: `set(parent_sample_id) ∩ set(val_split.sample_id) = ∅`.
- Kiểm định thủ công (spot-check): ≥ 20 cặp ngẫu nhiên trên 7 lĩnh vực.

## 4. Thống kê số lượng mẫu
### 4.1. `data/splits/train_aligned_base.csv` (Run 1)
| Chiều | `section` | `clause` | Tổng |
| :--- | ---: | ---: | ---: |
| `en2vi` | ... | ... | ... |
| `vi2en` | ... | ... | ... |

### 4.2. `data/augmented/aug_bidirectional.csv` (Run 2)
| Chiều | `doc` | `section` | `clause` | `window` | Tổng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en2vi` | ... | ... | ... | ... | ... |
| `vi2en` | ... | ... | ... | ... | ... |

## 5. Cách sử dụng khi huấn luyện (Usage in Training)
- `data/splits/train_aligned_base.csv` được nạp bởi `src/train_qlora.py` ở **Run 1** (`LoRA Base`, 1 epoch).
- `data/augmented/aug_bidirectional.csv` (tập cha) được nạp bởi `src/train_qlora.py` ở **Run 2** (`LoRA + Glossary & Window Aug`, 1 epoch — chỉ train trên tệp này).
- Luôn đánh giá trên tập cố định `data/splits/val_split.csv` (và `val_fast.csv`) chưa qua tăng cường.
```

---

## 5. Dàn ý `report/part1_data_glossary.md`

1. **Tổng quan & EDA đo token thật:** Bảng thống kê 7 lĩnh vực (`category`), phân bố token thật (`median`, `P90`, `P99`, `max`, tổng token), tỷ lệ `vi/en`, **báo cáo 18 cặp trùng nội dung đã khử**, và đặc thù dữ liệu thực tế (căn lề khoảng trắng, ngắt dòng cứng ~100 ký tự, dòng kẻ trang trí `*****`/`********`, `0/854` tiêu đề `#`, bảng căn khoảng trắng `0` pipe `|...|`, `34–35` bài reset `Điều 1`, `59/854` bài VI + `1/854` EN NFD, `573/551` bài lệch dấu `NĐ-` ↔ `ND-`, chỉ ~58 bài vừa mức `doc`).
2. **Chiến lược chia dữ liệu & Chống rò rỉ:** Stratified split 90/10 (`seed=42`) theo `category`, thiết kế `val_fast.csv` (21 bài) và quy tắc cách ly tuyệt đối `val_split.csv`.
3. **Căn chỉnh song song dùng chung `chunker.py` (`src/aligner.py`):** Thiết kế, lợi ích chống lệch phân bố train–inference, bộ lọc `[0.62, 1.45]`, subsampling phân tầng và kết quả spot-check.
4. **Glossary pháp lý tĩnh 2 chiều & Augmentation nội tại:** Cấu trúc `legal_glossary.json`, bảng chuẩn hóa modals/ngoại lệ, lý do giữ Static Glossary (bỏ Dynamic Glossary 2 pha), thiết kế `aug_bidirectional.csv`.
5. **Baseline NMT & Thiết kế Metric tự động (`src/eval_metrics.py`):** Kết quả `vinai-translate-v2` / `EnViT5` (có unwrap hard-wrap), công thức đo Terminology Correctness/Consistency (kèm **`ref_aware`** tránh vòng lặp với Glossary), Legal Auto Accuracy (`cross_references` + chuẩn hóa ngày xuyên ngôn ngữ) và **hạn chế của metric tự xây**.
6. **Phân tích lỗi định tính góc nhìn dữ liệu:** 3–5 ví dụ thực tế.

---

## 6. Bẫy kỹ thuật thường gặp & Checklist DoD (TV1)

### Bẫy kỹ thuật
* **BOM / mã hóa Windows:** Đọc bằng `encoding="utf-8-sig"`, kiểm tra cột `sample_id` không dính `\ufeff`.
* **Khớp nhầm `"may"` với tháng `"May"`:** Dùng regex `\b` và bỏ qua `May \d{1,2}|May 20\d{2}`.
* **Quên unwrap hard-wrap cho Baseline NMT:** Nếu đưa thẳng dòng ngắt cứng ~100 ký tự vào `vinai-translate`/`EnViT5`, mô hình sẽ dịch đứt gãy từng nửa câu và tụt BLEU mạnh.
* **Rò rỉ dữ liệu gián tiếp:** Tuyệt đối chỉ trích Glossary từ `data/splits/train_split.csv`, không đọc `en-vi-train.csv` gốc.

### Checklist DoD
- [ ] `data/splits/{train_split,val_split,val_fast,public_test}.csv` đúng số lượng, đủ 7 `category`, chuẩn NFC UTF-8.
- [ ] Hoàn thành EDA đo token thật & `notebooks/baseline_nmt.ipynb` (benchmark 10 bài Ngày 3, full `val_split` Ngày 4–5).
- [ ] `src/aligner.py` gọi tầng 1 `split_structural_units()` của `src/chunker.py`, lọc `[0.62, 1.45]` & `<= 3072` tokens, xuất `data/splits/train_aligned_base.csv` (7 cột, zero-leakage) và spot-check ≥ 20 cặp.
- [ ] `data/glossary/legal_glossary.json` + `src/glossary.py` (2 hàm) + `data/augmented/aug_bidirectional.csv` (zero-leakage) + `data_card.md`.
- [ ] `src/eval_metrics.py` đúng 3 hàm contract (có `refs`/`ref_aware`, `cross_references`, chuẩn hóa ngày xuyên ngôn ngữ) và chạy ổn định trong `src/eval.py`.
- [ ] Hoàn tất chấm mù Human Rubric (14 đoạn × 2 hệ thống), `report/part1_data_glossary.md` và kiểm tra chéo `public_test_submission.csv`.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV1)
1. **Làm sao nhóm đảm bảo không rò rỉ dữ liệu giữa train, glossary, augmentation và validation?**
2. **Tại sao `src/aligner.py` gọi chung logic cắt của `src/chunker.py` thay vì tự cắt theo một cách riêng?** *(Giữ đồng bộ độ dài & ranh giới chunk giữa lúc train và lúc suy luận, tránh train/inference mismatch.)*
3. **Vì sao nhóm phải lấy mẫu con phân tầng (subsampling) cho dữ liệu huấn luyện?** *(Tổng dữ liệu hai chiều ~40–50M token/epoch vượt xa ngân sách 30h GPU/tuần trên Kaggle T4; subsampling đều 7 lĩnh vực cho phép chạy hoàn chỉnh và so sánh công bằng Run 1 vs Run 2.)*
4. **Vì sao nhóm giữ Static Glossary và loại bỏ Dynamic Per-Document Glossary?** *(Glossary tĩnh đủ nhất quán mọi thuật ngữ cốt lõi/modals trên mọi chunk mà không phụ thuộc regex mong manh trên đầu ra LLM hay tăng độ trễ 2 pha.)*
5. **Tại sao phải chuẩn hóa Unicode NFC và unwrap dòng ngắt cứng cho Baseline NMT?**
6. **Công thức đo `Terminology Correctness`, `Terminology Consistency` và `Legal Auto Accuracy` trong `src/eval_metrics.py` hoạt động ra sao?**
7. **Làm sao tránh metric thuật ngữ bị vòng lặp với Glossary khi cùng một từ điển vừa bơm vào prompt vừa dùng để chấm?** *(Dùng tham số tùy chọn `refs` và báo cáo thêm chỉ số **`ref_aware`**: chỉ tính các thuật ngữ mà bản dịch đích mong đợi thực sự xuất hiện trong bản tham chiếu; báo cáo cả hai con số và nêu rõ hạn chế trong báo cáo.)*
