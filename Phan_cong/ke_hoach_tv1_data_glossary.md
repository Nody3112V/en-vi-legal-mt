# Playbook Thực Chiến — Thành Viên 1 (TV1): Dữ Liệu, Parallel Alignment, Glossary & Tăng Cường Dữ Liệu

> **Tài liệu liên kết:** [Phan_cong_chung.md](Phan_cong_chung.md)
> **Mô hình chính dùng chung:** `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B tham số, chắc chắn `≤ 3.00B`; *lưu ý: `Qwen/Qwen3-1.7B` với `enable_thinking=False` chỉ là thử nghiệm đối chiếu tùy chọn; loại `Qwen2.5-3B-Instruct` vì ~3.09B*).
> **Môi trường local tham chiếu:** **Windows, Python 3.12**, PowerShell (`$env:PYTHONUTF8 = "1"`) + CPU cho xử lý dữ liệu; dùng chung **Kaggle #1** đến hết **Ngày 4** rồi bàn giao cho TV2.
> **Mục tiêu cốt lõi:** Xây dựng bộ dữ liệu sạch, không rò rỉ `val_split`, căn chỉnh song song chất lượng cao, Glossary 2 chiều (tĩnh + động theo văn bản) và dữ liệu tăng cường nội tại sẵn sàng cho TV2 huấn luyện trước **cuối Ngày 4**.

---

## 1. Phạm vi sở hữu, Phụ thuộc & Quy trình Git

### 1.1. Tệp & thư mục do TV1 sở hữu
| Đường dẫn | Mục đích | Hạn bàn giao |
| :--- | :--- | :--- |
| `src/split_data.py` | Chia phân tầng 90/10 (`seed=42`) & chuyển Excel → CSV UTF-8 | **Cuối Ngày 1** |
| `data/splits/train_split.csv` | ~768 cặp tài liệu huấn luyện | **Cuối Ngày 1** |
| `data/splits/val_split.csv` | ~86 cặp tài liệu kiểm thử nội bộ (~2,0–2,2M output tokens; CẤM rò rỉ) | **Cuối Ngày 1** |
| `data/splits/val_fast.csv` | **21 cặp phân tầng** (3 × 7 lĩnh vực, đủ ngắn–vừa–dài) dùng đánh giá nhanh & Human Rubric | **Cuối Ngày 1** |
| `data/splits/public_test.csv` | Đúng **50 bản ghi** chuẩn NFC UTF-8 từ `en-vi-public_test.csv` (hoặc `.xlsx`) | **Cuối Ngày 1** |
| `notebooks/eda_and_align.ipynb` | EDA song ngữ, kiểm tra Unicode NFC, spot-check alignment | **Ngày 2 → 4** |
| `src/aligner.py` | Căn chỉnh song song Markdown En↔Vi cho dữ liệu train | **Cuối Ngày 3** |
| `data/glossary/legal_glossary.json` | Glossary pháp lý 2 chiều phân nhóm 7 lĩnh vực + modals | **Cuối Ngày 4** |
| `src/glossary.py` | Tra cứu Glossary tĩnh & trích xuất định nghĩa động theo văn bản | **Cuối Ngày 4** |
| `data/augmented/aug_bidirectional.csv` | Bộ dữ liệu tăng cường nội tại hai chiều | **Cuối Ngày 4** |
| `data/augmented/data_card.md` | Hồ sơ bắt buộc: nguồn, phương pháp, bộ lọc & cách dùng | **Cuối Ngày 4** |
| `report/part1_data_glossary.md` | Phần báo cáo dữ liệu, alignment, glossary & augmentation | **Cuối Ngày 10** |

### 1.2. Quan hệ phụ thuộc với TV2 & TV3
* **Đầu vào TV1 cần nhận:** File dữ liệu thô thực tế gồm `en-vi-train.csv` (~96.7 MB, 6 cột: `sample_id, category, english_path, vietnamese_path, english_markdown, vietnamese_markdown`) và `en-vi-public_test.csv` (~5.68 MB, 6 cột; đặt ở thư mục gốc hoặc `data/raw/`, hỗ trợ thêm `.xlsx` nếu có). 7 lĩnh vực cố định trong cột `category`: `Bat_dong_san`, `Dich_vu_phap_ly`, `Quyen_dan_su`, `So_huu_tri_tue`, `Thu_tuc_to_tung`, `Trach_nhiem_hinh_su`, `Vi_pham_hanh_chinh`.
* **Đầu ra TV1 bàn giao:**
  * Cho **TV2 & TV3 (Cuối Ngày 1):** `data/splits/{train_split,val_split,val_fast,public_test}.csv` (đã chuẩn hóa **Unicode NFC**).
  * Cho **TV2 & TV3 (Cuối Ngày 4):** `data/glossary/legal_glossary.json` và `src/glossary.py`.
  * Cho **TV2 (Cuối Ngày 4):** `data/augmented/aug_bidirectional.csv`, `data/augmented/data_card.md` và quyền chạy trên **Kaggle #1** từ Ngày 5.
  * Cho **TV3 (Cuối Ngày 10):** `report/part1_data_glossary.md` + biên bản kiểm tra chéo `public_test_submission.csv`.

### 1.3. Quy trình Git
```powershell
git checkout -b feat/tv1-data-glossary
# Commit nhỏ theo từng mốc (End of Day 1, Day 3, Day 4...)
git add src/ data/glossary/ data/augmented/ notebooks/eda_and_align.ipynb report/part1_data_glossary.md
git commit -m "feat(tv1): ..."
git push -u origin feat/tv1-data-glossary
```
> [!NOTE]
> Mở Pull Request merge vào `main` tại **Mốc 1 (Cuối Ngày 2)**, **Bàn giao dữ liệu (Cuối Ngày 4)** và **Mốc Freeze (Cuối Ngày 9)**. Tránh commit file dữ liệu raw quá lớn nếu repo giới hạn; ghi rõ đường dẫn đặt file trong `data/raw/`.

---

## 2. Giao ước Schema & API bắt buộc (Khớp 100% với TV2 & TV3)

### 2.1. Schema CSV đầu ra
* **`data/splits/train_split.csv` (~768 dòng) & `data/splits/val_split.csv` (~86 dòng):**
  ```text
  sample_id,domain,english_markdown,vietnamese_markdown
  ```
* **`data/splits/public_test.csv` (đúng 50 dòng, không tính header):**
  ```text
  sample_id,english_markdown,vietnamese_markdown
  ```
* **`data/augmented/aug_bidirectional.csv`:**
  ```text
  aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text
  ```
  * `granularity` chỉ nhận 1 trong 5 giá trị: `"doc"`, `"section"`, `"clause"`, `"window"`, `"backtrans"`.
  * `direction` chỉ nhận `"en2vi"` hoặc `"vi2en"`.
  * **Bắt buộc kiểm tra tự động:** Tập `set(aug_df["parent_sample_id"]) & set(val_df["sample_id"]) == set()`.

> [!WARNING]
> **Quy chuẩn UTF-8 & Multiline Markdown CSV trên Windows:** Luôn đọc bằng `encoding="utf-8-sig"`, ghi bằng `encoding="utf-8"`, `lineterminator="\n"`, quoting chuẩn (`csv.QUOTE_MINIMAL` hoặc `QUOTE_ALL`). Khi kiểm tra số dòng dữ liệu **luôn dùng `len(pd.read_csv(path))`**, tuyệt đối không đếm số dòng vật lý bằng PowerShell/WC vì Markdown chứa nhiều ký tự xuống dòng `\n`.

### 2.2. Schema `data/glossary/legal_glossary.json`
```json
{
  "version": "1.0",
  "modals_and_conditions": [
    {"en": "shall", "vi": "phải", "note": "Nghĩa vụ bắt buộc"},
    {"en": "shall not", "vi": "không được", "note": "Nghiêm cấm"},
    {"en": "must", "vi": "phải", "note": "Yêu cầu bắt buộc"},
    {"en": "may", "vi": "có quyền", "note": "Quyền/sự cho phép (tùy ngữ cảnh: có thể)"},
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
      "domains": ["contract", "commercial"],
      "priority": 1
    }
  ]
}
```

### 2.3. Chữ ký hàm bắt buộc của `src/glossary.py`
Cả `src/train_qlora.py` (TV2) và `inference.py` (TV3) sẽ import trực tiếp 4 hàm sau:
```python
def load_glossary(path: str = "data/glossary/legal_glossary.json") -> dict:
    """Đọc file JSON Glossary UTF-8 và chuẩn hóa Unicode NFC + khóa tra cứu không phân biệt hoa thường."""

def extract_doc_defined_terms(doc_text: str, direction: str) -> list[dict]:
    """
    Trích xuất thuật ngữ định nghĩa riêng trong 1 tài liệu (chuẩn hóa NFC trước khi regex).
    Hỗ trợ cả mẫu ngoặc đơn '(sau đây gọi là...)' / 'hereinafter referred to as...'
    VÀ mẫu định nghĩa đầu khoản trong 'Điều 2. Giải thích từ ngữ' / 'Article 2. Definitions'.
    direction: 'en2vi' hoặc 'vi2en'.
    Trả về list các dict: {"term": str, "context_def": str, "first_pos": int, "clause_num": str | None}.
    """

def extract_doc_memory_from_translation(
    src_chunk: str,
    tgt_chunk: str,
    direction: str,
) -> list[tuple[str, str]]:
    """
    Gọi ở Pha 1 của inference.py sau khi dịch chunk định nghĩa.
    Ghép cặp (source_term, target_term) dựa theo số thứ tự khoản (k.) trong Điều 2/Article 2
    và cụm ngoặc đơn tương ứng; chỉ giữ cặp đạt ngưỡng tin cậy (không rỗng, độ dài hợp lý).
    """

def match_glossary_for_chunk(
    chunk_text: str,
    direction: str,
    glossary_data: dict,
    domain: str | None = None,
    doc_terms: list[dict] | None = None,
    max_items: int = 15,
) -> list[tuple[str, str]]:
    """
    Chuẩn hóa NFC cho chunk_text, tìm các cặp (source_term, target_term) xuất hiện trong chunk_text.
    Ưu tiên: (1) modals_and_conditions xuất hiện trong chunk,
             (2) doc_terms đã có bản dịch nhất quán (doc_memory),
             (3) terms khớp đúng domain rồi tới terms chung theo priority.
    Giới hạn tối đa max_items cặp để không tràn context window.
    """
```

---

## 3. Lịch trình thực thi chi tiết từng ngày (Ngày 1 → Ngày 14)

### Ngày 1 (`01/01/2027`) — Split dữ liệu phân tầng & Chuyển đổi Public Test
- [ ] Bật UTF-8 trên Windows PowerShell & cài thư viện cơ bản:
  ```powershell
  $env:PYTHONUTF8 = "1"
  pip install pandas openpyxl transformers scikit-learn numpy
  ```
- [ ] Kiểm tra cấu trúc `en-vi-train.csv` và `en-vi-public_test.csv` (6 cột: `sample_id, category, english_path, vietnamese_path, english_markdown, vietnamese_markdown`; tự tìm ở cả thư mục gốc lẫn `data/raw/`, hỗ trợ thêm `.xlsx` nếu có).
- [ ] Viết và chạy `src/split_data.py`:
  * Chuẩn hóa **Unicode NFC** (`unicodedata.normalize("NFC", text)`) cho cả `english_markdown` và `vietnamese_markdown` ngay khi xuất file (loại bỏ dứt điểm `59/854` bài tiếng Việt NFD ngay từ nguồn).
  * Dùng cột `category` làm `domain` (fallback tách tiền tố trước `/` của `sample_id`; xác nhận đủ 7 lĩnh vực).
  * Dùng `sklearn.model_selection.train_test_split(..., test_size=0.1, random_state=42, stratify=df["domain"])`.
  * Xuất `data/splits/train_split.csv` (~768 dòng), `data/splits/val_split.csv` (~86 dòng).
  * Trích thêm **`data/splits/val_fast.csv` (21 dòng = 3 bài × 7 lĩnh vực từ bên trong `val_split.csv`, chọn đại diện ngắn–vừa–dài theo quantile độ dài, ~20–25% tổng token)** để TV2 đánh giá nhanh khi tinh chỉnh và TV3 dùng lại cho **Human Rubric**.
  * Xuất `data/splits/public_test.csv` chuẩn UTF-8 NFC, giữ nguyên thứ tự `sample_id`.
- [ ] Chạy lệnh kiểm tra nhanh:
  ```powershell
  python src/split_data.py
  python -c "import pandas as pd; tr=pd.read_csv('data/splits/train_split.csv'); va=pd.read_csv('data/splits/val_split.csv'); vf=pd.read_csv('data/splits/val_fast.csv'); pt=pd.read_csv('data/splits/public_test.csv'); assert len(set(tr.sample_id)&set(va.sample_id))==0; assert set(vf.sample_id).issubset(set(va.sample_id)); assert len(vf)==21 and len(pt)==50; print('Train:',len(tr),'Val:',len(va),'ValFast:',len(vf),'Public:',len(pt)); print(tr.domain.value_counts())"
  ```
- [ ] Báo TV2 & TV3 pull ngay `data/splits/` để khởi động song song.

### Ngày 2 (`02/01/2027`) — EDA song ngữ & Khóa Mốc 1
- [ ] Hoàn thiện phần EDA trong `notebooks/eda_and_align.ipynb`:
  * Dùng tokenizer **`Qwen/Qwen2.5-1.5B-Instruct`** đo độ dài token (`mean`, `median`, `P90`, `P95`, `P99`, `max`) cho **cả** `english_markdown` và `vietnamese_markdown`.
  * Tính tỷ lệ độ dài token `vi_tokens / en_tokens` (cung cấp trực tiếp cho TV3 chọn `length_ratio` động trong `inference_config.json`!).
  * Khảo sát các mẫu cấu trúc Markdown thực tế: tiêu đề (`#`, `##`, `###`), danh sách đánh số (`1.`, `1.1.`, `(a)`), phân cấp Việt (*Chương – Mục – Điều – Khoản – Điểm*), bảng biểu (`|...|`), số hiệu văn bản (`.../NĐ-CP`, `.../TT-...`), tham chiếu chéo (`Article X`, `Điều X`), ngày tháng và tiền tệ.
  * Kiểm tra tỷ lệ văn bản tiếng Việt chứa ký tự tổ hợp **Unicode NFD** (`unicodedata.normalize("NFC", text) != text`) và các lỗi ký tự lạ/khoảng trắng hỏng (không xóa cấu trúc Markdown).
- [ ] Phối hợp TV2 & TV3 tại **Mốc 1 (Cuối Ngày 2)**: gửi báo cáo tóm tắt phân bố độ dài P95/P99 & tỷ lệ `vi/en` để chốt `max_chunk_tokens` và `length_ratio`.

### Ngày 3 (`03/01/2027`) — Xây dựng `src/aligner.py` & Kiểm định căn chỉnh song song
> [!IMPORTANT]
> **Không nhầm lẫn hai module:** `src/aligner.py` (TV1) dùng để **căn chỉnh cặp song song En↔Vi** cho dữ liệu **huấn luyện**. `src/chunker.py` (TV3) dùng để **tách văn bản đơn ngữ** khi **suy luận**.

- [ ] Viết `src/aligner.py` bám sát **dữ liệu công văn pháp luật thực tế** (không giả định Markdown `#` / bảng `|...|`):
  1. Chuẩn hóa Unicode NFC cho cả 2 văn bản (bảo vệ `english_markdown`, `vietnamese_markdown`).
  2. **Tách riêng phần mở đầu (Preamble):** Mọi nội dung trước `Chapter I / Chương I` hoặc `Article 1 / Điều 1` (gồm Quốc hiệu – Tiêu ngữ 2 cột căn bằng khoảng trắng và phần Căn cứ) gom thành khối mở đầu riêng, giữ nguyên khoảng trắng căn cột.
  3. **Nhận diện Điều khoản thực (loại tham chiếu chéo rớt dòng do ngắt dòng cứng ~100 ký tự):**
     * Bắt buộc đứng đầu đoạn (sau dòng trống `\n\s*\n`), cho phép khoảng trắng đầu dòng + tùy chọn `**` (vì `208/854` bài tiếng Việt in đậm `**Điều 1.**`), theo sau số điều là `.` hoặc `:`:
       ```python
       ARTICLE_RE = re.compile(r"(?m)^\s*(?:\*\*)?(?:Article|Điều)\s+(\d+[a-zA-ZđĐ]?)\s*[\.:]")
       ```
     * **Kiểm tra chuỗi số điều tăng đơn điệu (`1, 2, 3...`)** để loại bỏ tham chiếu chéo kiểu `... tại\n  Điều 36 ...` và các điều khoản nằm trong ngoặc kép của văn bản sửa đổi/bổ sung.
  4. **Phân cấp phụ (Fallback & Sub-splitting):**
     * Với `81/854` văn bản không chia `Article/Điều` và `988` `Điều` dài (> 800 từ EN): tách tiếp theo `Chapter/Chương` → mục La Mã (`^\s*[IVXLCDM]+\.\s+`) → khoản (`^\s*\d+\.\s+`) → điểm (`^\s*[a-zđ]\)\s+`) → đoạn văn cách dòng trống (`\n\s*\n`). Vẫn giữ dự phòng bảng pipe `|...|` cho Private Test.
  5. **Bộ lọc chất lượng cặp căn chỉnh (Quality Gates):**
     * Bỏ cặp rỗng hoặc chỉ chứa tiêu đề mà không có nội dung.
     * Bỏ cặp có số dòng bảng Markdown lệch nhau (nếu xuất hiện bảng `|...|`).
     * Bỏ cặp có tỷ lệ **`vi_chars / en_chars`** ngoài khoảng **`[0.62, 1.45]`** *(siết theo số liệu thật trên 854 cặp train: P01 = `0.70`, trung vị = `0.89`, P99 = `1.30`, tránh lỗi ghép nhầm 1 điều EN với 2–3 điều VI)*.
     * Kiểm tra khớp số lượng **chữ số/mã số** cốt lõi để loại bỏ cặp ghép nhầm điều khoản.
- [ ] Thực hiện **manual spot-check ≥ 20 cặp** ngẫu nhiên thuộc đủ 7 lĩnh vực trong `notebooks/eda_and_align.ipynb`, ghi nhận tỷ lệ cặp chính xác (mục tiêu ≥ 95% trên mẫu kiểm tra).

### Ngày 4 (`04/01/2027`) — Glossary 2 chiều, Augmentation nội tại & Bàn giao Kaggle #1
- [ ] Xây dựng `data/glossary/legal_glossary.json`:
  * Điền đầy đủ bảng `modals_and_conditions` (quyền, nghĩa vụ, cấm, điều kiện, ngoại lệ).
  * Trích xuất cụm từ pháp lý lặp lại từ `train_split.csv` (n-gram, thuật ngữ trong ngoặc, thuật ngữ viết hoa/định nghĩa) → chọn lọc, chuẩn hóa bản dịch đối ứng và gán `domains` (7 lĩnh vực) + `priority` (`1`=cao, `2`=trung bình). Mục tiêu gọn sạch, chính xác cao (**150–400 mục chất lượng** tốt hơn 2.000 mục nhiễu).
- [ ] Hoàn thiện `src/glossary.py` đúng **4 hàm contract** (`load_glossary`, `extract_doc_defined_terms`, `extract_doc_memory_from_translation`, `match_glossary_for_chunk`) và chạy unit test nhỏ kiểm tra cả 2 chiều `en2vi` và `vi2en`.
  * Gợi ý regex cho `extract_doc_defined_terms`:
    * Tiếng Anh: `hereinafter referred to as ["“]?([^"”.,;)]+)["”]?`, `referred to as the ["“]?([^"”.,;)]+)["”]?`, `["“]([^"”]{2,40})["”]\s+means`, **và định nghĩa đầu khoản `Article 2. Definitions`**: `^\s*\d+\.\s+([^,\n]{3,60}?)\s+(?:means|is defined as)\b`.
    * Tiếng Việt: `\(sau đây gọi (?:tắt )?là ["“]?([^"”.,;)]+)["”]?\)`, `được gọi là ["“]?([^"”.,;)]+)["”]?`, **và định nghĩa đầu khoản `Điều 2. Giải thích từ ngữ`**: `^\s*\d+\.\s+([^,\n]{3,60}?)\s+là\b`.
- [ ] Tạo bộ tăng cường nội tại `data/augmented/aug_bidirectional.csv` **chỉ từ `train_split.csv`** (bắt buộc kiểm tra token bằng tokenizer **`Qwen/Qwen2.5-1.5B-Instruct`** thỏa **`src_tokens + tgt_tokens + 350 <= 3072`** — nếu vượt trần thì giảm số điều trong `window` hoặc bỏ mẫu `doc`, **tuyệt đối không để TV2 phải `truncate` mất đuôi bản dịch/EOS**):
  1. `granularity="doc"`: cặp toàn văn bản ngắn thỏa `src_tokens + tgt_tokens + 350 <= 3072` cho cả `en2vi` và `vi2en`.
  2. `granularity="section"` / `"clause"`: các cặp điều khoản/mục song ngữ đã qua bộ lọc chất lượng từ `aligner.py`.
  3. `granularity="window"`: cửa sổ gộp **2–4 điều khoản liên tiếp** (kiểm tra trần `3072` tokens trước khi gộp; nếu vượt thì tự hạ từ 4 → 3 → 2 điều).
  4. *(Tùy chọn nếu kịp thời gian trên Kaggle #1)* `granularity="backtrans"`: dùng model local `≤ 3B` (ví dụ `Qwen2.5-1.5B-Instruct` Zero-shot) dịch ngược có lọc nghiêm ngặt theo tỷ lệ ký tự `[0.62, 1.45]` + bảo toàn số liệu/cấu trúc — **nếu không đủ thời gian hoặc chất lượng nhiễu thì bỏ qua để ưu tiên sạch**.
- [ ] Chạy **kiểm định chống rò rỉ bắt buộc** trước khi bàn giao:
  ```powershell
  python -c "import pandas as pd; aug=pd.read_csv('data/augmented/aug_bidirectional.csv'); va=pd.read_csv('data/splits/val_split.csv'); assert len(set(aug.parent_sample_id)&set(va.sample_id))==0; print('ZERO LEAKAGE OK!'); print(aug.groupby(['direction','granularity']).size())"
  ```
- [ ] Viết `data/augmented/data_card.md` theo đúng yêu cầu Mục 5 đề bài (dùng mẫu ở Mục 4 bên dưới).
- [ ] Push nhánh `feat/tv1-data-glossary`, thông báo TV2 kéo dữ liệu về chạy Run 2 & **bàn giao quyền dùng Kaggle #1 cho TV2 từ Ngày 5**.

### Ngày 5–6 (`05–06/01/2027`) — Hỗ trợ tinh chỉnh dữ liệu & Kiểm tra chéo lỗi sơ bộ
- [ ] Nếu TV2 báo phân tích Run 1/Run 2 có lỗi mất bảng hoặc cắt cụt đoạn ở một số mẫu, lọc nhanh lại `aug_bidirectional.csv` (bản `v1.1`, ghi chú thay đổi trong `data_card.md`).
- [ ] Hỗ trợ TV3 kiểm tra độ phủ của `legal_glossary.json` khi chạy `src/eval.py` (loại bỏ các thuật ngữ quá ngắn/mơ hồ gây false positive như `"may"` đứng trong `"May 2025"`).
- [ ] Tham gia đồng bộ **Mốc 2 (Cuối Ngày 6)**.

### Ngày 7–9 (`07–09/01/2027`) — Phân tích lỗi dữ liệu/thuật ngữ & Chấm Human Rubric
- [ ] Nhận file CSV mẫu phân tầng **14–21 tài liệu (2–3 mẫu × 7 lĩnh vực)** do TV3 xuất từ `src/eval.py --export_rubric_samples 21`.
- [ ] Chấm điểm độc lập theo **Human Rubric (thang 1–5)** cho các tiêu chí: quyền/nghĩa vụ, điều kiện/ngoại lệ, độ chính xác thuật ngữ, tính nhất quán trong toàn văn bản.
- [ ] Chọn **3–5 ví dụ lỗi khó** liên quan tới dữ liệu/Glossary/định nghĩa động (so sánh trước vs sau khi dùng Glossary & Augmentation) để đưa vào báo cáo.
- [ ] Xác nhận đóng băng dữ liệu & Glossary tại **Mốc Freeze (Cuối Ngày 9)**.

### Ngày 10–12 (`10–12/01/2027`) — Viết báo cáo Phần 1 & Kiểm tra chéo file nộp
- [ ] Viết hoàn chỉnh `report/part1_data_glossary.md` (theo dàn ý Mục 5) gửi TV3 ghép PDF **trước cuối Ngày 10**.
- [ ] Thực hiện **kiểm tra chéo `public_test_submission.csv`** (Ngày 11–12): xác nhận UTF-8, `len(pd.read_csv(...)) == 50`, không đảo ngược `vi_prediction`/`en_prediction`, soi ngẫu nhiên ≥ 5 văn bản xem số liệu, thời hạn, ký hiệu văn bản, bảng biểu và điều khoản ngoại lệ.

### Ngày 13–14 (`13–14/01/2027`) — Tập vấn đáp & Bảo vệ
- [ ] Diễn tập mock Q&A chung với TV2 & TV3 (60–90 phút, Ngày 13).
- [ ] Ôn kỹ ngân hàng câu hỏi trọng tâm TV1 (Mục 7) và nắm tổng quan mô hình + `inference.py` của nhóm.

---

## 4. Mẫu chuẩn `data/augmented/data_card.md` (Bắt buộc theo đề bài)

```markdown
# Data Card — Bộ Dữ Liệu Tăng Cường Nội Tại (`aug_bidirectional.csv`)

## 1. Nguồn dữ liệu (Data Source)
- Nguồn duy nhất: `data/splits/train_split.csv` (768 cặp tài liệu thuộc 7 lĩnh vực pháp luật, trích từ `en-vi-train.csv` gốc của đề bài).
- Tuyệt đối KHÔNG sử dụng `val_split.csv`, `en-vi-public_test.xlsx` hay bất kỳ API/dữ liệu bên ngoài nào.

## 2. Phương pháp tạo dữ liệu (Creation Method)
- Chuẩn hóa Unicode NFC cho tiếng Việt (giữ nguyên cú pháp Markdown).
- `doc`: Toàn bộ cặp tài liệu ngắn nằm trong ngưỡng token huấn luyện.
- `section` / `clause`: Căn chỉnh song song Markdown En↔Vi theo tiêu đề (`#`, `##`) và điều khoản (`Article X` ↔ `Điều X`) bằng `src/aligner.py`.
- `window`: Gộp 2–4 điều khoản liên tiếp liền kề (không cắt ngang bảng biểu/danh sách).
- Tạo cả hai chiều `en2vi` và `vi2en` cân bằng số lượng mẫu.

## 3. Bộ lọc chất lượng & Chống rò rỉ (Filtering & Leakage Check)
- Lọc bỏ cặp rỗng, cặp chỉ có tiêu đề, cặp lệch cấu trúc bảng Markdown (`|...|`), cặp có tỷ lệ độ dài bất thường và cặp lệch mã số điều khoản.
- Kiểm tra tự động: `set(parent_sample_id) ∩ set(val_split.sample_id) = ∅`.
- Kiểm định thủ công (spot-check): ≥ 20 cặp ngẫu nhiên trên 7 lĩnh vực.

## 4. Thống kê số lượng mẫu
| Chiều | `doc` | `section` | `clause` | `window` | Tổng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en2vi` | ... | ... | ... | ... | ... |
| `vi2en` | ... | ... | ... | ... | ... |

## 5. Cách sử dụng khi huấn luyện (Usage in Training)
- Được nạp bởi `src/train_qlora.py` ở **Run 2** (`LoRA + Intrinsic Aug`) và **Run 3** (`LoRA + Aug + Glossary Prompting`).
- Luôn đánh giá trên tập cố định `data/splits/val_split.csv` chưa qua tăng cường.
```

---

## 5. Dàn ý `report/part1_data_glossary.md`

1. **Tổng quan & Phân tích dữ liệu (EDA song ngữ):** Bảng thống kê 7 lĩnh vực, biểu đồ/bảng phân bố token (mean, median, P95, P99, max), tỷ lệ độ dài token `vi/en`, các đặc thù pháp lý Việt–Anh & tỷ lệ Unicode NFD.
2. **Chiến lược chia dữ liệu & Chống rò rỉ:** Quy trình stratified split 90/10 (`seed=42`), quy tắc cách ly tuyệt đối `val_split.csv`.
3. **Căn chỉnh song song Markdown (`src/aligner.py`):** Thiết kế thuật toán, phân biệt với `src/chunker.py` đơn ngữ, bộ lọc chất lượng và kết quả spot-check thủ công.
4. **Glossary pháp lý 2 chiều (Tĩnh + Động):** Cấu trúc `legal_glossary.json`, bảng chuẩn hóa modals/điều kiện/ngoại lệ, cơ chế trích xuất thuật ngữ định nghĩa riêng trong từng tài liệu.
5. **Tăng cường dữ liệu nội tại (`aug_bidirectional.csv`):** Động cơ chọn phương pháp nội tại, bảng thống kê từng `granularity`, lý do không dùng dữ liệu/API ngoài.
6. **Phân tích lỗi định tính góc nhìn dữ liệu:** 3–5 ví dụ thực tế minh họa tác động của NFC, căn chỉnh song song và Glossary.

---

## 6. Bẫy kỹ thuật thường gặp & Cách xử lý (TV1)

* **Lỗi Excel Windows chèn BOM / hỏng dấu tiếng Việt:** Đọc bằng `encoding="utf-8-sig"`, kiểm tra ký tự đầu cột `sample_id` không dính `\ufeff`.
* **Lỗi `may` (động từ tình thái) khớp nhầm tháng `May` (tháng 5):** Trong `match_glossary_for_chunk`, dùng regex ranh giới từ `\b` và bỏ qua `"may"` khi theo sau là năm/số ngày (vd: `May \d{1,2}|May 20\d{2}`).
* **Căn chỉnh mù theo thứ tự dòng:** Một bên có thể thêm dòng chú thích hoặc tách 1 đoạn thành 2 đoạn. Nếu số section lệch nhau và không khớp mã `Article X` ↔ `Điều X`, thà **bỏ cặp đó** còn hơn đưa cặp lệch nghĩa vào tập train (nhiễu dữ liệu nặng hơn thiếu dữ liệu).
* **Rò rỉ dữ liệu gián tiếp:** Không trích Glossary từ toàn bộ `en-vi-train.csv` gốc — **chỉ được đọc `data/splits/train_split.csv`**.

---

## 7. Checklist hoàn thành (DoD — TV1) & Ngân hàng câu hỏi vấn đáp

### Checklist DoD
- [ ] `data/splits/{train_split,val_split,val_fast,public_test}.csv` đúng số lượng, đủ 7 lĩnh vực, chuẩn Unicode NFC UTF-8.
- [ ] `src/aligner.py` xử lý đúng văn bản khoảng trắng/hard-wrap/in đậm `**Điều X.**`/không có `Điều`, lọc tỷ lệ `[0.62, 1.45]`, có kết quả manual spot-check ≥ 20 cặp.
- [ ] `data/glossary/legal_glossary.json` + `src/glossary.py` đúng 4 hàm contract (gồm bắt `Điều 2/Article 2` và `extract_doc_memory_from_translation`), có kiểm tra loại false positive cơ bản.
- [ ] `data/augmented/aug_bidirectional.csv` qua assertion zero-leakage & giới hạn token `<= 3072` + `data/augmented/data_card.md` đầy đủ 5 mục.
- [ ] Đã bàn giao Kaggle #1 cho TV2 (Cuối Ngày 4).
- [ ] Hoàn tất chấm Human Rubric, `report/part1_data_glossary.md` và kiểm tra chéo `public_test_submission.csv`.

### Ngân hàng câu hỏi vấn đáp trọng tâm (TV1)
1. **Làm sao nhóm đảm bảo không có rò rỉ dữ liệu giữa tập train, glossary, augmentation và tập validation?** *(Nêu cách tách stratified `seed=42` từ Ngày 1, chỉ dùng `train_split.csv`, assertion giao `parent_sample_id` rỗng.)*
2. **Tại sao phải có cả `src/aligner.py` lẫn `src/chunker.py`? Hai module khác nhau chỗ nào?** *(`aligner.py` ghép cặp song song En↔Vi cho huấn luyện; `chunker.py` cắt đơn ngữ bảo toàn bảng khi suy luận.)*
3. **Dynamic Per-Document Glossary giải quyết vấn đề gì mà Glossary tĩnh không làm được?** *(Các tên gọi định nghĩa riêng trong từng hợp đồng/văn bản mới như "Bên A", "Lessor" — truyền nhất quán qua mọi chunk.)*
4. **Vì sao nhóm chọn Augmentation nội tại thay vì dịch thêm bằng API bên ngoài?** *(Tuân thủ quy định không API ngoài, bảo đảm độ tin cậy pháp lý, không lệch văn phong và tái lập 100%.)*
5. **Những rủi ro nào khi căn chỉnh song song tự động và nhóm đã lọc nhiễu ra sao?** *(Lệch section, lệch bảng, lệch số liệu, tỷ lệ độ dài bất thường + spot-check thủ công.)*
6. **Vì sao phải chuẩn hóa Unicode NFC cho tiếng Việt?** *(Tránh cùng 1 từ tiếng Việt bị tách thành 2 dạng mã hóa NFD/NFC gây phân mảnh token, giảm khớp Glossary và giảm BLEU.)*
