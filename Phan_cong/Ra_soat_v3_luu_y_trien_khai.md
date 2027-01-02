# Rà Soát Bộ Kế Hoạch Phân Công (v3) — 5 Điểm Kỹ Thuật Cần Chốt Trước Khi Code

> **Ngày kiểm định:** `01/01/2027`
> **Phạm vi rà soát (Phiên bản v3):**
> - [Phan_cong_chung.md](Phan_cong_chung.md)
> - [Quyet_dinh_ngoai_de_bai.md](Quyet_dinh_ngoai_de_bai.md)
> - [ke_hoach_tv1_data_glossary.md](ke_hoach_tv1_data_glossary.md)
> - [ke_hoach_tv2_train_ablation.md](ke_hoach_tv2_train_ablation.md)
> - [ke_hoach_tv3_system_eval.md](ke_hoach_tv3_system_eval.md)

---

## 1. Đánh giá tổng quan bản v3

* **Bộ kế hoạch v3 đã rất thực tế, kín kẽ và cân bằng tải giữa 3 thành viên:**
  * Đã giải quyết triệt để nút cổ chai của TV3 bằng cách chuyển `notebooks/baseline_nmt.ipynb` và `src/eval_metrics.py` sang TV1.
  * Đã cắt bỏ hợp lý các thành phần phức tạp/dễ vỡ không tương xứng với quỹ thời gian 11 ngày (Dynamic Per-Document Glossary 2 pha, `Gemma-2-2B-it`, `Run 2b`, `backtrans`, `openpyxl`).
  * Đã giải quyết bài toán độ dài văn bản (~40–50M tokens/epoch, ~1,4M output tokens trên `public_test.csv`) bằng benchmark chốt model ở Ngày 2–3, subsampling phân tầng + 1 epoch/Run, chấm Human Rubric trên đoạn trích 1–2k ký tự và sinh sớm `public_test_submission.csv` từ Ngày 8–9.
* **Mục đích tài liệu này:** Ghi nhận **5 bẫy kỹ thuật tinh tế còn lại ở mức ghép code / chấm bài / vấn đáp** để 3 thành viên chốt ngay trước khi bắt đầu code Ngày 2 (`02/01/2027`).

---

## 2. Bảng tóm tắt 5 điểm cần chốt

| Mã | Mức độ | Vấn đề kỹ thuật | File liên quan | Ai xử lý |
| :-: | :---: | :--- | :--- | :---: |
| **V1** | **Cao** | `aligner.py` gọi trực tiếp `split_markdown_chunks()` (đã gộp/tách theo ngưỡng token) sẽ gây lệch ranh giới chunk giữa EN và VI | `TV1`, `TV3` | **TV3 & TV1** |
| **V2** | **Cao** | Lưu file checkpoint tạm mỗi 5 tài liệu trong `inference.py` có rủi ro nạp nhầm kết quả cũ khi giảng viên chấm `private.csv` | `TV3` | **TV3** |
| **V3** | **Trung bình** | Chưa chốt tên tệp và schema cố định cho tập dữ liệu đầu vào của **Run 1** (bàn giao cuối Ngày 3) | `TV1`, `TV2` | **TV1 & TV2** |
| **V4** | **Trung bình** | Gộp cả **Window/Doc Augmentation** và **Static Glossary** vào chung **Run 2** dễ bị hỏi vặn biến nhiễu lúc vấn đáp | `TV2`, `TV3` | **TV2** |
| **V5** | **Trung bình** | `vinai-translate-v2` là model dịch câu/đoạn ngắn (không nhét chunk 1.024 tokens) & cần chốt công thức tất định cho `Terminology Consistency` | `TV1`, `TV2` | **TV1** |

---

## 3. Chi tiết từng điểm & Giải pháp cụ thể

### V1. [Cao] Tách `src/chunker.py` thành 2 tầng để `aligner.py` không bị lệch ranh giới EN–VI

* **Vị trí:** `ke_hoach_tv1_data_glossary.md` (Mục 3 - Ngày 3), `ke_hoach_tv3_system_eval.md` (Mục 2.1).
* **Vấn đề:** Hàm `split_markdown_chunks(text, tokenizer, max_chunk_tokens=1024)` vừa **gộp các điều ngắn** vừa **tách các điều vượt `1024` tokens**. Khi chạy độc lập cho tiếng Anh và tiếng Việt, cùng một điều khoản có thể bên EN là **950 tokens (1 chunk)** còn bên VI là **1.100 tokens (bị tách thành 2 chunk)**, dẫn đến lệch số lượng và ranh giới chunk khiến `aligner.py` ghép trượt cặp.
* **Giải pháp:** TV3 thiết kế `src/chunker.py` gồm 2 tầng rõ ràng:
  ```python
  def split_structural_units(text: str) -> list[dict]:
      """
      Tầng 1 (dùng chung cho aligner.py của TV1):
      Chỉ tách thuần theo cấu trúc văn bản (Preamble Quốc hiệu, Article|Điều tăng đơn điệu
      với article_num, hoặc fallback Chương/I./1./\n\n) — KHÔNG gộp hay tách theo ngưỡng token.
      """

  def split_markdown_chunks(
      text: str,
      tokenizer,
      max_chunk_tokens: int = 1024,
  ) -> list[dict]:
      """
      Tầng 2 (dùng cho inference.py của TV3):
      Gọi split_structural_units(text), sau đó mới gộp các đơn vị ngắn / tách nhỏ đơn vị > max_chunk_tokens.
      """
  ```
  * `src/aligner.py` gọi **`split_structural_units()`** cho cả EN & VI → ghép cặp 1-1 theo `article_num` / Preamble → nếu cặp điều khoản nào vượt trần `3072` tokens thì tách nhỏ đồng thời cả 2 bên theo khoản `1., 2.` rồi mới gộp `window` (2–3 điều đã căn chỉnh).

---

### V2. [Cao] Kiểm soát an toàn cơ chế checkpoint tạm trong `inference.py` khi chấm `private.csv`

* **Vị trí:** `ke_hoach_tv3_system_eval.md` (Mục 3 - Ngày 6–7).
* **Vấn đề:** Nếu `inference.py` lưu file checkpoint tạm mỗi 5 tài liệu vào một đường dẫn cố định (ví dụ `tmp_checkpoint.csv`) và tự động đọc lại ở lần chạy sau, thì chỉ cần còn sót file tạm từ lượt chạy `public_test.csv`, khi giảng viên chấm `private.csv` bằng lệnh chuẩn:
  ```bash
  python inference.py --input private.csv --model_dir ./models --output predictions.csv
  ```
  chương trình có nguy cơ **nạp nhầm bản dịch cũ** hoặc ghi lệch dòng!
* **Giải pháp:**
  1. **Mặc định TẮT resume** khi chạy lệnh chuẩn đề bài (chỉ kích hoạt nếu người dùng truyền rõ cờ tùy chọn `--resume`).
  2. Nếu dùng file tạm trong lúc chạy dài, đặt tên file tạm gắn theo tên/hash của `--input` + `--output` (ví dụ `<output>.<input_hash>.tmp.jsonl`) và **tự động xóa sạch ngay sau khi ghi thành công tệp `--output`**.

---

### V3. [Trung bình] Chốt tên file & schema thống nhất cho tập dữ liệu **Run 1**

* **Vị trí:** `ke_hoach_tv1_data_glossary.md` (Mục 1.1, Mục 2.1, Ngày 3), `ke_hoach_tv2_train_ablation.md` (Ngày 4–5).
* **Vấn đề:** Cuối Ngày 3, TV1 bàn giao tập cặp song song sạch đã subsampling từ `aligner.py` để TV2 chạy Run 1, nhưng bộ kế hoạch chưa ấn định **đường dẫn file** và **tên cột** của tập này.
* **Giải pháp:** Chốt thống nhất trong giao ước giữa TV1 và TV2:
  * **Đường dẫn:** `data/splits/train_aligned_base.csv`
  * **Schema:** Dùng **đúng 7 cột y hệt `data/augmented/aug_bidirectional.csv`**:
    ```text
    aug_id,parent_sample_id,domain,granularity,direction,source_text,target_text
    ```
    *(trong đó `granularity` là `"clause"` / `"section"`, không gồm `"doc"` và `"window"`).*
  * Nhờ vậy `src/train_qlora.py` của TV2 nạp cả Run 1 và Run 2 bằng **đúng 1 hàm loader duy nhất**.

---

### V4. [Trung bình] Hóa giải câu hỏi "biến nhiễu" (confounding) khi gộp **Window Aug** và **Glossary** vào chung **Run 2**

* **Vị trí:** `ke_hoach_tv2_train_ablation.md` (Ngày 6–7 & Mục 4).
* **Vấn đề:** Vì đã tinh gọn còn 2 Run lõi (`Run 1: LoRA Base` → `Run 2: + Glossary & Window Aug`), khi vấn đáp giảng viên rất dễ hỏi: *"Điểm tăng ở Run 2 là do Augmentation (`window`/`doc`) hay do Static Glossary Prompting?"*.
* **Giải pháp (tốn 0 phút train thêm):**
  * Vì checkpoint **Run 2** đã được train kèm **15–20% glossary dropout**, chỉ cần dùng chính checkpoint **Run 2** chạy suy luận so sánh trên `data/splits/val_fast.csv` (21 bài, ~20–30 phút trên Kaggle `T4×2`) ở **2 chế độ**:
    1. `Run 2 (infer WITHOUT glossary)`
    2. `Run 2 (infer WITH glossary)`
  * Đưa thêm 1 dòng đối chiếu này vào bảng Ablation trong báo cáo sẽ tách bạch rõ tác động riêng của **Static Glossary** vs **Augmentation + Training** mà không tốn thêm bất kỳ vòng fine-tune nào.

---

### V5. [Trung bình] Lưu ý kỹ thuật khi chạy `vinai/vinai-translate-v2` & Công thức tất định cho `Terminology Consistency`

1. **Cách chia đầu vào cho `vinai/vinai-translate-v2` (Baseline NMT & nhánh dự phòng):**
   * Mô hình dựa trên `mBART-large-50` (~611M tham số, vẫn `≤ 3.00B`), giới hạn 1.024 tokens nhưng được huấn luyện ở **cấp câu / đoạn ngắn**.
   * **Bắt buộc:** Sau khi unwrap dòng ngắt cứng ~100 ký tự trong cùng đoạn văn (trừ Quốc hiệu 2 cột), TV1 phải **tách theo từng đoạn ngắn hoặc câu (≤ 256 tokens)** để dịch theo batch rồi ghép lại theo dấu `\n\n` gốc. Không đưa nguyên chunk 1.024 tokens vào `vinai-translate-v2` vì mô hình sẽ cắt cụt câu và tụt BLEU giả tạo.
   * Nếu Mốc 1 (Cuối Ngày 3) kích hoạt nhánh dự phòng `dual_nmt`, lưu ý Run 2 sẽ chuyển sang fine-tune Seq2Seq trên cặp đoạn ngắn (không dùng `prompt_builder.py` kiểu Causal LM).
2. **Công thức cụ thể cho `compute_terminology_consistency()` trong `src/eval_metrics.py`:**
   * Vì không có bộ căn chỉnh từ (word aligner) giữa văn bản nguồn và đích, TV1 nên chốt công thức tất định, dễ giải thích lúc vấn đáp:
     * Với mỗi văn bản, lọc tất cả thuật ngữ nguồn trong `legal_glossary.json` có số lần xuất hiện `c_src >= 2`.
     * Đếm số lần thuật ngữ đích chuẩn xuất hiện trong bản dịch (`c_tgt`) — hoặc tỷ lệ khớp lặp `min(c_tgt, c_src) / c_src` (bỏ qua nếu không có thuật ngữ nào lặp `>= 2`), lấy trung bình macro trên toàn tập đánh giá.
     * Bổ sung kiểm tra độ phân tán (nếu 1 thuật ngữ nguồn có nhiều biến thể đích trong từ điển đồng nghĩa, kiểm tra tỷ lệ dùng biến thể chiếm đa số `max_variant_count / total_variant_count`).

---

## 4. Checklist 1 phút trước khi bắt đầu code Ngày 2 (`02/01/2027`)

- [ ] **TV1:** Xuất tập Run 1 đúng đường dẫn `data/splits/train_aligned_base.csv` (7 cột giống `aug_bidirectional.csv`); tách đoạn ngắn/câu `≤ 256` tokens cho `vinai-translate-v2`; chốt công thức tất định cho `compute_terminology_consistency()`.
- [ ] **TV2:** Đọc cùng 1 schema 7 cột cho Run 1 & Run 2; bổ sung 1 phép chạy inference ngắn trên `val_fast.csv` (`Run 2` bật vs tắt Glossary) để tách bạch đóng góp của Glossary khi vấn đáp.
- [ ] **TV3:** Cung cấp `split_structural_units(text)` (tầng 1) trong `src/chunker.py` cho TV1 gọi vào `aligner.py`; tắt mặc định `--resume` và tự xóa file checkpoint tạm trong `inference.py`.
