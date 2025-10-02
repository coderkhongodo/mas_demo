## MAS Demo — Phân tích bài đăng (Text Sentiment + Image Zero-Shot)

Dự án là một notebook (`demo_MAS.ipynb`) trình diễn hệ Multi-Agent System (MAS) để phân tích nhanh một bài đăng mạng xã hội dựa trên:
- TextAgent: phân tích cảm xúc bình luận tiếng Việt bằng mô hình Hugging Face.
- ImageAgent: nhận diện nội dung ảnh theo dạng zero-shot (CLIP) dựa trên danh sách nhãn gợi ý.
- SynthesisAgent: tổng hợp kết quả thành báo cáo ngắn gọn.

Notebook có thể chạy khi không có ảnh (chỉ phân tích bình luận) hoặc khi có ảnh (kết hợp cả hai nguồn).


## Kiến trúc MSA (Multi-Agent System Architecture)
- TextAgent (`TextAgent`): tải mô hình sentiment VN, có cơ chế fallback giữa nhiều model công khai. Đầu ra mỗi bình luận gồm `label` (NEG/POS/NEU) và `score`.
- ImageAgent (`ImageAgent`): dùng CLIP (`openai/clip-vit-base-patch32`) để tính xác suất giữa ảnh và danh sách nhãn ứng viên (`candidate_texts`).
- SynthesisAgent (`SynthesisAgent`): nối kết quả, đếm POS/NEG/NEU, áp dụng một quy tắc tóm tắt ngắn.
- Orchestrator (`Orchestrator`): điều phối các agent, chuẩn hóa đầu vào, gọi các agent và trả về cả cấu trúc kết quả lẫn báo cáo text.

Luồng xử lý: nhận `image_path`, `caption`, `comments` → chạy TextAgent cho danh sách bình luận → chạy ImageAgent với `candidate_texts` → SynthesisAgent tổng hợp thành báo cáo.


## Cài đặt môi trường
Yêu cầu: Python 3.10 hoặc 3.11, pip mới. Khuyến nghị dùng môi trường ảo.

```bash
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.venv\Scripts\activate

# Cập nhật pip và cài phụ thuộc
pip install -U pip
pip install "torch==2.2.2" "transformers==4.43.3" sentencepiece pillow "numpy==1.26.4"

# (tùy chọn nếu chưa có) cài Jupyter
pip install jupyter
```

Lưu ý:
- Lần đầu chạy sẽ tải model từ Hugging Face, cần internet.
- Có GPU sẽ nhanh hơn; không có vẫn chạy trên CPU.


## Cách chạy nhanh (Notebook)
1) Mở `demo_MAS.ipynb` bằng JupyterLab/Jupyter Notebook/VS Code.
2) Chạy cell cài đặt phụ thuộc (nếu cần). Trên Colab có thể giữ nguyên cell `pip install` có sẵn.
3) Chỉnh cấu hình thí nghiệm (ảnh, caption, comments) trong cell cấu hình, sau đó chạy toàn bộ.

Đoạn cấu hình quan trọng trong notebook:

```python
IMG_PATH = "/path/to/your_image.jpg"  # để None hoặc đường dẫn không tồn tại nếu muốn bỏ qua ảnh
CAPTION = "Mô tả/caption của bài đăng"
COMMENTS = [
    "Bình luận 1",
    "Bình luận 2",
    # ...
]

post = PostInput(
    image_path=IMG_PATH if IMG_PATH and os.path.exists(IMG_PATH) else None,
    caption=CAPTION,
    comments=COMMENTS,
)

orc = Orchestrator()
result = orc.run(post)
```

Kết quả gồm:
- `result["image_top"]`: top nhãn ảnh và xác suất.
- `result["comments"]`: danh sách cảm xúc từng bình luận.
- `result["report"]`: báo cáo tổng hợp dạng văn bản.


## Các nơi có thể thay đổi để thử nghiệm hướng khác / dữ liệu khác
### 1) Dữ liệu đầu vào
- Ảnh: thay `IMG_PATH` sang ảnh khác; để `None` hoặc đường dẫn không tồn tại để bỏ qua phần ảnh.
- Caption: thay `CAPTION` để mô phỏng nội dung bài đăng khác lĩnh vực.
- Bình luận: thêm/bớt/sửa `COMMENTS` để kiểm tra độ ổn định mô hình.

### 2) ImageAgent (Zero-Shot CLIP)
- Danh sách nhãn: sửa ngay trong `Orchestrator.run()` biến `candidate_texts` để phù hợp domain của bạn, ví dụ: thực phẩm, du lịch, xe cộ, thời trang, v.v.

```python
candidate_texts = [
    "perfume product", "cosmetics", "lipstick", "skin care",
    # thêm nhãn riêng cho miền của bạn
]
image_results = self.image_agent.analyze(post.image_path, candidate_texts, top_k=7)
```

- Số lượng top: đổi `top_k` để hiển thị nhiều/ít nhãn hơn.
- Mô hình CLIP: thay tham số `model_id` khi khởi tạo `ImageAgent`, ví dụ `openai/clip-vit-large-patch14` nếu tài nguyên cho phép.

```python
self.image_agent = ImageAgent(model_id="openai/clip-vit-large-patch14")
```

- Thiết bị: `ImageAgent` tự chọn `cuda` nếu có; có thể truyền ép thiết bị khi tạo.

```python
self.image_agent = ImageAgent(device="cuda")  # hoặc "cpu"
```

### 3) TextAgent (VN Sentiment)
- Chọn model ưu tiên: thay thứ tự hoặc nội dung `self.model_try` trong `TextAgent.__init__`, hoặc truyền `model_id` cụ thể khi tạo.

```python
self.text_agent = TextAgent(model_id="5CD-AI/Vietnamese-Sentiment-visobert")
```

- Thiết bị: truyền `device` cho pipeline (GPU nếu khả dụng và driver phù hợp).

```python
self.text_agent = TextAgent(device=0)  # GPU id 0 nếu PyTorch nhận diện được CUDA
```

### 4) SynthesisAgent (tổng hợp logic)
- Quy tắc nhận định: hiện tại so sánh tổng POS và NEG để sinh câu kết luận. Có thể chỉnh ngưỡng, ví dụ yêu cầu tỉ lệ POS ≥ 60% mới coi là tích cực.
- Định dạng báo cáo: thêm/bớt dòng, đổi ngôn ngữ, hoặc thêm các thống kê khác (trung bình điểm, độ lệch chuẩn score, v.v.).

### 5) Orchestrator (điều phối)
- Có thể chạy thực sự song song hai agent (hiện demo tuần tự cho dễ đọc). Nếu cần, dùng `concurrent.futures` hoặc `asyncio` để tối ưu thời gian.
- Thay đổi pipeline xử lý: ví dụ lọc tiền xử lý bình luận, chuẩn hóa tiếng Việt, loại ký tự đặc biệt trước khi phân tích sentiment.


## Ví dụ đầu ra rút gọn
```text
=== IMAGE TOP PREDICTIONS ===
perfume product: 0.999
cosmetics: 0.001
...

=== COMMENT SENTIMENTS ===
- "Mùi này đỉnh thật sự!" -> POS (1.00)
- "Thích mùi nhưng giá hơi cao" -> NEU (1.00)
- "Sản phẩm tệ" -> NEG (1.00)

=== SYNTHESIZED REPORT ===
 BÁO CÁO PHÂN TÍCH BÀI ĐĂNG (MAS Demo)
- Caption: ...
- Ảnh (CLIP zero-shot): ...
  Kết luận: Ảnh được nhận diện là ...
- Bình luận (sentiment): ...
- Tổng quan sentiment: POS=..., NEG=..., NEU=...
- Nhận định: ...
```


## Gợi ý thực hành thêmthêm
- Đặt nhãn `candidate_texts` càng sát domain càng tốt để tăng độ chính xác zero-shot.
- Thử nhiều mô hình sentiment VN khác nhau để chọn mô hình phù hợp dữ liệu của bạn.
- Khi chạy trên GPU, đảm bảo phiên bản CUDA tương thích với bản `torch` đang dùng.
- Quản lý cache của Hugging Face để tiết kiệm thời gian tải model giữa các lần chạy.

