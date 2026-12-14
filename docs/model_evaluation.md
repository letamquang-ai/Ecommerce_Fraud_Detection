# Hướng dẫn đọc và sử dụng kết quả đánh giá gian lận

Hệ thống chấm điểm rủi ro cho từng giao dịch `TRANSFER` hoặc `CASH_OUT`. Điểm càng cao, giao dịch càng đáng kiểm tra. Nhóm dùng hai ngưỡng để quyết định duyệt ngay, chuyển cho nhân viên hoặc chặn.

| Bạn đang làm gì? | Nên mở trước |
|---|---|
| Tổng hợp báo cáo hoặc làm slide | [Notebook đã chạy](../evaluation.ipynb) và [kết luận kinh doanh](../reports/evaluation/decision_memo.md) |
| Kiểm tra dữ liệu đầu vào | [Từ điển dữ liệu](data_dictionary.md) và [số giao dịch từng tập](../reports/modeling/split_summary.json) |
| So sánh mô hình | [20 cấu hình trên validation](../reports/evaluation/validation.csv) và [biểu đồ PR, ROC](../reports/evaluation/comparison.png) |
| Làm API và hàng đợi kiểm duyệt | [Quy tắc đã chọn](../reports/evaluation/policy.json) và mục tích hợp bên dưới |

## Đọc kết quả để làm slide

Trên [tập test](../reports/evaluation/test.csv), chọn dòng `candidate = xgboost_under`, `scope = all`. Dòng này bao gồm 831.123 giao dịch thuộc hai loại trên. Các dòng theo loại và dòng loại trừ giá trị bất thường là các tập con, nên không cộng chúng vào tổng.

| Câu hỏi | Kết quả test |
|---|---|
| Hệ thống đã cảnh báo bao nhiêu giao dịch? | 7.681, gồm 6.118 chuyển kiểm tra và 1.563 chặn tự động |
| Bao nhiêu cảnh báo đúng (precision)? | 1.446 / 7.681 = 18,83% |
| Bao nhiêu vụ gian lận được cảnh báo (recall)? | 1.446 / 4.647 = 31,12%. Còn 3.201 vụ được duyệt |
| Các cảnh báo bao phủ bao nhiêu tiền gian lận? | 74,68% tổng giá trị gian lận, trước khi nhân viên kiểm tra |
| Có bao nhiêu giao dịch hợp lệ bị chặn? | 635 / 826.476 = 0,077% |

**Điểm cần nói rõ khi thuyết trình** là 74,68% đo giá trị giao dịch bị gắn cờ. Số tiền thực sự thu hồi còn phụ thuộc vào kết quả xử lý. PaySim không xác định đơn vị tiền gốc, nên giữ đơn vị nguồn khi báo cáo chi phí.

## Vì sao chọn XGBoost dù LightGBM có AP cao hơn?

1. **Train (55% đầu)** — Nhóm thử bốn mô hình với năm cách huấn luyện. Chỉ thay đổi trọng số hoặc lấy mẫu trên train. Với XGBoost được chọn, nhóm giữ 2.880 giao dịch fraud và lấy ngẫu nhiên 144.000 giao dịch hợp lệ.
2. **Validation (15% tiếp theo)** — AP đo chất lượng xếp hạng qua nhiều ngưỡng. LightGBM có trọng số đạt AP cao nhất (0,22280). XGBoost lấy mẫu giảm đạt AP 0,20675 nhưng cho chi phí ước tính thấp nhất khi giới hạn lượng cần duyệt ở 1% và tỷ lệ chặn nhầm ở 0,5% giao dịch hợp lệ.
3. **Test (30% cuối)** — Giữ nguyên mô hình và ngưỡng để đánh giá trên dữ liệu tương lai. LightGBM với SMOTENC có chi phí test thấp hơn. Nhóm giữ lựa chọn từ validation và cần kiểm tra lại trên giai đoạn mới trước khi triển khai thực tế.

Mô phỏng giả định bỏ lọt fraud gây mất 50% giá trị giao dịch và nhân viên phát hiện 90% fraud được chuyển kiểm tra. Phí kiểm tra và phí chặn nhầm lần lượt bằng 0,5% và 10% trung vị số tiền giao dịch hợp lệ trên train. Xem [so sánh ngưỡng](../reports/evaluation/thresholds.csv) và [phân tích độ nhạy](../reports/evaluation/sensitivity.csv). Mức giảm chi phí khoảng 25% là so với chặn ở ngưỡng 0,5 trên cùng mô hình ở **validation**.

## Tích hợp vào API

Cần lấy cùng lúc `models/evaluation/pipeline.joblib` và `models/evaluation/policy.json` từ cùng lần chạy. Hai file này nằm ngoài Git. Bản [policy trong báo cáo](../reports/evaluation/policy.json) giúp đối chiếu ngưỡng. Không ghép ngưỡng này với model đã huấn luyện lại trên train + validation.

Chạy từ thư mục gốc. Nạp mô hình một lần khi API khởi động. Hàm dưới đây nhận một giao dịch theo [schema đầu vào](../model_code/config.py) và lịch sử đã tính trước thời điểm giao dịch.

```python
import json
from pathlib import Path
from model_code.inference import FraudModelScorer

folder = Path("models/evaluation")
policy = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
scorer = FraudModelScorer.from_path(folder / "pipeline.joblib")

def score_payment(record, history):
    return scorer.score_transaction(
        record, precomputed_history=history, thresholds=policy["thresholds"]
    )
```

Dùng `decision_band` do API trả về vì `fraud_probability` đã làm tròn và chỉ nên hiển thị như điểm rủi ro. Kiểm tra `in_fraud_scope` trước khi diễn giải điểm. Với các loại ngoài phạm vi, API trả về điểm 0 theo quy ước dữ liệu.

| Điểm minh họa | `decision_band` | Giao diện |
|---|---|---|
| 0,15 | `auto_approve` | Duyệt ngay |
| 0,45 | `manual_review` | Đưa vào hàng đợi |
| 0,80 | `auto_block` | Chặn giao dịch |

Điểm bằng ngưỡng review vào hàng đợi. Điểm bằng ngưỡng block bị chặn. Theo dõi tỷ lệ review và tỷ lệ chặn nhầm riêng cho từng loại giao dịch vì AP test của TRANSFER (0,07167) thấp hơn CASH_OUT (0,44506).

## Chạy lại khi cần

Để đọc báo cáo, chỉ cần mở notebook đã lưu kết quả. Để tạo lại model, cài thư viện và hoàn thành bước [tạo và làm sạch dữ liệu](../README.md#data-generation), sau đó chạy từ thư mục gốc.

```bash
python -m eval_code.experiment
python -m unittest eval_code.test_evaluation
```

Lệnh đầu huấn luyện lại 20 cấu hình và ghi lại kết quả cục bộ. [experiment.py](../eval_code/experiment.py) xử lý lấy mẫu và huấn luyện, [policy.py](../eval_code/policy.py) tính chi phí và tìm ngưỡng, [report.py](../eval_code/report.py) xuất bảng, biểu đồ và model. Nếu chưa có model hoặc dữ liệu lịch sử, bài kiểm thử tích hợp có thể bị bỏ qua.
