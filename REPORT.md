# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained trên COCO.
- **Bộ test:** 30 ảnh; 69 box `car`, 15 `truck`, 8 `pedestrian`.
- **Chọn ảnh vòng 0:** dùng `python tools/al.py init --seed 42`; công cụ chọn 20 ảnh trải đều qua các đoạn ghi. Không có thay đổi danh sách sau khi chọn.
- **Quy ước thêm:** không có quy ước riêng nào được ghi nhận; áp dụng [docs/GUIDELINE.md](docs/GUIDELINE.md).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.999 | 0.939 | 1.000 | 0.968 | 0.996 | 1.000 | 1.000 |
| round0 | 20 | 0.838 | 0.835 | 0.772 | 0.802 | 0.939 | 0.699 | 0.876 |
| round1 | 35 | 0.877 | 0.827 | 0.880 | 0.853 | 0.934 | 0.761 | 0.935 |
| round2 | 50 | 0.911 | 0.828 | 0.891 | 0.859 | 0.965 | 0.809 | 0.959 |
| round3 | 65 | 0.889 | 0.842 | 0.924 | 0.881 | 0.968 | 0.754 | 0.944 |

**Giới hạn đánh giá:** các box test ban đầu được YOLO26n gợi ý rồi người học rà và duyệt. Vì cùng model khởi tạo đã tham gia tạo nhãn test, các chỉ số trên không phải phép đo độc lập và có thể đánh giá quá lạc quan mức độ khớp với dữ liệu test.

## 3. Từng vòng active learning

| Vòng | Ảnh đã duyệt / ảnh chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Ví dụ model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 0 / 0 / 0 / 1 | `d19_051.jpg`: hai box gần trùng cho cùng xe, model gợi ý cả `car` và `truck`; giữ một box `car`. |
| round2 | 15 / 15 | 48 / 0 / 0 / 0 / 6 | `d19_129.jpg`: hai box gần trùng cho cùng xe, gợi ý `car` và `truck`; giữ `car` theo quyết định người học. |
| round3 | 15 / 15 | 27 / 0 / 0 / 0 / 2 | Hai gợi ý bị xóa khi review; không ghi lại ID hoặc lý do cụ thể. |

## 4. Phân tích

- **So sánh AP50:** mAP50 đo được tăng từ 0.838 ở round0 lên 0.911 ở round2. Từ round0 đến round2, AP50 tăng 0.026 cho `car`, 0.110 cho `truck` và 0.083 cho `pedestrian`. `truck` có mức tăng đo được lớn nhất nhưng AP50 cuối cùng thấp nhất (0.809). Do test được gán nhãn có hỗ trợ từ cùng YOLO26n, không thể kết luận chắc chắn mức tăng này phản ánh cải thiện tổng quát.
- Ở round3, mAP50 đo được là 0.889. So với round2, AP50 tăng 0.003 cho `car`, giảm 0.055 cho `truck` và giảm 0.015 cho `pedestrian`; các chênh lệch này cũng bị giới hạn bởi test có hỗ trợ model.
- **Ví dụ lỗi round2:** `d19_024.jpg` có dự đoán `car` không khớp box test ở IoU 0.50; `d19_084.jpg` có box `car` test không được dự đoán khớp ở ngưỡng đó. Xem tọa độ trong `results/round2/test_predictions.csv`; nguyên nhân cụ thể chưa được xác định.
- **Cách chọn ảnh:** round0 dùng seed 42 để trải đều ảnh qua các đoạn ghi; round1–round3 do model chọn theo độ bất định. Không có danh sách thủ công riêng để so sánh trực tiếp với các vòng active learning.

## 5. Giới hạn và bước tiếp theo

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi; thêm vào đó, nhãn test có hỗ trợ model, nên không dùng các chỉ số này như đánh giá độc lập.
- Đã hoàn tất round3. Nếu có thêm thời gian, kiểm tra các false positive/false negative còn lại, ưu tiên lớp `truck`, và tiếp tục mở rộng dữ liệu gán nhãn.
