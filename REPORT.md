# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` pretrained trên COCO.
- **Số ảnh test và số box theo từng lớp:** `30` ảnh (thuộc 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh, trong đó có 3 ảnh không có vật thể là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`), gồm `69` box `car`, `15` box `truck` và `8` box `pedestrian` (tổng `92` box).
- **Cách em chọn 20 ảnh vòng 0 và lý do:** Em chạy `python tools/al.py init --seed 42` để lấy 20 ảnh trải đều qua toàn bộ 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và đảm bảo các ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách này giúp tập train ban đầu đa dạng bối cảnh ánh sáng và góc đường thay vì dồn vào một đoạn video ngắn. Em giữ nguyên danh sách gợi ý này, không thay đổi thêm.
- **Quy ước em tự thêm khi gán nhãn:** Không đặt thêm quy ước riêng; em bám theo tiêu chuẩn trong [docs/GUIDELINE.md](docs/GUIDELINE.md) và đánh dấu bỏ qua các ảnh trống nhưng vẫn duyệt đủ.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.999 | 0.939 | 1.000 | 0.968 | 0.996 | 1.000 | 1.000 |
| round0 | 20 | 0.838 | 0.835 | 0.772 | 0.802 | 0.939 | 0.699 | 0.876 |
| round1 | 35 | 0.877 | 0.827 | 0.880 | 0.853 | 0.934 | 0.761 | 0.935 |
| round2 | 50 | 0.911 | 0.828 | 0.891 | 0.859 | 0.965 | 0.809 | 0.959 |
| round3 | 65 | 0.889 | 0.842 | 0.924 | 0.881 | 0.968 | 0.754 | 0.944 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU `0.50`, còn **mAP50** là trung bình AP50 của 3 lớp trên bộ test. Ở `baseline`, `yolo26n.pt` pretrained COCO đạt rất cao (`mAP50 = 0.999`, `Recall = 1.000`, `Precision = 0.939`) vì bộ test chỉ có 30 ảnh với các đối tượng giao thông quen thuộc của COCO, nên các vòng fine-tune lại đầu phát hiện từ tập train nhỏ khó vượt được mốc `0.999` của baseline.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 0 / 0 / 0 / 1 | `d19_051.jpg` (độ bất định `0.8824`): ở mép trái ảnh có một xe trắng bị gợi ý đồng thời 2 box chồng nhau là `car` và `truck`, em xóa box `truck` thừa và giữ lại `car`. |
| round2 | 15 / 15 | 48 / 0 / 0 / 0 / 6 | `d19_129.jpg` (độ bất định `0.7495`): chiếc xe tối màu nằm ngang bị gợi ý 2 box chồng lên nhau (`car` và `truck`), em giữ `car` và xóa `truck`. Ngoài ra ở `d19_061.jpg` và `d19_127.jpg`, model gợi ý nhầm phần nắp capo của xe ghi hình thành `car` nên em xóa 4 box này. |
| round3 | 15 / 15 | 27 / 0 / 0 / 0 / 2 | `d19_095.jpg` (`0.4321`) và `d19_146.jpg` (`0.3627`): ở `d19_095.jpg` model nhận nhầm biển báo thi công màu cam ven đường thành `pedestrian`, còn ở `d19_146.jpg` tiếp tục nhận nhầm nắp capo sát đáy ảnh thành `car`; em xóa cả 2 box sai này. Ảnh có độ bất định cao nhất được chọn ở vòng 3 là `d19_133.jpg` (`0.6555`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** `baseline` đạt `mAP50 = 0.999` (`car` `0.996`, `truck` `1.000`, `pedestrian` `1.000`). Khi bắt đầu fine-tune lại đầu phát hiện ở `round0` chỉ với 20 ảnh (`39` box: `31` `car`, `4` `truck`, `4` `pedestrian`), `mAP50` giảm xuống `0.838` (`Recall = 0.772`). Qua 3 vòng active learning (`round0` đến `round3`), `Recall` tăng liên tục từ `0.772` lên `0.880`, `0.891` và đạt `0.924`; `F1` cũng tăng đều từ `0.802` lên `0.881`. `mAP50` cải thiện rõ ở `round1` (`0.877`) và đạt đỉnh ở `round2` (`0.911`) trước khi giảm nhẹ xuống `0.889` ở `round3`.
- **Lớp cải thiện nhiều nhất, lớp kém nhất và vì sao:** Tính từ `round0` đến `round2`, `truck` là lớp tăng mạnh nhất (`+0.110` AP50, từ `0.699` lên `0.809`), nhưng sang `round3` lại giảm về `0.754` và vẫn là lớp kém nhất trong 3 lớp (tính chung từ `round0` đến `round3`, `pedestrian` tăng `+0.068` lên `0.944`, `truck` tăng `+0.055` lên `0.754`, `car` tăng `+0.029` lên `0.968`). Lý do chính là mất cân bằng số mẫu: trong tổng số `176` box train qua 4 vòng, `car` chiếm `150` box trong khi `truck` chỉ có `15` box (`4 + 7 + 2 + 2`) và `pedestrian` có `11` box (`4 + 3 + 2 + 2`). Khi sang `round2` và `round3` chỉ có thêm rất ít mẫu `truck`, model dễ phân vân giữa `truck` và xe SUV/pickup cỡ lớn.
- **Lỗi theo ID ảnh (ở vòng cuối `round3`):**
  - **Ví dụ nhận nhầm (FP):** Ở `d19_145.jpg`, model dự đoán thêm một box `car` (`conf = 0.661` tại `[161.5, 152.8, 185.2, 169.3]`) cho chiếc xe chạy ngược chiều ở làn đối diện; do nhãn test của ảnh này không đánh box đó nên hệ thống tính là 1 FP. Ngoài ra ở `d19_084.jpg` (`conf = 0.274`) và `d19_115.jpg` (`conf = 0.313`), model vẫn dự đoán nhầm phần nắp capo xe ghi hình ở đáy ảnh (`y ≈ 271..300`) thành `car`, nhiều khả năng vì một số ảnh train ở `round0`–`round2` (`d19_165.jpg`, `d19_088.jpg`, `d19_125.jpg`, `d19_140.jpg`, `d19_157.jpg`, `d19_142.jpg`) vẫn còn sót box nắp capo gán nhãn `car`.
  - **Ví dụ bỏ sót (FN):** Ở `d19_272.jpg`, model bỏ sót một xe `car` ở xa trong dãy xe đông (`[228.7, 151.8, 240.3, 168.1]`), giả thuyết do chiều cao box chỉ khoảng `16.3 px` (sát ngưỡng tối thiểu `16 px`) và bị xe phía trước che một phần. Với `truck`, 4 trường hợp FN (`d19_024.jpg`, `d19_049.jpg`, `d19_280.jpg`) thực chất model đều bắt được vật thể nhưng phân loại nhầm sang `car`. Với `pedestrian`, ở `d19_266.jpg` model có dự đoán người đứng bên phải (`[308.5, 137.5, 322.9, 187.0]`, `conf = 0.366`), nhưng box kéo dài xuống phần chân và hành lý nên IoU với nhãn test (`[310.6, 138.0, 323.5, 167.3]`) chỉ đạt `0.492 < 0.50`, bị tính đồng thời 1 FP và 1 FN.
- **Ảnh model chọn khác gì so với ảnh em tự chọn ở vòng 0:** Danh sách vòng 0 trải đều qua cả 7 đoạn ghi nên có `6/20` ảnh trống không có vật thể (`39` box, trung bình `1.95` box/ảnh). Ngược lại, ảnh model chọn theo độ bất định tập trung vào các cảnh đông xe, ngược sáng hoặc dễ nhầm lớp: `round1` không có ảnh trống nào và chứa tới `62` box (trung bình `4.13` box/ảnh, trong đó `7/15` ảnh dồn vào đoạn `R07` nhiều xe tải), `round2` có `48` box với nhiều hàng xe nối đuôi nhau, còn sang `round3` khi phần lớn ảnh khó đã được lấy ra ở 2 vòng trước thì độ bất định giảm rõ (`0.296–0.656` so với `0.708–0.942` ở `round1`) và số box còn `27` box.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh:** Bộ test chỉ lấy từ 3 đoạn ghi (`R04`, `R05`, `R06`) với số lượng `truck` (`15` box) và `pedestrian` (`8` box) rất ít, nên chỉ cần lệch 1–2 box (như trường hợp IoU `0.492` ở `d19_266.jpg` hoặc nhầm `car`/`truck` ở `d19_049.jpg`) là AP50 và mAP50 dao động đáng kể. Do đó, các chỉ số trên test phù hợp để so sánh xu hướng giữa các vòng hơn là đánh giá tổng quát ngoài thực tế.
- **Điểm dừng và hướng làm tiếp:** Em dừng ở `round3` (vòng cuối cùng của quy trình). Nếu có thêm 2 giờ, em sẽ rà lại toàn bộ tập train `round0`–`round2` để xóa triệt để các box nắp capo xe ghi hình còn sót, vẽ bổ sung các xe lớn bị sót như ở `d19_238.jpg` (`round1`) hay `d19_008.jpg` (`round2`), chuẩn hóa lại các ca ranh giới `car`/`truck` rồi train lại từ `round0` để xem hiệu quả thực sự của active learning khi dữ liệu sạch hơn.
