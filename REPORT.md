# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng; cấu hình 50 epoch, imgsz 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn ghi R04, R05, R06): `car` 69, `truck` 11, `pedestrian` 8. Mã SHA-256 nhãn test: `8651308bfada7df8c8d7ed52054c8b7984a274f024d8f16dd68823cf1c4d88bc`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. 20 ảnh phủ đủ 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 2 ảnh), hai ảnh gần nhau nhất trong cùng đoạn cách 3,25 s (R07: 36,75 s và 40,0 s). Chọn trải đều theo đoạn ghi để tập train đầu có nhiều bối cảnh (ngược sáng, bóng râm, ngã tư, đường phố). Nhãn vòng 0: `car` 32, `truck` 6, `pedestrian` 4.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Pickup có thùng hoặc hộp dụng cụ chuyên dụng lắp thêm sau cabin được gán `truck`, pickup thùng thấp chuẩn gán `car` (theo guideline). Áp dụng ở d19_097 (vòng 1): giữ box `truck`, xóa box `car` trùng do model gợi ý. Các trường hợp khác gán theo đúng bảng trong guideline, không thêm quy ước riêng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.787 | 0.735 | 0.818 | 0.774 | 0.816 | 0.588 | 0.958 |
| round0 | 20 | 0.707 | 0.720 | 0.818 | 0.766 | 0.865 | 0.474 | 0.781 |
| round1 | 35 | 0.775 | 0.706 | 0.818 | 0.758 | 0.866 | 0.528 | 0.931 |
| round2 | 50 | 0.718 | 0.682 | 0.830 | 0.749 | 0.859 | 0.438 | 0.858 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 / 1 / 1 / 12 / 9 | d19_097 (uncertainty 0,895): pre-label có hai box `car` và `truck` gần trùng (IoU 0,96) trên cùng một xe pickup |
| round2 | 15 / 15 | 32 / 1 / 2 / 3 / 10 | d19_124 (uncertainty 0,943): pre-label có hai box `truck` và `car` gần trùng trên cùng một xe (x 280–336) |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh train) có mAP50 0,718, thấp hơn baseline 0,787. Theo lớp: `car` tăng từ 0,816 lên 0,859 (TP 58 → 63, FN 11 → 6, FP 17 → 19); `truck` giảm từ 0,588 xuống 0,438 (TP giữ 7, FP 8 → 14); `pedestrian` giảm từ 0,958 xuống 0,858, và ở ngưỡng 0,25 chỉ còn bắt được 3/8 người (baseline 7/8). mAP không tăng đều theo vòng: 0,707 → 0,775 → 0,718.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `car` cải thiện nhiều nhất (+0,043 AP50, recall 0,84 → 0,91) vì đây là lớp áp đảo trong tập train (32 + 64 + 31 = 127 box). `truck` kém nhất (AP50 0,438, precision chỉ khoảng 0,33): tập train có 25 box `truck` và ranh giới `car`/`truck` (pickup, SUV vuông, van) khó, nên model gán `truck` cho nhiều xe con. `pedestrian` tụt so với COCO do cả 3 vòng chỉ có 6 box người (4 / 2 / 0); với `freeze=23` chỉ head được train lại nên model mất dần phần COCO vốn đã tốt ở lớp này.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* d19_266 có 4 `pedestrian` (cao 31–49 px) đứng cạnh cốp xe đang mở và vali, model round2 không dự đoán người nào; thay vào đó có box `truck` 0,53 ôm cả xe lẫn nhóm người. Giả thuyết: tập train gần như không có người (6 box, round2 không có), và người bị xe, vali che một phần nên bị gộp vào box xe.
  - *Nhận nhầm:* d19_049 có một SUV trắng (nhãn test `car`), model dự đoán `truck` 0,66 với box gần khớp (IoU 0,92). Giả thuyết: đuôi SUV vuông, cao giống thùng xe tải nhìn từ phía sau, cộng với việc tập train ít mẫu `truck` nên ranh giới hai lớp chưa rõ. Lỗi ngược lại cũng có ở d19_253 (xe tải dự đoán thành `car` 0,91).
  - *FP do nhãn test:* ở d19_170 model dự đoán 2 xe đỗ sát mép trái (conf 0,76 và 0,73) không có box test; xem lại ảnh thì đây là xe thật bị sót khi gán test. Một phần FP `car` vì vậy là lỗi nhãn test chứ không phải lỗi model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 chọn ngẫu nhiên có trải đều 7 đoạn ghi. Ảnh model chọn tập trung vào ít đoạn hơn (round2 chỉ từ R01, R03, R07, R08, không có R02, R09, R10) và nhiều xe trên mỗi ảnh hơn (round1 trung bình 5,2 box/ảnh so với 2,1 ở vòng 0). Ảnh bất định nhất là ảnh có xe ở ranh giới `car`/`truck` (d19_097, d19_124 đều có hai box `car` và `truck` chồng lên cùng một xe). Ngược lại, model gần như không chọn ảnh có người: round1 có 2 box `pedestrian`, round2 có 0. Uncertainty sampling ưu tiên lớp model đang phân vân, không tự bù cho lớp ít dữ liệu.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 11 `truck` và 8 `pedestrian` từ 3 đoạn ghi (R04–R06), nên một box đúng hay sai làm AP50 lớp đó thay đổi vài điểm phần trăm; chênh lệch 0,07 mAP giữa các vòng chưa đủ để kết luận vòng nào tốt hơn. Ảnh trong cùng đoạn ghi lại gần giống nhau nên số mẫu độc lập còn ít hơn 30. Nhãn test cũng có sai sót (ví dụ d19_170 sót 2 xe) làm FP bị đếm cao hơn thực tế, nhưng test đã chốt nên tôi giữ nguyên. Ngoài ra AP50 tính cả dự đoán dưới 0,25 nên `pedestrian` có AP50 0,858 dù recall ở ngưỡng 0,25 chỉ 3/8.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 vì đã đủ yêu cầu của rubric (vòng 3 tự chọn, không cộng điểm) và để dành thời gian phân tích; model đã chọn sẵn 15 ảnh cho round3. Nếu có thêm hai giờ: (1) làm round3 và bổ sung chủ động ảnh có người đi bộ vào tập train để bù lớp thiếu dữ liệu; (2) thử bỏ hoặc giảm `freeze` trong một thí nghiệm riêng để xem model có giữ được `pedestrian` từ COCO không; (3) đo lại trên bộ test lớn hơn, nhiều đoạn ghi hơn để so sánh các vòng đáng tin hơn.
