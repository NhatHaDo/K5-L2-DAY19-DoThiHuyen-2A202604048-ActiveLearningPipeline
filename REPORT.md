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
| round3 | 65 | 0.768 | 0.729 | 0.886 | 0.800 | 0.871 | 0.518 | 0.914 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 / 1 / 1 / 12 / 9 | d19_097 (uncertainty 0,895): pre-label có hai box `car` và `truck` gần trùng (IoU 0,96) trên cùng một xe pickup |
| round2 | 15 / 15 | 32 / 1 / 2 / 3 / 10 | d19_124 (uncertainty 0,943): pre-label có hai box `truck` và `car` gần trùng trên cùng một xe (x 280–336) |
| round3 | 15 / 15 | 23 / 0 / 1 / 4 / 3 | d19_202 (uncertainty 0,659): hai xe nhỏ ở xa (rộng 16–23 px) có độ tin cậy gần 0,5; d19_077 cũng có hai box `car` và `truck` trùng trên một SUV (tôi giữ `car`) |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round3, 65 ảnh train) có mAP50 0,768, vẫn thấp hơn baseline 0,787 nhưng recall cao hơn (0,886 so với 0,818) và F1 cao hơn (0,800 so với 0,774). Theo lớp: `car` tăng từ 0,816 lên 0,871 (TP 58 → 65, FN 11 → 4); `truck` giảm từ 0,588 xuống 0,518 (TP giữ 7, FP 8 → 9); `pedestrian` giảm nhẹ từ 0,958 xuống 0,914 (bắt được 6/8 người ở ngưỡng 0,25, baseline 7/8). mAP không tăng đều theo vòng: 0,707 → 0,775 → 0,718 → 0,768.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `car` cải thiện nhiều nhất (+0,055 AP50, recall 0,84 → 0,94) vì đây là lớp áp đảo trong tập train (32 + 64 + 31 + 24 = 151 box). `truck` kém nhất (AP50 0,518, precision 0,44): tập train chỉ có 26 box `truck` và ranh giới `car`/`truck` (pickup, SUV vuông, van) khó; chính pre-label nhiều lần đặt cả hai lớp lên cùng một xe (d19_097, d19_124, d19_077). `pedestrian` biến động mạnh nhất theo số box người trong tập train: round2 (6 box, round2 thêm 0) chỉ bắt được 3/8 người, round3 thêm 3 box người thì lên 6/8. Với `freeze=23` chỉ head được train lại, nên vài box người đã đổi rõ kết quả của lớp này.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* d19_266 có 4 `pedestrian` đứng cạnh cốp xe đang mở và vali. Round2 không bắt được người nào; round3 bắt được 2, vẫn sót 2 người (cao 46 px và 31 px) đứng sát xe, và có box `truck` 0,61 ôm cả xe lẫn nhóm người. Giả thuyết: người bị xe và vali che một phần nên bị gộp vào box xe; tập train vẫn rất ít người (9 box qua 4 vòng).
  - *Nhận nhầm:* d19_253 có một xe tải (nhãn test `truck`), model round3 dự đoán `car` 0,92 với box gần khớp (IoU 0,93); d19_220 cũng có xe tải nhỏ bị dự đoán `car` 0,91. Giả thuyết: xe tải cỡ nhỏ nhìn từ phía sau giống SUV/van, trong khi `truck` chỉ chiếm khoảng 1/7 số box train. Ngược lại, d19_049 (SUV bị dự đoán `truck` 0,66 ở round2) đã được sửa ở round3 (`car` 0,63).
  - *FP do nhãn test:* ở d19_170 model dự đoán 2 xe đỗ sát mép trái (conf 0,77 và 0,75) không có box test; xem lại ảnh thì đây là xe thật bị sót khi gán test. Một phần FP `car` vì vậy là lỗi nhãn test chứ không phải lỗi model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 chọn ngẫu nhiên có trải đều 7 đoạn ghi. Ở round1 và round2, ảnh model chọn tập trung vào ít đoạn hơn (round2 chỉ từ R01, R03, R07, R08) và nhiều xe trên mỗi ảnh hơn (round1 trung bình 5,2 box/ảnh so với 2,1 ở vòng 0); ảnh bất định nhất là xe ở ranh giới `car`/`truck` và gần như không có người (round1 có 2 box `pedestrian`, round2 có 0). Đến round3, độ bất định cao nhất giảm từ 0,943 xuống 0,659, ảnh được chọn trải lại đủ 7 đoạn ghi, ít vật hơn (1,9 box/ảnh) và chủ yếu là xe nhỏ ở xa. Uncertainty sampling ưu tiên chỗ model đang phân vân, không tự bù cho lớp ít dữ liệu như `pedestrian`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 11 `truck` và 8 `pedestrian` từ 3 đoạn ghi (R04–R06), nên một box đúng hay sai làm AP50 lớp đó thay đổi vài điểm phần trăm; chênh lệch 0,05–0,07 mAP giữa các vòng chưa đủ để kết luận vòng nào tốt hơn. Ảnh trong cùng đoạn ghi lại gần giống nhau nên số mẫu độc lập còn ít hơn 30. Nhãn test cũng có sai sót (ví dụ d19_170 sót 2 xe) làm FP bị đếm cao hơn thực tế, nhưng test đã chốt nên tôi giữ nguyên. Ngoài ra AP50 tính cả dự đoán dưới 0,25: ở round2 `pedestrian` có AP50 0,858 dù chỉ bắt được 3/8 người ở ngưỡng 0,25.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round3 vì đây là vòng cuối công cụ hỗ trợ (`ROUNDS` kết thúc ở round3, notebook không sinh danh sách cho vòng sau). `models/final.pt` lấy từ round3. Nếu có thêm hai giờ: (1) chủ động bổ sung ảnh có người đi bộ và xe tải vào tập train để bù hai lớp thiếu dữ liệu, thay vì chỉ dựa vào uncertainty; (2) thử bỏ hoặc giảm `freeze` trong một thí nghiệm riêng để xem model có giữ được `pedestrian` từ COCO không; (3) sửa quy trình gán test (rà kỹ xe đỗ ở mép ảnh) và đo trên bộ test lớn hơn, nhiều đoạn ghi hơn để so sánh các vòng đáng tin hơn.
