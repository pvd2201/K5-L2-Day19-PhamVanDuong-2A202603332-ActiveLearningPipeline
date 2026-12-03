# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và mọi vòng. Cấu hình: 50 epoch, imgsz 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh): `car` 82, `truck` 7, `pedestrian` 11 (tổng 100 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. Công cụ lấy lần lượt từng đoạn ghi nên 20 ảnh trải đều 7 đoạn của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh) và các ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: tập train đầu có nhiều bối cảnh (đường, ánh sáng, mật độ xe) hơn là chọn liền nhau trong một đoạn. Nhãn vòng 0: `car` 37, `truck` 5, `pedestrian` 2.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước riêng ngoài [guideline](docs/GUIDELINE.md). Xe tải dịch vụ có giá thang và thùng dụng cụ cao hơn cabin (d19_070) gán `truck` theo mục "Pickup hay truck?". **Lỗi nhãn test phát hiện sau khi chốt:** ở d19_049, chiếc SUV giữa ảnh bị gán nhầm thành `pedestrian` (box 152,145–188,180). Theo quy tắc, tôi giữ nguyên bộ test đã chốt và ghi lỗi này ở mục 4.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.666 | 0.806 | 0.790 | 0.798 | 0.899 | 0.426 | 0.674 |
| round0 | 20 | 0.768 | 0.921 | 0.820 | 0.868 | 0.935 | 0.774 | 0.594 |
| round1 | 35 | 0.813 | 0.882 | 0.820 | 0.850 | 0.938 | 0.848 | 0.654 |
| round2 | 50 | 0.839 | 0.860 | 0.860 | 0.860 | 0.962 | 0.857 | 0.696 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

mAP50 tăng đều qua các phase: 0,666 → 0,768 → 0,813 → 0,839 (+0,173 so với baseline). Phần tăng lớn nhất đến từ vòng 0 (+0,102), sau đó mỗi vòng active learning thêm 15 ảnh chỉ còn +0,045 và +0,026. Precision cao nhất ở round0 (0,921) rồi giảm dần (0,860 ở round2), trong khi recall tăng từ 0,820 lên 0,860: model sau cùng phát hiện được nhiều vật hơn nhưng cũng nhận nhầm nhiều hơn.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 29 / 26 / 1 / 10 / 11 | d19_086 (0,958; 10 box conf ≥ 0,05), d19_167 (0,938), d19_085 (0,929) · d19_086 là ảnh ngược nắng lúc chiều tối, bóng đổ dài trên mặt đường và nhiều xe nhỏ ở xa/đỗ sát nhau ven đường; model vòng 0 chỉ học từ 20 ảnh nên độ tin cậy với các xe tối, nhỏ này nằm quanh 0,5. |
| round2 | 15 / 15 | 17 / 23 / 1 / 8 / 5 | d19_192 (0,822; 9 box conf ≥ 0,05), d19_210 (0,763), d19_093 (0,748) · d19_192 có một người đứng ở góc phố (lớp `pedestrian` gần như chưa có trong tập train), một SUV lớn dễ lẫn `car`/`truck` và nhiều xe đỗ xa bên phải; các box này đều có độ tin cậy trung bình. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Round2 so với baseline: `car` 0,899 → 0,962 (+0,063), `truck` 0,426 → 0,857 (+0,431), `pedestrian` 0,674 → 0,696 (+0,022); mAP50 0,666 → 0,839. Baseline COCO bị nhận nhầm `truck` nhiều (FP 10, precision 0,33) vì định nghĩa "truck" của COCO rộng hơn guideline (gồm cả pickup); sau train còn FP 4. Ở round2: `car` TP 76 / FP 9 / FN 6, `truck` 5 / 4 / 2, `pedestrian` 5 / 1 / 6.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất vì model học lại ranh giới `car`/`truck` theo guideline (pickup → `car`). `pedestrian` kém nhất (recall 0,455) và còn **giảm** ở round0 (0,674 → 0,594, chỉ 2/11 người được phát hiện): tập train cả ba vòng chỉ có 8 box `pedestrian` (2 + 1 + 5) so với 138 `car`, nên đầu phát hiện bị kéo về phía xe. AP50 `pedestrian` chỉ hồi lại khi vòng 2 thêm 5 box người. Ngoài ra 1 trong 11 box `pedestrian` của test là nhãn sai (d19_049), nên trần recall thực tế của lớp này chỉ là 10/11.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) **Bỏ sót · d19_266:** nhóm 4 người đang xếp vali cạnh cốp xe mở, model round2 chỉ khớp 2/4 người (conf 0,72 và 0,39); hai người đứng sau, sát cốp xe (277,145–297,189 và 310,137–321,175) không có dự đoán nào, và chiếc hatchback mở cốp (251,127–319,187) bị sót. Giả thuyết: người đứng sát nhau, bị xe và hành lý che một phần, trong khi tập train gần như không có người. **Nhận nhầm · d19_070:** xe tải dịch vụ màu trắng có giá thang được dự đoán đồng thời `truck` (0,35) và `car` (0,30) trên cùng vật, cộng thêm một box `car` (0,35) chồng lên xe đỗ ở xa. Giả thuyết: xe này giống pickup ở phần cabin nên model phân vân giữa hai lớp, và NMS theo lớp không loại được box khác lớp. **Trường hợp đặc biệt · d19_049:** model dự đoán `car` (0,81) đúng với chiếc SUV, nhưng nhãn test là `pedestrian`, nên bị tính 1 FN `pedestrian` và 1 FP `car`; đây là lỗi nhãn của tôi, không phải lỗi model.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn). Model dồn ảnh vào những đoạn nó còn yếu: vòng 1 có 6/15 ảnh từ R07, vòng 2 tập trung ở R03, R08, R01. Ảnh model chọn thường đông vật và khó (ngược sáng, xe nhỏ ở xa, xe đỗ chồng nhau) với 3–10 box có độ tin cậy ≥ 0,05; trung bình 60 / 15 = 4 box `car` mỗi ảnh ở vòng 1 so với 37 / 20 ≈ 1,9 ở vòng 0. Vì vậy công sửa nhãn nhiều: vòng 1 chỉ 29/67 box gợi ý được giữ nguyên, 26 phải chỉnh, 11 phải xóa và 10 phải thêm.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ có 7 `truck` và 11 `pedestrian`, nên một box đúng/sai làm AP50 của hai lớp này đổi khoảng 0,1 (ví dụ chỉ riêng lỗi nhãn d19_049 đã chiếm 1/11 `pedestrian`). Ba đoạn R04–R06 của test không xuất hiện trong pool, nên kết quả đo khả năng tổng quát sang bối cảnh mới nhưng cũng có thể lệch so với các đoạn đã train. Các vòng chỉ chạy một seed, nên chênh lệch nhỏ như +0,026 ở vòng 2 chưa chắc vượt độ dao động ngẫu nhiên. Cuối cùng, so sánh không tách được hiệu ứng "chọn ảnh bất định" khỏi hiệu ứng "thêm dữ liệu" vì không có nhóm đối chứng chọn ngẫu nhiên 15 ảnh.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 (50 ảnh train) vì đã đủ các vòng bắt buộc theo rubric; model đã chọn sẵn ảnh cho vòng 3 (`selections/round3.txt`). Nếu có thêm hai giờ: (1) chạy vòng 3; (2) chạy một nhánh đối chứng chọn 15 ảnh ngẫu nhiên mỗi vòng để so với active learning; (3) chủ động bổ sung ảnh có người đi bộ vì đây là lớp yếu nhất; (4) chạy lại với vài seed để ước lượng độ dao động của mAP50.
