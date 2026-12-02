# Báo cáo Day 18

Mã số: 2A202603026 (Nguyễn Khánh Trình)
Link fork GitHub: https://github.com/khanhtrinhkt2014/K5-L2-Lab-Day18-NguyenKhanhTrinh-2A202603026-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4 (rà nhãn trên máy cá nhân bằng Chrome)

## 1. Dữ liệu và rà nhãn

Kết quả lệnh `labels`:

| Tập | car | person | Giữ | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 89 | 25 | 108 | 2 | 4 | 33 |
| real_train (30 ảnh) | 129 | 14 | 138 | 1 | 4 | 38 |

Lỗi phổ biến nhất của YOLO26x là gán nắp capo xe mình ở đáy khung hình thành `car` (box rộng khoảng 260×30 px): gặp ở `r019`, `r030` của tập test và ở khoảng 25/30 ảnh train như `r047`, `r050`, `r053`, `r062`. Tôi xóa toàn bộ các box này. Ở `r031`, model gán biển báo xanh bên phải thành `car` và người đang đạp xe đạp thành `person`; cả hai đều bị xóa theo quy tắc. Model cũng bỏ sót vật: tôi thêm 2 người đứng ở vỉa hè bên phải trong `r027`, 3 người đi bộ trong `r058` và một xe tải thùng trắng đỗ bên trái trong `r053` (xe tải tính là `car`).

Trường hợp khó quyết định là các xe rất xa, cỡ 14–16 px và bị che một phần, ví dụ trong `r020`, `r024` và `r032`. Chúng chỉ lớn hơn ngưỡng 12×12 px một chút và khó nhận ra là ô tô hay chỉ là mảng tối. Sau khi xem lại, tôi quyết định không gán, vì nếu gán sai thì vừa phạt model khi bỏ sót vừa khó đánh giá công bằng. Cách chọn này làm tập test thiên về vật thể vừa và lớn.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 60.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.5 | 65.0 | 28.0 | 82.8 |
| synth_only | 35.0 | 45.0 | 24.9 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95,5 AP50 trên ảnh mô phỏng nhưng chỉ 35,0 trên ảnh thật, nên gap là 60,5 điểm. Recall trên ảnh thật chỉ 28,9 trong khi precision vẫn 78,6: model ít báo nhầm nhưng bỏ sót rất nhiều. Trong `results/synth_only_misses.jpg`, ảnh `r028` (bãi đỗ xe) có gần như mọi xe đỗ nhỏ phía xa và người đứng giữa các xe đều bị khung đỏ; ở `r020` các xe nhỏ ở cuối đường cũng bị bỏ sót, chỉ vài xe lớn ở gần được tìm thấy. Khác biệt chính giữa hai miền: ảnh CARLA thường chỉ có một xe lớn (hay là xe buýt) và một người ở gần camera, một nửa là cảnh đêm, mưa hoặc sương; còn ảnh thật là ban ngày, đông xe con nhỏ ở xa, có lóa nắng và luôn thấy nắp capo. Vì vậy model synth_only chưa từng học vật thể nhỏ, dày đặc như ảnh thật.

## 3. Quá trình thử nghiệm

| Lượt | Giả thuyết và thay đổi so với lượt trước | AP50 thật | person | Quyết định |
|---|---|---:|---:|---|
| thu1 | Thêm 200 ảnh synth ngẫu nhiên vào 30 ảnh thật | 52.7 | 36.3 | Có ích, thử ít synth hơn |
| thu2 | Giảm còn 100 ảnh synth | 55.0 | 40.6 | Tốt nhất, làm gốc cho các lượt sau |
| thu3 | thu2 + `fliplr: 0.5` (đơn giản) | 47.6 | 27.3 | Giảm, cần đo nhiễu |
| thu4 | thu3 + 100 bản sao synth đổi phong cách FDA (nâng cao) | 48.9 | 31.7 | Không vượt thu2 |
| thu2b | Đúng cấu hình thu2, seed 1 | 49.5 | 30.5 | Đo dao động: khoảng 5,5 điểm |
| thu5 | thu2 nhưng chỉ lấy synth ban ngày (`night: 0`, chọn 100 trong 224 ảnh) | 52.0 | 36.4 | Không hơn thu2 |
| thu6 | thu2 + dán 1–3 xe và 0–2 người từ simulator vào 30 ảnh thật (nâng cao) | 52.2 | 37.8 | Precision giảm, không chọn |

thu1 kiểm tra giả thuyết rằng synthetic bổ sung người và xe ở nhiều tư thế mà 30 ảnh thật không có. AP50 tăng từ 46,5 lên 52,7, chủ yếu ở lớp `person` (28,0 lên 36,3), nên tôi giữ hướng trộn. thu2 giảm synthetic còn 100 ảnh với giả thuyết rằng 200 ảnh làm ảnh thật chỉ chiếm 13% dữ liệu; kết quả 55,0 và recall 59,6 xác nhận ít synthetic hơn thì tốt hơn ở bộ này. Hai lượt này dùng cùng 400 bước nhưng thu2 được 24 epoch.

thu3 chỉ thêm lật ngang. Trong `results/thu3_batch.jpg`, ảnh synthetic bị lật (chữ "CARLA" trên xe buýt bị ngược) nhưng box vẫn ôm đúng người và xe, nên lỗi không nằm ở nhãn. Tuy vậy AP50 giảm 7,4 điểm. Để biết mức giảm này có thật hay không, tôi chạy lại đúng cấu hình thu2 với seed 1 (thu2b) và được 49,5, tức cùng cấu hình mà lệch 5,5 điểm. Vì vậy phần lớn mức giảm của thu3 nằm trong vùng nhiễu.

thu4 dùng FDA để kéo màu ảnh synthetic về gần ảnh thật. `results/thu4_augmented.jpg` cho thấy vật thể và box vẫn đúng chỗ, nhưng ảnh bị loang những mảng tím và chói rất không tự nhiên, nhất là ở cảnh đêm có sương. Thêm 100 bản sao cũng làm lượt này chỉ được 14 epoch thay vì 24, nên so với thu3 có hai yếu tố cùng đổi. thu5 lọc synthetic chỉ còn cảnh ban ngày cho giống tập test, nhưng đạt 52,0, không hơn thu2. thu6 dán xe và người nhỏ vào ảnh thật để nhắm đúng lỗi bỏ sót vật xa. Trong `results/thu6_augmented.jpg`, người dán vào vỉa hè trông khá hợp lý, nhưng có xe bị dán lơ lửng giữa làn đường với kích thước và ánh sáng sai. Precision tụt từ 76,4 xuống 63,5 vì model báo nhầm nhiều hơn, nên tôi không chọn lượt này.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.5 | 65.0 | 28.0 | 55.3 | 70.8 | 82.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.0 | 45.0 | 24.9 | 28.9 | 78.6 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.0 | 69.3 | 40.6 | 59.6 | 76.4 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.7 | 69.1 | 36.3 | 55.3 | 72.4 | 99.8 |
| thu6 | 30+100+30 | 400 | 480 | 10 | 52.2 | 66.6 | 37.8 | 57.9 | 63.5 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 52.0 | 67.5 | 36.4 | 57.0 | 73.9 | 99.3 |
| thu2b | 30+100+0 | 400 | 480 | 10 | 49.5 | 68.6 | 30.5 | 58.8 | 68.4 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 48.9 | 66.1 | 31.7 | 53.5 | 70.1 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 47.6 | 68.0 | 27.3 | 53.5 | 68.5 | 99.5 |

Cấu hình đã chọn: **thu2** (30 ảnh thật + 100 ảnh synthetic ngẫu nhiên, không augmentation, 400 bước, imgsz 480, freeze 10). AP50 trên 24 ảnh thật là 55,0, hơn `real_only` 8,5 điểm; lớp `person` tăng 12,6 điểm và lớp `car` tăng 4,3 điểm. Kết luận đáng tin nhất là trộn một lượng vừa phải ảnh synthetic giúp model trên ảnh thật, nhất là lớp `person` vốn rất ít trong 30 ảnh train (chỉ 14 người). Mọi lượt có trộn synthetic đều vượt `real_only`, kể cả lượt lặp với seed khác (49,5).

Giới hạn của bằng chứng: tôi chọn cấu hình theo chính 24 ảnh thật dùng để so, nên con số 55,0 có thể lạc quan hơn kết quả trên ảnh mới. Tập này chỉ có 114 vật, trong đó 25 người, nên vài vật bị bỏ sót đã làm lệch AP50 lớp `person` nhiều điểm. Cùng cấu hình thu2 nhưng đổi seed đã lệch 5,5 điểm (55,0 so với 49,5), lớn hơn khoảng cách giữa thu2 với thu1, thu5 và thu6. Vì vậy tôi không thể khẳng định thu2 thực sự tốt hơn ba lượt đó, mà chỉ chắc rằng trộn synthetic tốt hơn không trộn. Mỗi lượt chỉ chạy một seed; muốn kết luận chắc hơn cần chạy 3–5 seed cho mỗi cấu hình, lấy trung bình và đánh giá trên một tập thật riêng chưa dùng để chọn.
