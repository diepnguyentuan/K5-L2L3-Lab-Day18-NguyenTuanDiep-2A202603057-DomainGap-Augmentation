# Báo cáo Day 18

Mã số: 2A202603057
Link fork GitHub: https://github.com/diepnguyentuan/K5-L2L3-Lab-Day18-NguyenTuanDiep-2A202603057-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows, Python 3.12, GPU NVIDIA GeForce GTX 1660 SUPER 6GB, CUDA 12.6)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà soát từng ảnh thật trên cả hai tập `test_real` (24 ảnh) và `real_train` (30 ảnh) theo đúng quy tắc nhãn (`car`, `person`, loại bỏ xe buýt, người đi xe đạp/xe máy, vật nhỏ hơn 12x12 pixel và chỉnh khung sát phần nhìn thấy), lệnh `python scripts/lab.py labels` cho kết quả:

- Tập so cấu hình `test_real` (`results/test_labels.xml`): **100 car, 24 person** — so với nhãn gán sẵn YOLO26x: **giữ nguyên 112, chỉnh 8, thêm 4, xóa 23**.
- Tập huấn luyện `real_train` (`results/train_labels.xml`): **137 car, 14 person** — so với nhãn gán sẵn YOLO26x: **giữ nguyên 145, chỉnh 1, thêm 5, xóa 31**.

Các lỗi hệ thống phổ biến của nhãn gán sẵn được phát hiện và xử lý gồm:

1. **Gán người đang đi xe đạp thành `person`**: xuất hiện tới 9 trường hợp trong tập `test_real` (`r011.jpg` có 2 người đạp xe vàng, `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`). Tất cả đã được xóa đúng quy tắc.
2. **Gán nhầm mui xe gắn camera hành trình ở đáy khung hình thành `car`**: model gán hàng loạt box dải ngang ở vùng `y = 266..300`, gồm 2 box trong tập test (`r019.jpg`, `r030.jpg`) và 27 box trên 16 ảnh tập train (`r045.jpg`, `r047.jpg`, `r049.jpg`, `r050.jpg`, `r053.jpg`, `r054.jpg`, `r056.jpg`, `r058.jpg`, `r060.jpg`, `r061.jpg`, `r062.jpg`, `r064.jpg`, `r066.jpg`, `r067.jpg`, `r068.jpg`, `r069.jpg`). Nếu không xóa, model sẽ học nhận nhầm đáy khung hình là xe.
3. **Gán nhầm vật thể nền không phải xe/người và box trùng lặp**: biển hiệu mái xanh ở `r031.jpg` bị gán nhầm `car`, cọc biển báo ven đường ở `r030.jpg` bị gán `car`, vật trang trí trên tường nhà ở `r014.jpg` bị gán `person`; nhiều xe bị gắn hai box chồng lên nhau như `r028.jpg`, `r029.jpg`, `r032.jpg`, `r058.jpg`.
4. **Bỏ sót hoặc cắt cụt đầu người đi bộ do ô che mờ mặt (privacy blur) và vật kích thước nhỏ**: đã bổ sung người đi bộ bị bỏ sót ở `r011.jpg`, `r015.jpg` và 3 người đi bộ qua đường ở `r058.jpg`, đồng thời mở rộng phần trên box để ôm trọn phần đầu bị làm mờ ở `r024.jpg` (2 người), `r025.jpg` và `r058.jpg`.

**Trường hợp khó quyết định:** Ở góc phải ảnh `r021.jpg` (vùng bóng tối sâu cạnh cột đèn, `x = 373..393`), có bóng dáng giống người đứng rất khó nhìn ở độ sáng thường; chỉ khi phóng to và soi kỹ khung xe đạp cùng hai bánh mới xác nhận đây là người đang đạp xe nên quyết định không gán `person`. Tương tự, ở `r028.jpg` và `r077.jpg`, nhiều xe đỗ/chạy chồng lớp che nhau nên phải thu gọn box đúng phần thân xe nhìn thấy thay vì kéo trùm sang xe phía trước.

Một nhận xét quan trọng sau khi rà nhãn là tập `real_train` mất cân bằng lớp rất mạnh: **137 `car` nhưng chỉ có 14 `person`** (tỉ lệ gần 10:1), trong khi `test_real` có 24 `person` và AP50 tính trung bình đều hai lớp. Đây là nút cổ chai lớn nhất định hướng chiến lược trộn dữ liệu và augmentation ở các bước sau.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.3 | 65.9 | 42.7 | 87.2 |
| synth_only | 35.2 | 50.2 | 20.3 | 99.8 |

Kết quả hai baseline cho thấy sự chênh lệch miền (domain gap) rất lớn: mô hình `synth_only` train trên 448 ảnh CARLA đạt gần như tuyệt đối trên ảnh mô phỏng (`AP50 synth = 99.8`) nhưng tụt xuống chỉ còn `35.2` trên 24 ảnh đường phố thật (**gap = 64.6 điểm AP50**), với Recall chỉ `32.3%` và `AP50 person` chỉ `20.3`. Trong khi đó, `real_only` chỉ dùng 30 ảnh thật đạt `54.3` AP50 nhưng vẫn yếu rõ rệt ở lớp `person` (`42.7`) do thiếu mẫu người ở nhiều kích thước.

Quan sát `results/synth_only_misses.jpg`, `synth_only` bỏ sót dày đặc cả xe lẫn người trên ảnh thật:
- Ở `r028.jpg`, mô hình bỏ sót gần như toàn bộ hàng xe đỗ chồng lớp ở hậu cảnh, cả 4 người đi bộ băng qua đường và thậm chí bỏ sót cả chiếc bán tải trắng lớn ở góc phải (chỉ nhận được một phần đầu xe phía sau).
- Ở `r015.jpg` và `r011.jpg`, mô hình bỏ sót toàn bộ nhóm người đi bộ kích thước nhỏ trên vỉa hè trái (`r015.jpg`: 4 người) và dọc lề đường (`r011.jpg`: 3 người cùng xe tải thùng Penske).
- Ở `r032.jpg` và `r020.jpg`, hầu hết các xe nhỏ ở xa hoặc nằm trong vùng bóng râm đều bị bỏ sót.

Nguyên nhân đến từ các khác biệt rõ rệt giữa ảnh thật và ảnh mô phỏng CARLA: (1) ảnh thật từ camera hành trình có ánh nắng tương phản gắt, bóng cây đổ loang lổ, nhiễu cảm biến và độ nén JPEG, còn ảnh CARLA render bề mặt phẳng/mịn và ánh sáng đồng đều hơn; (2) 50% tập `synth` (224/448 ảnh) là ảnh ban đêm kèm mưa hoặc sương mù, trong khi toàn bộ ảnh thật đều chụp ban ngày; (3) bối cảnh giao thông thật đông đúc, nhiều xe đỗ che khuất nhau và người đi bộ rất nhỏ ở xa, còn ảnh CARLA chủ yếu chỉ có 1–2 người đi bộ cỡ trung đứng tách biệt trên đường trống hoặc đứng ngay trước một chiếc xe buýt lớn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

### Giai đoạn 1: Trộn và chọn lọc dữ liệu synthetic

- **`mix_s200`** (`real=1, synth=200`, `400` bước): Giả thuyết là bổ sung 200 ảnh synth có sẵn nhiều `person` sẽ kéo `AP50 person` lên. Kết quả AP50 thật lại giảm còn **42.7** (`car=66.6`, `person=18.8`, so với `real_only` 54.3). Lý do là tỉ lệ synth/thật quá cao (200 vs 30) khiến head bị kéo hẳn sang phân phối người 3D CARLA (`AP50 synth = 99.8`). Quyết định giảm số lượng synth.
- **`mix_s100`** (`real=1, synth=100`): Giảm một nửa lượng synth thô, giữ nguyên mọi tham số khác. Kết quả tăng **+8.2 điểm** so với `mix_s200`, đạt **50.9** (`car=65.4`, `person=36.4`), xác nhận việc giảm áp đảo của domain mô phỏng có ích nhưng ảnh synth thô vẫn chứa nhiều nhiễu domain.
- **Chọn lọc dữ liệu synthetic và `mix_day_clean`**: Soát `data/synth.csv` và lưới ảnh `data/images/synth/` phát hiện hai vấn đề nghiêm trọng: (a) 224/448 ảnh là ban đêm và 224 ảnh có mưa/sương; (b) ngay cả trong nhóm ban ngày, hơn một nửa số ảnh có một chiếc **xe buýt CARLA lớn chắn ngang toàn bộ đường** (thường `n_car=0` hoặc chỉ lộ mảnh xe dưới gầm như `train-s-03-0011`, `train-s-03-0026`), và một vài ảnh bị gán nhầm box mui xe ở đáy như `train-s-03-0054`, `mix-s-04-0023`. Do đó mình lập danh sách loại thủ công `experiments/synth_exclude.txt` (128 ảnh xe buýt/hầm/lỗi trong nhóm ban ngày) và lọc bằng `night=0, rain=0, fog=0` kèm `exclude`, giữ lại **47 ảnh ban ngày trời quang đường phố thoáng** (61 car, 51 person), đồng thời đặt `real=3` (90 lượt ảnh thật) trong `mix_day_clean`. Kết quả `car` tăng vượt baseline lên **69.4** (+3.5 so với `real_only`), nhưng `person` vẫn tụt về **24.0** (tổng **46.7**) vì không có augmentation nên model nhanh chóng học thuộc đặc trưng người 3D CARLA. Quyết định giữ bộ dữ liệu sạch `90 thật + 47 synth` làm nền và bật augmentation từ đơn giản đến nâng cao.

### Giai đoạn 2: Augmentation từ đơn giản đến nâng cao và soát ảnh biến đổi

- **`aug_simple`** (Augmentation **đơn giản riêng**: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`, không bật ghép ảnh hay offline): Giả thuyết là biến đổi ánh sáng và hình học cơ bản giúp model bớt học thuộc bối cảnh cố định và nhận dạng tốt hơn vật ở nhiều tỉ lệ. Kết quả nhảy **+6.8 điểm** so với `mix_day_clean`, lên **53.5** (`car=71.1`, `person` tăng +12.0 lên **36.0**, Recall tăng lên `62.9`). Soát `results/aug_simple_batch.jpg` cho thấy ảnh lật ngang, đổi màu và thu phóng (như `m068.jpg`, `r052.jpg`, `r073.jpg`) vẫn giữ vật thể rõ ràng và box ôm sát chính xác. Soát `results/aug_simple_misses.jpg` thấy đã sửa được lỗi gộp 2 người đi bộ ở `r024.jpg`, nhưng vẫn bỏ sót 4 người nhỏ trên vỉa hè `r015.jpg`.
- **`aug_mosaic`** (Thêm ghép ảnh nâng cao `mosaic=1.0, mixup=0.1` lên `aug_simple`): Kết quả đạt **53.4** (`car` tiếp tục tăng lên **72.2**, Precision tăng mạnh từ `66.1` → **76.3**), nhưng `person` vẫn chỉ **34.5**. Điều này cho thấy ghép ảnh giúp tăng độ chính xác cho `car` nhưng chưa giải quyết được việc thiếu mẫu `person` cỡ nhỏ trên nền đường phố thật.
- **`aug_style_fda`** (Thử đổi phong cách offline `copies=1, apply_to=synth, style=fda, blur=0.6, jpeg=25`): Giả thuyết là mượn biên độ tần số thấp từ `real_train` sang ảnh `synth` sẽ giảm lệch màu. Kết quả đạt **52.5** (`car=68.8`, `person=36.3`), giảm nhẹ so với `aug_mosaic`. Soát `results/aug_style_fda_augmented.jpg` thấy rõ nguyên nhân: khi ghép phổ giữa hai ảnh có bố cục trời/tòa nhà khác nhau, FDA tạo ra các quầng loang màu xanh/vàng (ringing artifacts) khá gắt trên mặt đường nhựa. Quyết định không sử dụng FDA.
- **`aug_paste`** (Dán vật thể nâng cao offline `copies=2, apply_to=real, paste_person=4, paste_car=3` kèm `brightness=0.2, contrast=0.2, blur=0.6` và `mosaic=0.8`): Giả thuyết là dán trực tiếp người và xe cỡ nhỏ lên nền ảnh đường phố thật (`real_train`) sẽ bơm thêm hàng trăm mẫu `person` đúng phối cảnh đường mà không làm nhiễu nền thật. Kết quả **đột phá lên 62.8 AP50** (**+8.5 điểm** so với `real_only`, +9.4 so với `aug_mosaic`), trong đó **`person` vọt lên 55.2 (+20.7 điểm)** và Precision đạt **75.2**. Soát `results/aug_paste_augmented.jpg` (như `r045.jpg`, `r055.jpg`, `r065.jpg`) và `results/aug_paste_batch.jpg`: các vật thể được dán đúng đường chân trời với kích thước tự nhiên, biên mờ nhẹ hòa vào nền đường, không che khuất quá 30% vật có sẵn và khung box khớp sát. Soát `results/aug_paste_misses.jpg`: model đã bắt được hầu hết người đi bộ ở `r024.jpg`, `r020.jpg`, `r032.jpg`, `r011.jpg`, nhưng vẫn còn bỏ sót các xe và người rất nhỏ ở xa do độ phân giải đầu vào còn thấp (`imgsz=480`).

### Giai đoạn 3: Tối ưu độ phân giải, số lượng synth, số bước và tầng đóng băng (`freeze`)

- **`aug_combined_640`** (`real=5`, `imgsz=640`, `iterations=1000`, mở khóa toàn bộ mạng `freeze=0`): Kỳ vọng tăng độ phân giải và mở khóa backbone giúp học chi tiết vật nhỏ tốt hơn. Thực tế `car` tăng lên **73.8** và Recall lên `66.9`, nhưng `person` lại **tụt mạnh về 38.1** (tổng chỉ **56.0**). Phân tích log huấn luyện cho thấy `val` trên tập train đạt 0.994 rất nhanh: việc mở khóa toàn bộ backbone (`freeze=0`) trên chỉ 30 ảnh thật gây **quên đặc trưng pretrained COCO (catastrophic forgetting)** cho lớp `person`. Quyết định giữ cơ chế đóng băng backbone và tách riêng từng yếu tố từ `aug_paste`.
- **`aug_paste_640`** (Từ `aug_paste`, chỉ đổi duy nhất `imgsz` từ `480` → `640`, giữ `freeze=10`): Kết quả tăng ngay lên **66.2** (+3.4 điểm so với `aug_paste`, +11.9 so với `real_only`), nổi bật là `car` nhảy vọt từ `70.3` → **80.0** và Recall lên **71.8**.
- **`aug_paste_640_it800`** (Từ `aug_paste_640`, chỉ tăng `iterations` từ `400` → `800`): Kết quả là **64.3** (`car=77.2`, `person=51.5`), nhẹ hơn 400 bước một chút trong khi `AP50 synth` lên tới `99.7` — dấu hiệu ở `freeze=10` nếu train lâu hơn thì các tầng neck bắt đầu bám theo phân phối synth.
- **`aug_paste_s96_640`** (Thử mở rộng synth ban ngày lên **96 ảnh** gồm cả 49 ảnh mưa nhẹ `night=0, fog=0, exclude=synth_exclude.txt`, `real=4`, `paste_car=5`, `scale=0.6`): Đạt **64.9** (`car=79.7`, `person=50.1`), thấp hơn dùng 47 ảnh trời quang khi tăng `freeze` sau đó, cho thấy thêm 49 ảnh mưa mặt đường bóng loáng làm tăng nhẹ độ lệch domain.
- **Khảo sát mức đóng băng `freeze` trên nền `aug_paste_640_it800`** (giữ nguyên dữ liệu `90+47+60`, `imgsz=640`, `800` bước):
  - **`aug_paste_640_f16`** (`freeze=16`, đóng băng toàn bộ backbone và nhánh FPN top-down): nhảy vọt **+6.9 điểm** lên **71.2** (`car=82.8`, `person=59.7`).
  - **`aug_paste_640_f20`** (`freeze=20`, bảo toàn gần toàn bộ backbone + neck pretrained COCO, chỉ tinh chỉnh tầng cuối neck và Detect head): đạt đỉnh **74.8 AP50** (**+20.5 điểm** so với `real_only`), với `car=81.3`, `person=68.4`, Recall=`71.0`, Precision=**80.0**.
  - **`aug_paste_640_f22`** (`freeze=22`, chỉ tinh chỉnh Detect head): đạt **74.2** (`car=80.5`, `person=68.0`), xác nhận xu hướng rất nhất quán nhưng hơi kém linh hoạt hơn `freeze=20`.
  - **`aug_paste_640_f20_r5`** (Thử tăng `real=5` và `iterations=1200` trên nền `freeze=20`): đạt **72.7** (`car=79.8`, `person=65.5`), cho thấy lặp ảnh thật quá nhiều ở 1200 bước làm giảm nhẹ độ tổng quát so với `real=3, iterations=800`.
- **Kiểm chứng độ ổn định đa seed (`aug_paste_640_f20_seed1`, `--seed 1`)**: Chạy lại đúng cấu hình `aug_paste_640_f20` với seed khác (đổi toàn bộ ngẫu nhiên vị trí dán offline, thứ tự batch và mosaic) vẫn đạt **74.0 AP50** (`car=82.2`, `person=65.7`), chỉ chênh `0.8` điểm so với seed 0. Soát `results/aug_paste_640_f20_batch.jpg` và `results/aug_paste_640_f20_misses.jpg` cho thấy box huấn luyện chính xác, lỗi báo nhầm cột đèn/thùng rác ở `r032.jpg` biến mất hoàn toàn, hầu hết xe và người ở `r019.jpg`, `r020.jpg`, `r024.jpg` được phát hiện đúng; lỗi còn sót chủ yếu là nhóm người/xe rất nhỏ hoặc khuất trong bóng râm sâu ở `r015.jpg` và `r028.jpg`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.3 | 65.9 | 42.7 | 61.3 | 72.4 | 87.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.2 | 50.2 | 20.3 | 32.3 | 85.1 | 99.8 |
| aug_paste_640_f20 | 90+47+60 | 800 | 640 | 20 | 74.8 | 81.3 | 68.4 | 71.0 | 80.0 | 98.8 |
| aug_paste_640_f22 | 90+47+60 | 800 | 640 | 22 | 74.2 | 80.5 | 68.0 | 70.2 | 79.1 | 98.8 |
| aug_paste_640_f20_seed1 | 90+47+60 | 800 | 640 | 20 | 74.0 | 82.2 | 65.7 | 68.5 | 76.6 | 98.9 |
| aug_paste_640_f20_r5 | 150+47+60 | 1200 | 640 | 20 | 72.7 | 79.8 | 65.5 | 69.4 | 76.8 | 98.7 |
| aug_paste_640_f16 | 90+47+60 | 800 | 640 | 16 | 71.2 | 82.8 | 59.7 | 70.2 | 72.5 | 99.5 |
| aug_paste_640 | 90+47+60 | 400 | 640 | 10 | 66.2 | 80.0 | 52.5 | 71.8 | 73.6 | 99.2 |
| aug_paste_s96_640 | 120+96+60 | 800 | 640 | 10 | 64.9 | 79.7 | 50.1 | 67.7 | 71.8 | 99.6 |
| aug_paste_640_it800 | 90+47+60 | 800 | 640 | 10 | 64.3 | 77.2 | 51.5 | 68.5 | 72.0 | 99.7 |
| aug_paste | 90+47+60 | 400 | 480 | 10 | 62.8 | 70.3 | 55.2 | 63.7 | 75.2 | 99.8 |
| aug_combined_640 | 150+47+60 | 1000 | 640 | 0 | 56.0 | 73.8 | 38.1 | 66.9 | 70.3 | 97.8 |
| aug_simple | 90+47+0 | 400 | 480 | 10 | 53.5 | 71.1 | 36.0 | 62.9 | 66.1 | 99.0 |
| aug_mosaic | 90+47+0 | 400 | 480 | 10 | 53.4 | 72.2 | 34.5 | 59.7 | 76.3 | 97.6 |
| aug_style_fda | 90+47+47 | 400 | 480 | 10 | 52.5 | 68.8 | 36.3 | 56.5 | 75.3 | 99.0 |
| mix_s100 | 30+100+0 | 400 | 480 | 10 | 50.9 | 65.4 | 36.4 | 58.1 | 69.9 | 99.8 |
| mix_day_clean | 90+47+0 | 400 | 480 | 10 | 46.7 | 69.4 | 24.0 | 58.1 | 72.7 | 97.5 |
| mix_s200 | 30+200+0 | 400 | 480 | 10 | 42.7 | 66.6 | 18.8 | 53.2 | 70.2 | 99.8 |

**Cấu hình đã chọn:** **`aug_paste_640_f20`** (`experiments/aug_paste_640_f20.json`). So với baseline `real_only` (`54.3` AP50), cấu hình này đạt **74.8 AP50** trên 24 ảnh thật, tăng **+20.5 điểm AP50** (`car` tăng từ `65.9` lên `81.3`, tức `+15.4`; `person` tăng từ `42.7` lên `68.4`, tức `+25.7`; Recall tăng từ `61.3` lên `71.0` và Precision tăng từ `72.4` lên `80.0`). Bốn yếu tố quyết định hiệu quả kết hợp gồm: (1) lọc bỏ ảnh synthetic ban đêm/mưa/sương và loại 128 ảnh xe buýt chắn đường để giữ 47 ảnh đường phố ban ngày sạch; (2) dán vật thể offline `paste_person=4, paste_car=3` lên nền đường thật `real_train` nhằm xử lý trực tiếp tình trạng thiếu người đi bộ nhỏ; (3) tăng độ phân giải huấn luyện và suy luận lên `imgsz=640` kết hợp augmentation online (`fliplr`, HSV, `scale`, `mosaic`); và (4) đóng băng `freeze=20` để bảo toàn đặc trưng pretrained COCO, chống quên đặc trưng ảnh thật khi trộn dữ liệu mô phỏng.

**Giới hạn của bằng chứng:** Tập `test_real` chỉ có **24 ảnh** với tổng cộng 100 `car` và **24 `person`**, nên chỉ 1–2 dự đoán `person` lệch ngưỡng IoU 0.5 đã có thể làm `AP50 person` biến động 3–4 điểm và AP50 chung dao động 1.5–2 điểm. Việc lặp đi lặp lại chọn lựa qua 16 cấu hình trên cùng 24 ảnh này luôn tiềm ẩn nguy cơ **thiên lệch chọn mẫu (selection bias / adaptive overfitting)** khiến điểm số trên `test_real` có thể lạc quan hơn một chút so với tập chấm độc lập của Coach. Dù mình đã kiểm chứng độ ổn định bằng chạy lặp `aug_paste_640_f20_seed1` (`--seed 1` đạt **74.0**, chỉ lệch 0.8 điểm) và các cấu hình lân cận (`freeze=22` đạt 74.2, `freeze=16` đạt 71.2) đều vượt xa `real_only`, hiệu năng thực tế trên tập ẩn vẫn phụ thuộc vào mức độ tương đồng điều kiện ánh sáng; nếu tập chấm riêng có nhiều ảnh ban đêm hoặc mưa lớn, việc lọc chỉ giữ ảnh ban ngày trời quang có thể trở thành một giới hạn cần cân nhắc bổ sung thêm mẫu thời tiết xấu.
