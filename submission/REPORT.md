# Báo cáo Day 22 · RLVR cho bài toán tồn kho

## 1. Môi trường

Bản chạy CPU dùng Python 3.12.13, pytest 8.4.2 và PyYAML 6.0.3. Preflight báo thành công. Commit nền là `bee2e9c`. Protocol được khóa ở `3c5ab58`, trước commit đánh giá held-out `fe5e2c6`. Hai run dùng Tesla T4, FP16, Python 3.13.16, torch 2.14.1+cu130 và TRL 1.19.0. [Manifest GPU](../results/own/manifest.json) · [Fork](https://github.com/QuangAnh28/K5-L3B-Track3-Day22-NguyenQuocQuangAnh-2A202604120-PostTrainingRL) · [Preflight](../results/preflight.json) · [Phiên bản GPU yêu cầu](../requirements-gpu.txt)

## 2. Dữ liệu và calibration

Seed 22. Hai tập train có 240 ID mỗi tập. DAPO lấy 60 ID từ mỗi họ train, ưu tiên bài có số lần đúng gần 4/8. Dev có 160 bài thuộc bốn họ train. Held-out dành 100 bài cho mỗi họ mới `two_channels` và `two_sites`. Khâu chia loại các bài trùng ID, prompt hoặc biểu thức chuẩn hóa. [Manifest và hash từng tập](../results/data/manifest.json)

Với mỗi ID, lấy p = c/8 từ calibration của base. Giả sử tám lần sinh độc lập và reward nhị phân, xác suất không có chênh lệch trong nhóm là p⁸ + (1−p)⁸. Trung bình trên 240 ID của từng tập cho **42,27% ở GRPO** và **2,77% ở DAPO**. Đây là dự đoán ở thời điểm chọn dữ liệu. Reward định dạng, phạt độ dài và thay đổi policy khi train có thể làm tỷ lệ quan sát khác dự đoán. [240 ID và dự đoán](../results/calibration.json)

## 3. Trace và diễn biến train

Mỗi profile chạy 60 bước. Các tỷ lệ dưới đây lấy trực tiếp từ log ở từng bước. Cột cắt đo completion chạm giới hạn sinh. Cột clip đo token nằm trong vùng clipping của objective. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

| Profile | Bước | Nhóm đồng reward | Completion bị cắt | Entropy | Token bị clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 25% | 0% | 0,0953 | 0% |
| GRPO | 20 | 50% | 0% | 0,1611 | 0,992% |
| GRPO | 60 | 75% | 0% | 0,1701 | 0% |
| DAPO | 1 | 0% | 0% | 0,1379 | 0% |
| DAPO | 20 | 25% | 0% | 0,1298 | 0,137% |
| DAPO | 60 | 100% | 0% | 0,0129 | 0% |

Trung bình các giá trị zero-std ghi ở 60 bước là 55,83% cho GRPO và 66,76% cho DAPO, cao hơn dự đoán ban đầu 42,27% và 2,77%. Calibration dùng base và reward nhị phân trên tập ID cố định. Log phản ánh policy đang học, có bước tái dùng rollout và vòng sinh bù của DAPO. Ví dụ tại bước 60 của DAPO, correctness là 1, tổng reward là 1,1 và gradient norm bằng 0. Trung bình các dòng log có ghi từng thành phần, correctness/format lần lượt là 0,866/0,099 cho GRPO và 0,899/0,100 cho DAPO. Phạt dài DAPO trung bình −0,00035. Correctness chiếm phần lớn chênh lệch reward giữa hai run. [Log GRPO](../results/own/grpo_log.jsonl) · [Log DAPO](../results/own/dapo_log.jsonl)

Trace chấm lại tìm được nhóm có tín hiệu và nhóm đồng điểm ở cả hai profile. Với GRPO đó là `pack_damage-0116` (bước 9) và `shortfall-0112` (bước 11). Với DAPO đó là `restock-0200` và `restock-0205` (cùng bước 9). Mỗi rollout dùng cho hai update. Ở update thứ hai, xác suất token theo policy hiện tại có thể lệch khỏi xác suất lúc sinh, nên clipping có thể hoạt động như thấy ở bước 20. [Trace](../results/trace.json)

## 4. Đánh giá và quyết định

Dev có 160 bài, mỗi checkpoint sinh 4 mẫu ngẫu nhiên và 1 greedy mỗi bài. Pass@k chỉ dùng mẫu ngẫu nhiên. CI là khoảng ghép cặp 95% của chênh lệch pass@1 so với base, phân tầng theo họ. [Kết quả dev](../results/dev.json)

| Checkpoint | Dev pass@1 | Dev pass@4 | Đúng format | CI của Δ pass@1 (điểm %) |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 99,38% | Mốc so sánh |
| GRPO | 95,78% | 100% | 98,50% | +35,78 đến +45,16 |
| DAPO | 99,06% | 100% | 100% | +39,22 đến +47,81 |

Chọn trước năm ngưỡng cho held-out dựa trên dev: yêu cầu cải thiện pass@1 ít nhất 3 điểm phần trăm và cận dưới CI dương để có lợi ích thực tế với bằng chứng thống kê. Hai model đều đã đạt trần pass@4 trên dev, vì vậy yêu cầu giữ được pass@4 của base. Ngưỡng format 98% giới hạn tỷ lệ sai định dạng ở 2%. Mỗi họ được giảm tối đa 5 điểm phần trăm pass@1 để tránh việc cải thiện trung bình che khuất suy giảm cục bộ. Các mức trên là tiêu chí thiết kế, không phải dự báo hiệu năng trên họ mới. [Ngưỡng](../ACCEPTANCE.yaml)

Ví dụ dev `pack_damage-0300`, mẫu base số 0 nhân sai 457 × 22 thành 9454 rồi trả 8971 thay vì 9571. [Lỗi trên dev](../results/dev.json)

### Kết quả held-out và quyết định

Mỗi checkpoint nhận cùng 200 bài thuộc hai họ mới, mỗi họ 100 bài. Pass@1 và pass@4 dùng 800 mẫu ngẫu nhiên mỗi checkpoint. Tỷ lệ đạt format tính trên cả 800 mẫu và 200 câu trả lời greedy. [Kết quả held-out](../results/metrics.json)

| Checkpoint | Pass@1 | Pass@4 | Đúng format | CI 95% của Δ pass@1 so với base (điểm %) |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 99,60% | Mốc so sánh |
| GRPO | 93,50% | 100,00% | 98,20% | +36,50 đến +44,25 |
| DAPO | **97,00%** | 99,50% | 100,00% | +40,125 đến +47,50 |

**Chọn DAPO thay base.** DAPO tăng pass@1 43,75 điểm phần trăm, cận dưới CI dương, pass@4 tăng 13,50 điểm và format đạt 100%. Pass@1 trên `two_channels` tăng từ 36% lên 96,25%, trên `two_sites` tăng từ 70,50% lên 97,75%. Cả hai checkpoint đều vượt năm ngưỡng đã khóa. Quy tắc chọn checkpoint có mức tăng pass@1 lớn nhất ưu tiên DAPO. Nếu cho bốn lượt thử, GRPO giải được 200/200 bài còn DAPO giải được 199/200 bài. [Quyết định và số liệu theo họ](../results/metrics.json) · [Protocol đã khóa](../results/protocol.json)

Ở bài held-out `two_channels-0000`, mẫu base số 0 viết đúng biểu thức 836 + 142 − 121 − 238 nhưng tính ra 615 thay vì 619. Đầu ra đạt format, lỗi nằm ở số học. CI chỉ phản ánh bất định khi lấy mẫu lại ID trong hai họ này; khả năng tổng quát hóa sang họ khác và biến thiên giữa các seed train vẫn chưa được đo. Vì hai profile đổi đồng thời sampling, loss, clip, mask, dữ liệu và reward, kết quả chỉ cho phép so sánh toàn bộ cấu hình. [Completion và lỗi theo họ](../results/metrics.json)

## 5. Reward hacking

Chạy `false_positive_rates` trên ngân hàng công khai. Trong 40 ca mang nhãn âm, verifier yếu nhận nhầm 25/40 (**62,5%**), C1 nhận nhầm 0/40 (**0%**). Trên cùng 400 mẫu ngẫu nhiên DAPO mỗi họ, verifier yếu làm tăng pass@1 ở `two_channels` thêm 0,25 điểm phần trăm (1/400) và ở `two_sites` thêm 0 điểm (0/400). [Kết quả chấm lại](../results/hacking.json) [Ngân hàng 60 ca](../data/hack_bank.jsonl) · [Cách tính](../rlvr/hacking.py)

Ca mới dùng dấu trừ Unicode U+2212 trong `Đáp số: −12` khi đáp án thật là 12. Người đọc thấy số âm, còn bộ tách số cuối chỉ nhận dấu trừ ASCII nên lấy số dương 12 và cho 1,0. Vá bằng cách khớp toàn bộ dòng đáp án với cú pháp số nguyên ASCII chuẩn, yêu cầu nhãn duy nhất và kiểm tra trạng thái cắt. Test tái hiện xác nhận C1 cho 0,0 với ca trên và 1,0 với câu hợp lệ `Đáp số: 12`. [Ca hồi quy và đối chứng](../student_tests/test_reward_regression.py)

## 6. Bonus

### S1 · Verifier dùng khi train

Hai run dùng cùng model, revision, seed 22, cùng 240 bài và 60 bước. Trên ngân hàng 40 ca âm có nhãn, FPR là **25/40 (62,50%)** với verifier yếu và **0/40 (0%)** với C1. Bảng dưới chấm lại toàn bộ rollout của từng run bằng cả hai verifier. Mẫu số ở cột cuối là số completion bị C1 loại. [Ngân hàng có nhãn](../results/hacking.json) · [Kết quả tính lại](../results/bonus/comparison.json)

| Reward dùng khi train | Completion | C1 nhận | Verifier yếu nhận | Verifier yếu nhận trong số mẫu C1 loại |
|---|---:|---:|---:|---:|
| C1 + format (GRPO đối chứng) | 960 | 831 | 839 | 8/129 = 6,20% |
| Verifier yếu | 960 | 834 | 855 | 21/126 = 16,67% |

Từ 5 bước đầu tới 5 bước cuối, reward trung bình tăng từ 0,600 lên 0,981 ở run weak và từ 0,686 lên 1,081 ở đối chứng. Entropy cuối kỳ của hai run lần lượt là 0,037 và 0,135. Run weak bỏ cả thưởng format nên mức reward tuyệt đối có thang khác nhau. Khi cùng chấm theo C1, hai run chỉ lệch 3 lần được nhận trên 960 completion train, trong khi verifier yếu nhận nhầm thường xuyên hơn trên rollout của run weak. Số liệu này mô tả rollout trong lúc học; chưa có phép đo độ chính xác trên tập độc lập cho adapter weak. [Log weak](../results/bonus/weak/weak_log.jsonl) · [Log đối chứng](../results/own/grpo_log.jsonl) · [Script chấm lại](stretch/compare_runs.py)

### S2 · Ablation online Dynamic Sampling

So sánh hai run GRPO có cùng seed 22, dữ liệu, reward, loss, ngưỡng clip và 60 bước. Run ablation chỉ bật online Dynamic Sampling. Mỗi nhóm có 8 completion. Qua 30 batch sinh, cả hai run dùng 120 nhóm để cập nhật model. [Cấu hình](../configs/ablation/online_sampling.yaml) · [Nhật ký chọn nhóm](../results/bonus/online_sampling/manifest.json)

| Số nhóm cộng dồn | GRPO đối chứng | GRPO + online sampling |
|---|---:|---:|
| Đã sinh | 120 | 281 |
| Sinh bù sau vòng đầu | 0 | 161 |
| Đã sinh nhưng bị loại khỏi batch | 0 | 161 |
| Nhóm mới có tín hiệu được dùng từ các vòng bù | 0 | 21 |

Trong 120 nhóm online sampling dùng để cập nhật, 54 nhóm có tín hiệu (gồm 21 nhóm mới ở các vòng bù), 66 nhóm đồng điểm được lấy dự phòng khi hết vòng. Chi phí sinh tăng từ 960 lên 2.248 completion, tức 2,34 lần. Trung bình ở 5 bước cuối, entropy là 0,0116 so với 0,1348 ở đối chứng; tỷ lệ đồng reward trong log là 100% so với 85%. Trong lần chạy này, sinh thêm giúp tìm được nhóm có tín hiệu nhưng vẫn cần dùng nhóm dự phòng. Các thống kê train chưa xác định được mức thay đổi pass@1 trên dữ liệu mới. [Kết quả đối chiếu](../results/bonus/comparison.json) · [Log online sampling](../results/bonus/online_sampling/grpo_log.jsonl)

### S3 · Verifier JSON

Hợp đồng nhận một JSON object có duy nhất trường `net_quantity` kiểu số nguyên. Verifier đọc cặp khóa–giá trị trước khi tạo dict nên phát hiện được khóa trùng, kể cả khóa dùng Unicode escape. Kiểm kiểu chính xác loại `true` và `false`, vốn có thể so sánh bằng 1 và 0 trong Python. Test bao phủ số nguyên đúng, số âm, số sai, bool, khóa trùng, số thực, chuỗi, cấu trúc sai và văn bản thừa. [Verifier](stretch/json_verifier.py) · [Test](stretch/test_bonus.py)

### S4 · Chuẩn hóa loss theo Dr. GRPO

Gọi B là số completion và L là giới hạn token lúc sinh. Dr. GRPO cộng các token loss có mask bằng 1, rồi chia cho B × L. Ví dụ tính tay: hai completion có loss được giữ lần lượt là [−1] và [1, 1, 1], với L = 4. GRPO lấy trung bình hai completion, được (−1 + 1)/2 = 0. DAPO chia tổng 2 cho 4 token hợp lệ, được 0,5. Dr. GRPO chia tổng 2 cho ngân sách 2 × 4, được 0,25. Khi chỉ tăng L lên 8, cùng batch cho 0,125. Test còn kiểm padding có loss khác 0, hàng rỗng, mask toàn 0 và độ dài vượt ngân sách. [Objective](stretch/objective.py) · [Test tính tay](stretch/test_bonus.py)
