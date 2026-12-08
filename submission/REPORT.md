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

Không làm bonus S1–S4.
