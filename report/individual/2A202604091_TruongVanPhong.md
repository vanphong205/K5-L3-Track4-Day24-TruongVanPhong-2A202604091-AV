# Báo cáo Day 24 · AV (FusionNight 2D)

- **Họ và tên:** Trương Văn Phong
- **MSSV:** `2A202604091`
- **Phiên bản môi trường:** Python `3.13.7`, NumPy `2.5.5`
- **Commit chạy thí nghiệm (A–C, diagnose):** `4a4051f`
- **Commit chẩn đoán trước `reveal`:** `2ca1715` (`solution_sha = e8f8f663c6a5`)
- **Commit kết quả sau `reveal`:** `3988021` (báo cáo cập nhật ở commit kế tiếp trên nhánh `main`)
- **Đường dẫn kết quả:**
  - Tổng hợp JSON: [results.json](../../src/av/results.json)
  - Bảng CSV: [A.csv](../../src/av/results/A.csv), [B.csv](../../src/av/results/B.csv), [C.csv](../../src/av/results/C.csv), [runs.csv](../../src/av/results/runs.csv)
  - Lời giải: [solution.py](../../src/av/av_lab/solution.py)
- **Tóm tắt `verify.py --mssv 2A202604091 --rerun`:** **`60/60 mục PASS`** (`0 FAIL`, `0 WARN`; `pytest: 30 passed, 1 skipped` trong `120.60s`; chạy lại TN A, TN B, TN C và `diagnose` đều khớp trong dung sai `1e-4`).
- **Sử dụng AI (theo `RULES.md`):** Có sử dụng trợ lý AI để hỗ trợ rà soát công thức toán học (Jacobian tọa độ cực, bộ lọc Joseph, GLR), tinh chỉnh ngưỡng phát hiện lỗi trên `tuning`, chạy kiểm chứng và định dạng báo cáo; mọi số liệu, mã nguồn và phân tích đều được đối chiếu trực tiếp từ đầu ra chạy thực tế của mô phỏng 2D.

---

## A · Lag và độ tươi

### 1. Dự đoán ban đầu (`predict A`)
- **Thời điểm ghi nhận:** `2026-12-10T20:56:20.535006+07:00` (`sha = bed9093b4328`).
- **Nguyên văn dự đoán:**
  > *"Dung timestamp kem bo dem lag >= 0.05-0.10s se giam n_late tu LiDAR (tre 0.10s) va camera (tre 0.08s) so voi arrival, giam RMSE vi tri va tang HOTA trong FusionNight."*
- **Cơ chế và điều kiện giả định:** Trong `FusionNight` (`avsim/sensors.py`), ba cảm biến có độ trễ truyền dẫn danh định khác nhau: Radar `0.05 s` (20 Hz), Camera `0.08 s` (10 Hz), LiDAR `0.10 s` (10 Hz). Khi dùng `time_source='arrival'`, số đo được gán nhãn thời gian lúc đến thay vì lúc đo (`stamp`), làm mục tiêu bị dịch lùi theo chuyển động của cả mục tiêu lẫn xe ego. Khi dùng `time_source='stamp'`, bộ đệm sắp xếp lại `lag` (s) giữ gói tin trong khoảng `rel = tk - lag` để gói đến chậm (LiDAR/Camera) không đến sau khi `tracker.t` đã bị gói Radar đẩy vượt qua.

### 2. Bảng kết quả `A.csv` (cấu hình × split × metric)

Các giá trị `tuning` dưới đây là **trung bình (mean)** qua 4 seed `tuning`; hàng `eval` là **trung bình** và **trung vị (median)** qua 4 seed `eval` (có lỗi ẩn chưa sửa) ở cấu hình được chọn trên `tuning`.

| Split | `time_source` | `lag` (s) | Cách tổng hợp | `rmse_pos` (m) | `rmse_vel` (m/s) | `mota` (tỷ lệ) | `HOTA` (tỷ lệ) | `IDF1` (tỷ lệ) | `nis_mean` (NIS/dof) | `nis_in_band` (tỷ lệ) | `nees_in_band` (tỷ lệ) | `n_late` (gói) | `id_switches` (lần) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | `stamp` | **0.00** | Mean (4 seed) | **0.6412** | 0.5747 | **0.8338** | **0.7124** | **0.8741** | 1.0886 | 0.9624 | 0.7643 | 0.0 | 2.50 |
| `tuning` | `stamp` | 0.05 | Mean (4 seed) | 0.6610 | 0.5787 | 0.8076 | 0.6961 | 0.8523 | 1.0844 | 0.9625 | 0.7646 | 0.0 | 2.50 |
| `tuning` | `stamp` | 0.10 | Mean (4 seed) | 0.6506 | **0.4967** | 0.8192 | 0.7055 | 0.8609 | 1.0239 | 0.9611 | **0.7664** | 0.0 | **1.75** |
| `tuning` | `stamp` | 0.15 | Mean (4 seed) | 0.6677 | 0.5239 | 0.8257 | 0.7018 | 0.8620 | **1.0226** | 0.9618 | 0.7485 | 0.0 | 3.25 |
| `tuning` | `stamp` | 0.25 | Mean (4 seed) | 0.6745 | 0.5208 | 0.8034 | 0.6852 | 0.8545 | 1.0228 | 0.9612 | 0.7317 | 0.0 | 2.25 |
| `tuning` | `stamp` | 0.40 | Mean (4 seed) | 0.7151 | 0.5684 | 0.8006 | 0.6667 | 0.8501 | 1.0228 | 0.9618 | 0.7221 | 0.0 | 2.75 |
| `tuning` | `arrival` | 0.15 | Mean (4 seed) | 0.7070 | 0.5256 | 0.7688 | 0.6410 | 0.8110 | 1.0975 | **0.9648** | 0.5925 | 0.0 | **1.75** |
| `eval` | `stamp` | **0.00** | Mean (4 seed) | 0.7212 | 0.5797 | 0.7588 | 0.6364 | 0.7956 | 1.0754 | 0.9587 | 0.6498 | 0.0 | 3.00 |
| `eval` | `stamp` | **0.00** | Median (4 seed) | 0.7412 | 0.5522 | 0.7348 | 0.6063 | 0.7715 | 1.0696 | 0.9587 | 0.6924 | 0.0 | 3.50 |

- **Tiêu chí chọn trên `tuning`:** Hàm `experiments.choose(tuning, ('time_source', 'lag'), 'rmse_pos')` tối thiểu hóa trung bình `rmse_pos` trên 4 seed `tuning`, chọn cấu hình **`{'time_source': 'stamp', 'lag': 0.0}`** với `rmse_pos = 0.6412 m`, đồng thời đạt `HOTA = 0.7124` và `mota = 0.8338` cao nhất trong cả 7 cấu hình `tuning`.
- **Kết quả trên `eval`:** Áp dụng nguyên cấu hình đã chốt (`stamp`, `lag = 0.0 s`) lên 4 seed `eval` (khi chưa sửa lỗi cảm biến ẩn) cho trung vị `rmse_pos = 0.7412 m`, `HOTA = 0.6063`, `mota = 0.7348` và `n_late = 0` trên cả 4 seed.

### 3. Phép tính $v \cdot \Delta t$, cơ chế `n_late` và đối chiếu `predict A`
- **Phép tính minh họa sai lệch vị trí theo thời gian:** Giả sử mục tiêu (hoặc xe ego) chuyển động thẳng đều với vận tốc $v = 11\text{ m/s}$ (tốc độ hành trình danh định của xe ego trong `FusionNight`), sai số thời gian $\Delta t$ (s) gây ra độ dịch vị trí $\Delta s = v \cdot \Delta t$ (m):
  - Với $\Delta t = 0.05\text{ s}$ (trễ danh định Radar): $\Delta s = 11 \times 0.05 = 0.55\text{ m}$.
  - Với $\Delta t = 0.08\text{ s}$ (trễ danh định Camera): $\Delta s = 11 \times 0.08 = 0.88\text{ m}$.
  - Với $\Delta t = 0.10\text{ s}$ (trễ danh định LiDAR): $\Delta s = 11 \times 0.10 = 1.10\text{ m}$.
  - Khi xuất hiện lỗi trễ ẩn lớn hơn nữa (ví dụ $\Delta t = 0.40\text{ s}$ ở seed `eval` `17636047261829313498`), sai lệch vị trí đạt $\Delta s = 11 \times 0.40 = 4.40\text{ m}$; nếu lùi nhãn thời gian đi $\tau$ giây mà không nới bộ đệm lên `lag + tau` (như cách `run_fixed` xử lý ở [scaffold.py#L395](../../src/av/av_lab/scaffold.py#L395)), các gói đã lùi sẽ có `ts < tracker.t - 1e-9` và bị loại hoàn toàn vào `n_late`.
  - Trong `arrival`, hai xe chạy cùng hướng lệch nhau theo vận tốc tương đối, còn theo phương dọc thì mỗi phép đo LiDAR bị ghi muộn $0.10\text{ s}$ đã trôi $1.10\text{ m}$ trong hệ thế giới nếu gắn với `ego_pose` tại thời điểm đến; điều này làm `rmse_pos` trung bình trên `tuning` của `arrival` (`lag = 0.15 s`) tăng lên `0.7070 m` và `HOTA` giảm xuống `0.6410`, kèm `nees_in_band` tụt mạnh còn `0.5925` (so với `0.7643` ở `stamp`, `lag = 0.0 s`).
- **Vì sao `n_late = 0` ngay cả khi `lag = 0.0 s`, thứ tự Radar/LiDAR và vì sao `lag = 0.0 s` thắng trên `rmse_pos`?**
  - **Cơ chế tất định trong [fusion_night.py](../../src/av/avsim/scenarios/fusion_night.py#L197-L203) và [runner.py](../../src/av/avsim/runner.py#L75-L108):** Mô phỏng chạy ở tần số 20 Hz (`dt = 0.05 s`): Radar phát ở mọi bước (`latency = 0.05 s`), LiDAR phát ở bước chẵn (`latency = 0.10 s`), Camera phát ở bước lẻ (`latency = 0.08 s`). Ở mỗi bước $t_k$, `run_tracker` gom mọi gói đã đến (`t_arrive <= tk`) vào `buf`, lấy ra những gói thỏa `ts <= tk - lag` rồi **sắp xếp lại theo `(round(ts, 6), s)`** trước khi gọi `tracker.predict(ts)` và `tracker.update(s, ts, ...)`.
  - Khi `lag = 0.0 s` trên tập `tuning` sạch: ở bước trước ($t_k - 0.05$), Radar sinh ở $t_k - 0.10$ đã đến và đẩy `tracker.t = tk - 0.10`. Tới bước $t_k$, gói LiDAR (nếu $t_k$ là bước chẵn, sinh lúc $t_k - 0.10$, `t_arrive = tk`) hoặc Camera (nếu $t_k$ là bước lẻ, sinh lúc $t_k - 0.10$, `t_arrive = tk - 0.02 <= tk`) rơi vào cùng mẻ `ready` với gói Radar mới hơn (`ts = tk - 0.05`, `t_arrive = tk`). Do `ready` được sắp tăng dần theo `ts`, gói LiDAR/Camera (`ts = tk - 0.10 == tracker.t`) **luôn được xử lý trước** gói Radar mới (`ts = tk - 0.05`), nên điều kiện `t < tracker.t - 1e-9` ([scaffold.py#L157](../../src/av/av_lab/scaffold.py#L157)) không bao giờ bị vi phạm và **`n_late = 0` theo đúng thiết kế**.
  - **Thứ tự cập nhật tại cùng mốc thời gian chẵn `t`:** Khi `lag = 0.0` hoặc `0.05 s`, gói Radar đến trước ở $t_k = t + 0.05$ nên **Radar cập nhật trước, LiDAR cập nhật sau** (ở $t_k = t + 0.10$). Ngược lại, khi `lag >= 0.10 s`, cả hai cùng nằm chờ trong `buf` đến $t_k = t + \text{lag}$ và được sắp theo mã cảm biến (`0: lidar < 1: radar`), nên **LiDAR cập nhật trước, Radar cập nhật sau**. Vì phép tuyến tính hóa EKF (`H_polar`) phụ thuộc điểm trạng thái trước cập nhật, sự đảo thứ tự này lý giải bước nhảy rời rạc giữa `lag = 0.05` và `lag = 0.10 s` trên `tuning` (`nis_mean` từ `1.0886 / 1.0844` xuống `1.0239 / 1.0226` và `rmse_vel` từ `0.5747 / 0.5787` xuống `0.4967 m/s`).
  - Khi tăng `lag` từ `0.0 s` lên `0.40 s`, các phép đo mới nhất bị giữ trong bộ đệm lâu hơn, buộc `tracker.tracks(tk)` phải **ngoại suy tiến (coast)** thêm một khoảng `lag` giây bằng mô hình vận tốc không đổi `CV` mà không có cập nhật mới; sai số ngoại suy tăng dần làm `rmse_pos` trung bình trên `tuning` tăng đơn điệu từ `0.6412 m` (`lag = 0.0 s`) lên `0.7151 m` (`lag = 0.40 s`) và `HOTA` giảm từ `0.7124` xuống `0.6667`.
- **Đối chiếu `predict A`:** Dự đoán đúng phần cốt lõi (`stamp` tốt hơn rõ rệt so với `arrival` trên `tuning`: `rmse_pos` giảm từ `0.7070 m` xuống `0.6412–0.6677 m`, `HOTA` tăng từ `0.6410` lên `0.7018–0.7124`). Tuy nhiên, dự đoán cho rằng cần `lag >= 0.05–0.10 s` để tránh `n_late > 0` là **chưa hoàn toàn chính xác** trong điều kiện không lỗi trễ lớn: thực nghiệm `tuning` ghi nhận `n_late = 0` tại mọi mức `lag ∈ [0.0, 0.40] s`, và `lag = 0.0 s` đạt `rmse_pos` nhỏ nhất vì tránh được độ trễ ngoại suy đầu ra.

---

## B · Quỹ đạo và quyết định

### 1. Dự đoán ban đầu (`predict B`)
- **Thời điểm ghi nhận:** `2026-12-10T20:57:16.109508+07:00` (`sha = 92e5abae695b`).
- **Nguyên văn dự đoán:**
  > *"Da mode giam FDE@6s va miss rate so voi CV/CTRV nho bam hinh hoc lan duong; nguong p* trung binh (~0.1-0.2) giam chi phi 4*bo_sot + bao_gia."*

### 2. Bảng chỉ số dự đoán quỹ đạo (`ADE`, `FDE@1/3/6 s`, `miss_rate`, `min_fde6`, `brier_min_fde6`)

Các giá trị đều chạy ở `lag = 0.0 s` (lấy từ TN A). Đơn vị sai số khoảng cách là **mét (`m`)**; `miss_rate` là **tỷ lệ** số mẫu có `FDE@6s > 2.0 m`.

| Split | Mô hình | Tổng hợp | `ADE` (m) | `FDE@1s` (m) | `FDE@3s` (m) | `FDE@6s` (m) | `miss_rate` (tỷ lệ) | `min_fde6` (m) | `brier_min_fde6` (m) | `n_pred` trung bình |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | `cv` | Mean (4 seed) | 1.4329 | 0.6660 | 1.3183 | 2.4312 | 0.3324 | 2.4312 | 2.4312 | 219.50 |
| `tuning` | `ctrv` | Mean (4 seed) | 2.4529 | 0.7332 | 2.0562 | 4.9649 | 0.5672 | 4.9649 | 4.9649 | 219.50 |
| `tuning` | **`multi`** | Mean (4 seed) | **0.8373** | **0.4366** | **0.7986** | **1.3289** | **0.2137** | **0.8122** | **0.9869** | 219.50 |
| `eval` | `cv` | Mean (4 seed) | 1.5216 | 0.7400 | 1.4075 | 2.5372 | 0.3755 | 2.5372 | 2.5372 | 217.25 |
| `eval` | `ctrv` | Mean (4 seed) | 2.4629 | 0.7913 | 2.0656 | 4.9314 | 0.6243 | 4.9314 | 4.9314 | 217.25 |
| `eval` | **`multi`** | Mean (4 seed) | **0.9009** | **0.5046** | **0.8374** | **1.4321** | **0.2104** | **0.9970** | **1.1578** | 217.25 |
| `eval` | `cv` | Median (4 seed) | 1.5729 | 0.7625 | 1.4583 | 2.6233 | 0.3676 | 2.6233 | 2.6233 | — |
| `eval` | `ctrv` | Median (4 seed) | 2.5003 | 0.8086 | 2.1094 | 4.8729 | 0.6129 | 4.8729 | 4.8729 | — |
| `eval` | **`multi`** | Median (4 seed) | **0.8837** | **0.5034** | **0.8267** | **1.3900** | **0.2106** | **0.9610** | **1.1184** | — |

### 3. Bảng chi phí cảnh báo phanh (`multi`, `cost = 4 × bỏ sót + báo giả`)

| Split | `p*` | Số seed cảnh báo đúng (`warned` / 4) | Tổng `false_alarms` (lần) | `fa_per_min` trung bình (lần/phút) | `lead` từng seed (s) | `cost` trung bình (Mean) |
|---|---:|---:|---:|---:|---|---:|
| `tuning` | 0.05 | 4 / 4 | 36 | 15.0000 | `[0.65, 2.20, 0.20, 3.05]` | 9.00 |
| `tuning` | 0.10 | 4 / 4 | 7 | 2.9167 | `[0.15, 0.20, 0.20, 0.55]` | 1.75 |
| `tuning` | 0.20 | 4 / 4 | 6 | 2.5000 | `[0.15, 0.20, 0.20, 0.05]` | 1.50 |
| `tuning` | **0.30** | **4 / 4** | **5** | **2.0833** | `[0.15, 0.20, 0.20, 0.05]` | **1.25** |
| `tuning` | 0.50 | 1 / 4 | 5 | 2.0833 | `[0.15, None, None, None]` | 4.25 |
| `eval` | **0.30** | 3 / 4 | 17 | 7.0833 | `[None, 0.00, 0.15, 0.05]` | 5.25 |

### 4. Phân tích quỹ đạo, `brier-minFDE`, ngưỡng `p*` và đối chiếu `predict B`
- **Vì sao `multi` vượt trội `cv` và `ctrv`?** Trên `tuning` (trung bình 4 seed), `multi` đạt `FDE@6s = 1.3289 m` và `ADE = 0.8373 m`, giảm lần lượt `45.3%` và `41.6%` so với `cv` (`2.4312 m` và `1.4329 m`), và giảm `73.0%` so với `ctrv` (`4.9649 m`). Trên `eval` (trung vị 4 seed), `multi` giữ `FDE@6s = 1.3900 m` (đạt chuẩn `≤ 1.775 m` của verifier). Nguyên nhân:
  1. `ctrv` lấy tốc độ quay tức thời $\hat{\omega}$ từ nhiễu vận tốc EKF và ngoại suy cung tròn — chỉ một $\hat{\omega}$ nhỏ do nhiễu tracker cũng khiến điểm cuối 6 s lệch ngang hàng mét (`FDE@6s = 4.9649 m` trên `tuning`).
  2. `cv` kéo dài chuyển động ngang hiện tại theo đường thẳng: khi xe cắt làn (`id 2`) hoặc xe tải rời làn (`id 1`) đang ở giữa quá trình chuyển làn, `cv` đi xuyên ra ngoài mép đường thay vì hội tụ về tâm làn đích.
  3. `predict_multimodal` dùng tọa độ Frenet `(s, d)` kết hợp hàm smoothstep bậc 5 hội tụ về đúng tâm làn đích (`road.lane_d`), bám hình học mặt đường.
- **Đối chiếu `min_fde6` với `brier_min_fde6`, quy ước số mode và `FDE@6s`:** Trên `eval` (trung bình 4 seed), `multi` đạt `min_fde6 = 0.9970 m` thấp hơn `FDE@6s = 1.4321 m` (của mode xác suất cao nhất), còn `brier_min_fde6 = 1.1578 m` cộng thêm phạt xác suất $(1 - p_{\text{best}})^2 \approx 0.1608$. Khoảng chênh giữa `min_fde6` và `FDE@6s` cho thấy **ở một số thời điểm đầu quá trình chuyển làn, mode đúng đã có quỹ đạo gần nhất nhưng chưa được gán xác suất cao nhất**, do mô hình xác suất thủ công dựa vào `prior=(0.8, 0.1, 0.1)` và vận tốc ngang tức thời `vd` (Gaussian $\mu \in \{0, \pm 0.6\}\text{ m/s}$, $\sigma_{v_d} = 0.4\text{ m/s}$). Nếu chỉ nhìn `min_fde6` (tốt nhất trong 3 mode) mà bỏ qua `brier_min_fde6`, ta sẽ bỏ sót lỗi hiệu chỉnh xác suất (calibration) khiến mode chuyển làn bị đánh giá thấp xác suất lúc mới chớm đánh lái. Lưu ý theo quy ước so sánh: các chỉ số `min_fde6` và `brier_min_fde6` ở đây tính cho **`M = 3` mode tại horizon `6 s`**, nên không thể so trực tiếp với các mô hình `M = 6` (như chuẩn Argoverse 2 trong `docs/READING.md`) khi chưa đồng nhất số mode và horizon.
- **So sánh `p* = 0.3` chọn trên `tuning` với mốc `0.2`, điều kiện cảnh báo đúng và đối chiếu `ADE` với chi phí phanh:**
  - Theo hàm mục tiêu trên `tuning` (`choose_b`), ngưỡng `p* = 0.3` đạt chi phí thấp nhất (`1.25`), thắng mốc `p* = 0.2` (`1.50`) nhờ giữ nguyên `4/4` cảnh báo đúng trong khi giảm tổng báo động giả trên 4 seed từ `6` xuống `5` (`fa_per_min` từ `2.50` xuống `2.08` lần/phút).
  - Luật phanh trong `experiments.py` (`warnings` & `brake_metrics`) chỉ tính **cảnh báo đúng** khi: (1) track đã ghép với xe cắt làn `id 2`, (2) xe chưa nằm sẵn trong làn ego (`|d - dc| > 1.85 m`), (3) một mode có $p \ge p^*$ đi vào hành lang ego trong `3.0 s` tới với `TTC < 3.0 s`, và (4) thời điểm phát cảnh báo nằm trong cửa sổ `[t_intrusion - 3.5 s, t_intrusion]`.
  - Về mặt ý nghĩa quyết định: **`ADE`** đo sai số hình học trung bình của mode có xác suất cao nhất trên **toàn bộ xe và mọi mốc thời gian**, còn **chi phí cảnh báo phanh (`4 × bỏ sót + báo giả`)** phản ánh **quyết định an toàn ở đuôi phân phối** đối với sự kiện hiếm gặp (xe `id 2` cắt làn) và phụ thuộc trực tiếp vào việc xác suất mode đổi làn có vượt ngưỡng $p^*$ kịp thời hay không. Vì vậy, dù `multi` đạt `ADE` và `FDE@6s` rất tốt trên `eval` (trung vị `0.8837 m` và `1.3900 m`), sai số hiệu chỉnh xác suất cộng với lỗi cảm biến chưa sửa vẫn khiến chi phí phanh tăng từ `1.25` (`tuning`) lên `5.25` (`eval`, bỏ sót `1/4` seed và `17` báo giả).
  - Khi nâng $p^*$ lên quá cao (`0.5`), độ nhạy sụt giảm nghiêm trọng (`3/4` seed trên `tuning` bị bỏ sót, `cost` nhảy lên `4.25`). Ngược lại, khi sang `eval` (với `p* = 0.3` và chưa sửa lỗi cảm biến), lỗi ẩn làm quỹ đạo bị nhiễu/trễ khiến `p* = 0.3` bỏ sót 1 seed (`cost` trung bình `eval = 5.25`, `lead` ngắn `[None, 0.00, 0.15, 0.05]`). Điều này phản ánh xác suất thủ công chưa hiệu chỉnh tối ưu trên dữ liệu có lỗi: xác suất mode chuyển làn thường chỉ vượt `0.3` rất sát thời điểm xe chạm vạch làn (`lead = 0.05–0.20 s`), khiến ranh giới `0.3` dễ mong manh trước nhiễu.
- **Đối chiếu `predict B`:** Dự đoán đúng ý đầu (`multi` giảm mạnh `FDE@6s` và `miss_rate` so với `cv`/`ctrv`). Ý hai đoán `p*` tối ưu quanh `0.1–0.2`, thực tế trên `tuning` chọn `p* = 0.3` (chi phí `1.25` vs `1.50` ở `0.2` và `1.75` ở `0.1`) — sát vùng trung bình-thấp nhưng nhỉnh hơn `0.2` một bậc do `prior` giữ làn `0.8` vẫn cho phép mode chuyển làn vượt `0.3` khi $|v_d|$ đủ lớn và lọc bớt được 1 báo giả.

---

## C · Chẩn đoán

### 1. Dự đoán ban đầu và dấu vết trước `reveal`
- **Thời điểm ghi nhận `predict C`:** `2026-12-10T20:57:27.786453+07:00` (`sha = dc59622f3e20`).
- **Nguyên văn dự đoán:**
  > *"Loi cam bien lam tang NIS va gay lech white-noise cua innovation LOO sau onset 10s; refine_tau se giam RMSE cho loi latency."*
- **Dấu vết khóa chẩn đoán:**
  - Commit trước `reveal`: `2ca1715` (`solution_sha = e8f8f663c6a5`).
  - Thời điểm chạy `diagnose` (trên `eval`, chưa mở nhãn): `2026-12-10T21:15:30.587196+07:00`.
  - Thời điểm chạy `reveal` (mở ground truth `eval`): `2026-12-10T21:20:52.720498+07:00` (muộn hơn `diagnose` ~5 phút 22 giây, hợp lệ).

### 2. Bảng đối chiếu `eval` trong `results/C.csv` (4 seed `eval`, `refine_tau = False`, `lag = 0.0 s`)

| Seed `eval` | Ground truth (`reveal`) | Chẩn đoán (`diagnose`) | `correct` | `onset_error` (s) | `pre_rmse_pos` → `rmse_pos` (m) | `pre_nis_mean` → `nis_mean` | `pre_nis_in_band` → `nis_in_band` | `pre_nees_in_band` → `nees_in_band` | `pre_mota` → `mota` | `pre_HOTA` → `HOTA` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `17636047261829313498` | `radar` `latency` (`0.40 s`) @ `8.27 s` | `radar` `latency` (`0.338 s`) @ `8.25 s` | **True** | **0.02** | 0.8193 → **0.6549** | 1.1446 → **0.9685** | 0.9571 → 0.9564 | 0.4266 → **0.6995** | 0.6100 → **0.8836** | 0.5667 → **0.7136** |
| `147115446468906383` | `lidar` `bias` (`dx=1.6, dy=-1.0 m`) @ `10.73 s` | `lidar` `bias` (`[1.524, -0.977, 0] m`) @ `10.80 s` | **True** | **0.07** | 0.8331 → **0.7027** | 1.0833 → 1.0903 | 0.9554 → 0.9562 | 0.6528 → **0.7195** | 0.7186 → **0.8267** | 0.5834 → **0.6563** |
| `16656064308750924528` | `radar` `dropout` (`3 cửa sổ`) @ `8.40 s` | `radar` `dropout` @ `8.35 s` | **True** | **0.05** | 0.6630 → 0.6630 | 1.0559 → 1.0559 | 0.9603 → 0.9603 | 0.7320 → 0.7320 | 0.7511 → 0.7511 | 0.6292 → 0.6292 |
| `2837111041135061544` | `lidar` `dropout` (`3 cửa sổ`) @ `11.80 s` | `lidar` `dropout` @ `11.70 s` | **True** | **0.10** | 0.5692 → 0.5692 | 1.0178 → 1.0178 | 0.9619 → 0.9619 | 0.7880 → 0.7880 | 0.9554 → 0.9554 | 0.7664 → 0.7664 |

- **Tổng hợp trung vị trên `eval` sau sửa (`experiments.aggregate`):** `diagnosis_accuracy = 1.00` (**4/4 đúng**), `rmse_pos = 0.6589 m` (giảm từ `pre_rmse_pos` trung vị `0.7412 m`), `mota = 0.8552` (tăng từ `0.7348`), `HOTA = 0.6850` (tăng từ `0.6063`), `IDF1 = 0.8347`, `nis_mean = 1.0369`, `nis_in_band = 0.9584`, `nees_in_band = 0.7257`.
- **Quan sát trên từng seed `eval`:**
  - Ở seed `radar latency` (`17636047261829313498`), khi áp bản sửa lùi timestamp đi `0.338 s` từ mốc `8.25 s`, `rmse_pos` giảm `20.1%` (`0.8193 → 0.6549 m`), `mota` tăng mạnh `+0.2736` (`0.6100 → 0.8836`), `HOTA` tăng `+0.1469` (`0.5667 → 0.7136`) và `nees_in_band` tăng từ `0.4266` lên `0.6995`.
  - Ở seed `lidar bias` (`147115446468906383`), trừ vector bias ước lượng `[1.524, -0.977] m` (rất sát truth `[1.60, -1.00] m`) làm `rmse_pos` giảm `15.7%` (`0.8331 → 0.7027 m`), `mota` tăng `+0.1081` (`0.7186 → 0.8267`), `HOTA` tăng `+0.0729`.
  - Ở 2 seed `dropout`, cảm biến bị mất dữ liệu từng đợt nên `run_fixed` không áp sửa và giữ nguyên tracker gốc (nhưng chẩn đoán `sensor`, `type`, `onset` vẫn chính xác với `onset_error` chỉ `0.05 s` và `0.10 s`).

### 3. Giải thích cơ chế LOO, GLR, độ trắng và giới hạn `dropout`
- **Cơ chế bỏ-một-cảm-biến (LOO) và định vị lỗi trong code:**
  - Hàm `loo_innovations` trong [scaffold.py](../../src/av/av_lab/scaffold.py#L321-L339) chạy `Tracker(passive=(code,))` lần lượt cho từng cảm biến `code ∈ {0, 1, 2}`: tracker chỉ cập nhật trạng thái từ **2 cảm biến còn lại**, đồng thời mở cổng rộng `monitor_gate = 60.0` (dòng 80, 179) để **giám sát thụ động** cảm biến đang xét mà không để cảm biến lỗi kéo lệch trạng thái track. Nhờ vậy hai cảm biến lành không bị "vạ lây", còn innovation `nu` của cảm biến lỗi bộc lộ trực tiếp sai lệch (hằng số với `bias`, hoặc tỉ lệ với đạo hàm thời gian `g` qua `time_derivative` ở dòng 309–318 với `latency`).
  - Hàm `diagnose` trong [solution.py](../../src/av/av_lab/solution.py#L470-L602) kiểm tra khoảng trống `> 1.0 s` (kể cả khoảng trống ở cuối kịch bản) cho `dropout`, rồi dùng tổng tích lũy ngược tính thống kê GLR trên `nn = nu / sd` và `gn = g / sd` để tìm chỉ số bắt đầu (`onset`) tối ưu cho `bias` ($T_{\text{bias}} = \|\sum \text{nn}\|^2 / n$) và `latency` ($T_{\text{lat}} = (\sum \text{gn}\cdot\text{nn})^2 / \sum\|\text{gn}\|^2$ với điều kiện $0.1 < \hat{\tau} < 1.0\text{ s}$). Nhờ nâng ngưỡng lọc nhiễu (`thr_lat = 80.0`, `thr_bias = 120.0`), toàn bộ seed sạch và 2 seed `dropout` trên `eval` không còn ứng viên `bias` giả lọt vào danh sách.
  - Chuỗi innovation khi chưa lỗi phải có phân phối nhất quán (kiểm tra bởi `nis_statistic` tại dòng 172–178 và `nis_consistency` tại dòng 181–209) và là nhiễu trắng không tự tương quan (`innovation_whiteness` tại dòng 212–241); khi lỗi xuất hiện sau `onset`, giá trị trung bình khác 0 hoặc tương quan theo `g` làm tự tương quan vượt biên $\pm 1.96/\sqrt{N}$.
  - Với giả thuyết `latency`, khi `refine_tau=True`, `run_fixed` ([scaffold.py#L391-L392](../../src/av/av_lab/scaffold.py#L391-L392)) gọi `estimate_time_offset` ([solution.py#L281-L315](../../src/av/av_lab/solution.py#L281-L315)) trên lưới `nis_scan_runner` ([scaffold.py#L342-L353](../../src/av/av_lab/scaffold.py#L342-L353)) để tinh chỉnh $\hat{\tau}$ bằng nội suy parabol.
- **Ghi nhận lỗi/sai lệch trên `tuning` và lý do chọn `refine_tau = False`:**
  - Trên `tuning` seed `15884099808042902014` (`camera bias`, `onset = 10.0 s`), `diagnose` đoán đúng `camera bias` nhưng `onset = 27.05 s` (`onset_error = 17.05 s`), vì trong `FusionNight` lỗi `camera bias` nhân `range_scale = 1.12` theo tầm xa $r$, nên chỉ khi có mục tiêu đủ gần/đủ nhiều mẫu sau giây 27 thống kê GLR mới đạt cực đại vượt trội; cũng vì `onset` muộn nên khi `refine_tau = False`, `run_fixed` tình cờ thử thêm giả thuyết phụ `camera latency` (`fit_score` thấp hơn trên đoạn cuối) làm `rmse_pos` của `refine_tau=False` (`0.7309 m`) thấp hơn `refine_tau=True` (`0.8225 m`). Kết hợp với seed `camera latency` (`859082183386775526`) chỉ hơn nhẹ khi bật `refine_tau` (`0.8582` vs `0.8740 m`), trung bình `rmse_pos` của `refine_tau=False` trên 4 seed `tuning` (`0.7142 m`) thấp hơn `refine_tau=True` (`0.7332 m`), nên `choose` chọn `refine_tau = False`.
  - Vì `refine_tau = False`, ở seed `eval` `radar latency` (`17636047261829313498`), bộ sửa dùng trực tiếp $\hat{\tau} = 0.338\text{ s}$ từ phép xấp xỉ tuyến tính bậc nhất trong `diagnose` thay vì quét phi tuyến bằng `estimate_time_offset` (truth là `0.40 s`), tuy vậy vẫn đã kéo `rmse_pos` giảm `20.1%` và `mota` tăng `+0.2736`.
- **Giới hạn của cơ chế `coast` và `gating` khi xảy ra `dropout`:**
  1. Trong `Tracker.prune` ([scaffold.py#L223](../../src/av/av_lab/scaffold.py#L223)), track đã xác nhận chỉ được phép **coast tối đa `max_coast = 1.5 s`** không có cập nhật (hoặc bị xóa nếu phương sai vị trí `P[i, 0, 0] > 100.0`). Khi `dropout` kéo dài `2.2–3.0 s` như trong `FusionNight`, nếu không còn cảm biến nào khác nhìn thấy vật thể (ví dụ xe bị che khuất với Camera/LiDAR và Radar rơi vào cửa sổ `dropout`, hoặc vùng ngoài tầm Camera `> 60 m`), track sẽ bị xóa hẳn trước khi cảm biến phục hồi, tạo `FN` và `IDSW` khi khởi tạo lại track mới — lỗi mất dữ liệu này không thể bù bằng `fix_from` như `bias`/`latency`.
  2. Ngay cả khi cảm biến có mặt, **cổng `gating` $\chi^2(0.99)$ (`gates = {0: 9.21, 1: 11.34, 2: 9.21}`)** cắt cụt đuôi phải phân phối innovation (loại các phép đo có $d^2 > \text{gate}$), làm `nis_mean` quan sát được có xu hướng **lệch thấp** so với lý thuyết và dễ bỏ sót các gói đo có sai số lớn ở biên cửa sổ lỗi.
- **Đối chiếu `predict C`:** Đúng hoàn toàn về cơ chế (LOO phát hiện đúng `4/4` lỗi trên cả `tuning` và `eval`, `nis_mean` giảm về gần `1.0` và `mota`/`rmse_pos` cải thiện mạnh ở các lỗi sửa được). Tuy nhiên phần dự đoán `refine_tau` giúp giảm `RMSE` lại cho kết quả ngược trên `tuning` do hiệu ứng phụ từ seed `camera bias` có `onset` trễ khiến `choose` chọn `refine_tau = False`.

---

## Giới hạn và tái lập

### 1. Ba giới hạn kèm điều kiện áp dụng

1. **Khoảng cách mô phỏng–thực tế (Sim-to-Real) về nhiễu Radar (`FusionNight` vs Continental ARS408-21):**
   - *So sánh số liệu & đơn vị:* Trong `FusionNight` (`avsim/sensors.py` & `scaffold.py`), radar trả về tâm vật thể mức đối tượng (object-level) trong tầm `r < 120 m`, góc nhìn phẳng `±35°`, với độ lệch chuẩn danh định khi không bị che khuất (`o < 0.5`): $\sigma_r = 0.25 + 0.004r\text{ m}$ (tại $r = 50\text{ m}$ là `0.45 m`, `NOISE_TUNED` nhân `1.1` thành `0.495 m`), $\sigma_{\text{bearing}} = 0.025(1 + 0.1\cdot\text{rain})\text{ rad}$ (`0.0275 rad ≈ 1.58°` khi `rain=1`), $\sigma_{\dot{r}} = 0.12\text{ m/s}$. Ngược lại, theo datasheet **Continental ARS408-21** (đo mục tiêu điểm, chưa qua tracking, điều kiện chuẩn), radar 77 GHz phân tách hai vùng ăng-ten: **Far Range** (`0.20–250 m`, FOV `±9.0°`) có độ chính xác khoảng cách `±0.40 m` và góc `±0.1°` (`≈ 0.00175 rad`); **Near Range** (`0.20–70/100 m`, FOV `±60°`) có độ chính xác khoảng cách `±0.10 m` nhưng độ chính xác góc suy giảm mạnh theo góc lệch (`±0.3°` tại `0°`, `±1.0°` tại `±45°`, `±5.0°` tại `±60°`), còn độ chính xác vận tốc đạt `±0.1 km/h` (`≈ ±0.028 m/s`).
   - *Điều kiện áp dụng:* Không thể mang trực tiếp `NOISE_TUNED` hay giả định FOV phẳng `±35°` từ `FusionNight` sang xe thật dùng ARS408-21, vì cảm biến thật có **nhiễu góc phụ thuộc mạnh vào góc lệch phương vị** ở vùng gần, **sai số vận tốc nhỏ hơn ~4 lần** nhưng phải xử lý **nhiễu đa điểm/clutter kim loại, đa đường (multipath) và phân giải mục tiêu (`0.39–1.79 m`)** thay vì nhận sẵn một điểm tâm Gaussian độc lập.
2. **Mô hình động học CV và dự đoán đa mode độc lập theo làn (so với MTR / QCNet / Wayformer):**
   - *Phân tích:* EKF dùng mô hình `CV` (`cv_transition`) và `predict_multimodal` tách riêng từng xe theo hình học làn (`road.project`) với `prior` cố định `(0.8, 0.1, 0.1)` dựa trên `vd` tức thời, **bỏ qua tương tác giữa các xe** (ví dụ xe cắt làn `id 2` nhường hay chen trước xe tải `id 1`) và giả định vận tốc dọc $v_s$ không đổi. Như `docs/READING.md` chỉ ra với **MTR** (truy vấn theo ý định), **QCNet** (ngữ cảnh theo tác nhân) và **Wayformer** (hợp nhất đa ngữ cảnh bằng attention), các mô hình học trên tập dữ liệu thực như Argoverse 2 mô hình hóa trực tiếp tương tác đa tác nhân và độ bất định đa mode có điều kiện.
   - *Điều kiện áp dụng:* Kết quả `FDE@6s ≈ 1.39 m` của `multi` chỉ áp dụng cho kịch bản đường thẳng/cong nhẹ có làn rõ ràng và xe giữ tốc độ gần đều; ở giao lộ, vòng xuyến hoặc kẹt xe phanh gấp, phương pháp thủ công này sẽ mất hiệu lực.
3. **Giả định Ego Odometry không nhiễu và lỗi đơn cảm biến trong chẩn đoán LOO:**
   - *Phân tích:* `FusionNight` giả định `ego` (`x, y, yaw, v`) hoàn toàn sạch nhiễu, và `loo_innovations` giả định tại một thời điểm **tối đa chỉ có 1 cảm biến bị lỗi** để 2 cảm biến còn lại dựng được track tham chiếu tin cậy.
   - *Điều kiện áp dụng:* Nếu 2 cảm biến lỗi đồng thời hoặc cảm biến quán tính/GNSS của xe ego bị trôi (làm `eyaw` lệch), track tham chiếu LOO sẽ lệch theo và `diagnose` có thể gán nhầm cảm biến lỗi hoặc ước lượng sai `bias`/`latency`.

### 2. Lệnh tái lập và kết quả `verify.py`
```powershell
cd src/av
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe verify.py --mssv 2A202604091 --rerun
```

Kết quả chạy thực tế `verify.py --mssv 2A202604091 --rerun` (0 FAIL, 0 WARN):
```text
[PASS] Ngưỡng NIS/dof — 1.03685 / [0.6, 1.6]
[PASS] Ngưỡng rmse_pos — 0.65895 / ≤ 0.894
[PASS] Ngưỡng mota — 0.85515 / ≥ 0.677
[PASS] Ngưỡng HOTA — 0.68499 / ≥ 0.56
[PASS] Ngưỡng IDF1 — 0.83467 / ≥ 0.703
[PASS] Ngưỡng nis_in_band — 0.95838 / ≥ 0.762
[PASS] Ngưỡng nees_in_band — 0.72574 / ≥ 0.54
[PASS] Ngưỡng fde6 — 1.38995 / ≤ 1.775
[PASS] Ngưỡng diagnosis_accuracy — 1.00000 / ≥ 0.75
...
[PASS] Nhật ký diagnose trước reveal
[PASS] Commit chẩn đoán trước reveal
[PASS] pytest TODO; bonus được skip — 30 passed, 1 skipped in 120.60s (0:02:00)
[PASS] Chạy lại TN A, dung sai 0.0001
[PASS] Chạy lại TN B, dung sai 0.0001
[PASS] Chạy lại TN C, dung sai 0.0001
[PASS] Chạy lại diagnose không dùng ground truth
60/60 mục PASS
```

### 3. Bằng chứng Bonus (+9 điểm kỹ thuật + 2 điểm trình bày bằng chứng; trần +10 theo rubric)

Toàn bộ 3 hàm bonus trong [solution.py](../../src/av/av_lab/solution.py) đều đã cài đặt hoàn chỉnh và đạt PASS trong `pytest -q tests` (`30 passed, 1 skipped` — mục `1 skipped` là test đối chiếu ngoại bộ `test_hota_matches_track4_original_at_every_alpha` cần biến môi trường `TRACK4_SIM`, không phải test bonus):

1. **B1 · `ci_fuse` ([solution.py#L606-L638](../../src/av/av_lab/solution.py#L606-L638), +3đ):**
   - Hợp nhất hai ước lượng có tương quan chéo chưa biết bằng Covariance Intersection quét lưới `n_grid = 101` cực tiểu hóa $\text{trace}(P)$.
   - Kiểm chứng định lượng trên cặp kiểm thử `xa = [0, 0], Pa = diag(1, 4)` và `xb = [1, 1], Pb = diag(4, 1)`: chọn $\omega^* = 0.5000$, cho ước lượng `x = [0.2, 0.8]` với $\text{trace}(P) = 3.2000 \le \min(5.0, 5.0)$ và $P \succeq P_{\text{KF}}$ (`test_bonus_covariance_intersection_is_consistent` PASS).
2. **B2 · `oosm_reprocess` ([solution.py#L641-L668](../../src/av/av_lab/solution.py#L641-L668), +3đ):**
   - Xử lý phép đo đến muộn (Out-of-Sequence Measurement) bằng cách kiểm tra điều kiện `t_scan < history[-1][0]` (ném `ValueError` nếu không hợp lệ), khôi phục bản sao `snapshot` trước thời điểm `t_scan`, chèn gói đo vào đúng thứ tự thời gian và chạy lại `predict`/`update` tới hiện tại.
   - Kiểm chứng định lượng: chèn gói ở `t = 0.15 s` vào lịch sử `[0.1, 0.2, 0.3]` tạo đúng chuỗi cập nhật `[0.1, 0.15, 0.2, 0.3]` và `new_history` đồng bộ (`test_bonus_oosm_reprocess_inserts_late_scan_in_order` PASS).
3. **B3 · `cusum` ([solution.py#L671-L693](../../src/av/av_lab/solution.py#L671-L693), +3đ):**
   - Bộ phát hiện thay đổi tuần tự CUSUM một phía $g_k = \max(0, g_{k-1} + s_k - \nu)$ với `nu = 1.5`, ngưỡng `h = 4.5`.
   - Kiểm chứng định lượng: trên chuỗi bước nhảy `50` mẫu `1.0` nối tiếp `20` mẫu `3.0`, toàn bộ `50` bước đầu có `max(g[:50]) = 0.0` (không báo giả), và kích hoạt báo động đúng tại `alarm_index = 53` với `g[53] = 6.0 > 4.5` (`test_bonus_cusum_alarms_after_shift` PASS).
