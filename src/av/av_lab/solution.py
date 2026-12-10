"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    return np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    q = float(sigma_a) ** 2
    p = q * dt**4 / 4.0
    c = q * dt**3 / 2.0
    v = q * dt**2

    return np.array([
        [p,   0.0, c,   0.0],
        [0.0, p,   0.0, c  ],
        [c,   0.0, v,   0.0],
        [0.0, c,   0.0, v  ],
    ], dtype=float)
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = x4
    ex, ey, eyaw, evx, evy = ego
    dx = x - ex
    dy = y - ey
    r = math.hypot(dx, dy)
    r_safe = max(r, 1e-6)
    bearing = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((vx - evx) * dx + (vy - evy) * dy) / r_safe
    return np.array([r, bearing, rr], dtype=float)[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = x4
    ex, ey, _, evx, evy = ego
    dx = x - ex
    dy = y - ey
    dvx = vx - evx
    dvy = vy - evy
    r = max(math.hypot(dx, dy), 1e-6)
    r2 = r * r
    H = np.zeros((m, 4), dtype=float)
    H[0] = [dx / r, dy / r, 0.0, 0.0]
    H[1] = [-dy / r2, dx / r2, 0.0, 0.0]
    if m >= 3:
        rr = (dvx * dx + dvy * dy) / r
        H[2] = [
            (dvx - rr * (dx / r)) / r,
            (dvy - rr * (dy / r)) / r,
            dx / r,
            dy / r,
        ]
    return H
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)

    nu = (z - z_hat).astype(float, copy=True)
    if angle_index is not None:
        nu[angle_index] = float(wrap_angle(nu[angle_index]))

    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, H @ P.T).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x), dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    arr = np.asarray(nis, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    n = int(arr.size)
    if n == 0:
        mean = mean_per_dof = frac_inside = float("nan")
    else:
        mean = float(np.mean(arr))
        mean_per_dof = float(mean / dof)
        frac_inside = float(np.mean((arr >= lo) & (arr <= hi)))
    return {
        "mean": mean,
        "mean_per_dof": mean_per_dof,
        "lo": lo,
        "hi": hi,
        "frac_inside": frac_inside,
        "n": n,
    }
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    arr = np.asarray(nu, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    rho = np.zeros(max_lag, dtype=float)
    if n > 0:
        e = arr - np.mean(arr)
        denom = float(np.dot(e, e))
        if denom > 0.0:
            for k in range(1, max_lag + 1):
                if k < n:
                    rho[k - 1] = float(np.dot(e[:-k], e[k:]) / denom)
        bound = 1.96 / math.sqrt(n)
        n_outside = int(np.sum(np.abs(rho) > bound))
    else:
        bound = float("nan")
        n_outside = 0
    white = bool(n_outside < math.ceil(0.2 * max_lag))
    return {"rho": rho, "bound": bound, "n_outside": n_outside, "white": white}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, dtype=float)
    n_tracks, n_meas = cost.shape
    if n_tracks == 0 or n_meas == 0:
        return [], list(range(n_tracks)), list(range(n_meas))
    valid = np.isfinite(cost) & (cost <= gate)
    if not np.any(valid):
        return [], list(range(n_tracks)), list(range(n_meas))

    max_valid = float(np.max(cost[valid]))
    penalty = (max(max_valid, 1.0) + 1.0) * (min(n_tracks, n_meas) + 1) + 1e3
    work = np.where(valid, cost, penalty)
    rows, cols = hungarian_numpy(work)

    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]
    matched_t = {r for r, _ in pairs}
    matched_m = {c for _, c in pairs}
    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_t]
    unmatched_meas = [j for j in range(n_meas) if j not in matched_m]
    return pairs, unmatched_tracks, unmatched_meas
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    if taus is None:
        taus = np.round(np.arange(0.0, 0.6001, 0.05), 6)
    else:
        taus = np.asarray(taus, dtype=float)
    scores = np.empty(len(taus), dtype=float)
    for i, tau in enumerate(taus):
        vals = np.asarray(run(float(tau)), dtype=float).ravel()
        vals = vals[np.isfinite(vals)]
        scores[i] = float(np.mean(vals)) if vals.size > 0 else float("inf")

    idx = int(np.argmin(scores))
    tau_hat = float(taus[idx])
    if 0 < idx < len(taus) - 1 and np.all(np.isfinite(scores[idx - 1 : idx + 2])):
        a, b, _ = np.polyfit(taus[idx - 1 : idx + 2], scores[idx - 1 : idx + 2], 2)
        if a > 1e-12:
            tau_hat = float(np.clip(-b / (2.0 * a), taus[idx - 1], taus[idx + 1]))
    return {"tau": tau_hat, "taus": taus, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x, y, vx, vy = np.asarray(x4, dtype=float)
    ts = np.asarray(times, dtype=float)
    return np.stack([x + vx * ts, y + vy * ts], axis=1)
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    vel = np.asarray(vel_hist, dtype=float).reshape(-1, 2)
    step = max(1, int(round(window / dt)))
    if len(vel) <= step:
        return 0.0
    v_now = vel[-1]
    v_prev = vel[-1 - step]
    if math.hypot(v_now[0], v_now[1]) < 1.0 or math.hypot(v_prev[0], v_prev[1]) < 1.0:
        return 0.0
    dpsi = float(wrap_angle(math.atan2(v_now[1], v_now[0]) - math.atan2(v_prev[1], v_prev[0])))
    return float(dpsi / (step * dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x, y, vx, vy = np.asarray(x4, dtype=float)
    ts = np.asarray(times, dtype=float)
    if abs(omega) < 1e-12:
        return predict_cv(x4, ts)

    v = math.hypot(vx, vy)
    yaw0 = math.atan2(vy, vx)
    order = np.argsort(ts)
    out = np.zeros((len(ts), 2), dtype=float)
    px, py, t_cur = float(x), float(y), 0.0
    for idx in order:
        t_target = float(ts[idx])
        if t_target > t_cur:
            dt_seg = t_target - t_cur
            n_steps = max(1, int(math.ceil(dt_seg / 0.05 - 1e-12)))
            h = dt_seg / n_steps
            t_mid = t_cur + (np.arange(n_steps) + 0.5) * h
            if math.isinf(tau):
                yaws = yaw0 + omega * t_mid
            else:
                yaws = yaw0 + omega * tau * (1.0 - np.exp(-t_mid / tau))
            px += float(np.sum(np.cos(yaws)) * v * h)
            py += float(np.sum(np.sin(yaws)) * v * h)
            t_cur = t_target
        out[idx] = [px, py]
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x, y, vx, vy = np.asarray(x4, dtype=float)
    ts = np.asarray(times, dtype=float)
    s0, d0, ryaw = road.project(x, y)
    vs = vx * math.cos(ryaw) + vy * math.sin(ryaw)
    vd = -vx * math.sin(ryaw) + vy * math.cos(ryaw)
    cur_lane = int(road.lane_index(d0))
    s_t = s0 + vs * ts

    def lane_traj(target_lane: int, T: float) -> np.ndarray:
        d_target = float(road.lane_d(target_lane))
        u = np.minimum(ts / T, 1.0)
        w = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
        d_t = d0 + (d_target - d0) * w
        wx, wy, _ = road.to_xy(s_t, d_t)
        return np.stack([wx, wy], axis=1)

    m0 = lane_traj(cur_lane, 2.0)
    specs = (
        (cur_lane, 2.0, 0.0),
        (cur_lane + 1, t_change, +v_lat),
        (cur_lane - 1, t_change, -v_lat),
    )
    modes = np.zeros((3, len(ts), 2), dtype=float)
    weights = np.zeros(3, dtype=float)
    for m_idx, (lane_idx, T, mu_vd) in enumerate(specs):
        if 0 <= lane_idx < road.lanes:
            modes[m_idx] = m0 if m_idx == 0 else lane_traj(lane_idx, T)
            weights[m_idx] = float(prior[m_idx]) * math.exp(-0.5 * ((vd - mu_vd) / sigma_vd) ** 2)
        else:
            modes[m_idx] = m0
            weights[m_idx] = 0.0

    w_sum = float(weights.sum())
    prob = weights / w_sum if w_sum > 0.0 else np.array([1.0, 0.0, 0.0], dtype=float)
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, dtype=float)
    prob = np.asarray(prob, dtype=float)
    gt = np.asarray(gt, dtype=float)
    fde = np.linalg.norm(modes[:, -1, :] - gt[-1, :], axis=1)
    best = int(np.argmin(fde))
    min_fde = float(fde[best])
    brier = float(min_fde + (1.0 - float(prob[best])) ** 2)
    return {"min_fde": min_fde, "best": best, "brier_min_fde": brier}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    sensor_names = ("lidar", "radar", "camera")
    candidates = []

    # 1. Dropout detection
    t_all = np.asarray(meas.get("t", []), dtype=float)
    s_all = np.asarray(meas.get("sensor", []), dtype=int)
    if t_all.size > 0:
        t_end = float(np.max(t_all))
        for code in (0, 1, 2):
            ts = np.sort(t_all[s_all == code])
            if ts.size == 0:
                continue
            big_gaps = []
            if ts.size > 1:
                diffs = np.diff(ts)
                for idx in np.nonzero(diffs > 1.0)[0]:
                    big_gaps.append((float(ts[idx]), float(diffs[idx])))
            if t_end - float(ts[-1]) > 1.0:
                big_gaps.append((float(ts[-1]), float(t_end - ts[-1])))
            if big_gaps:
                candidates.append({
                    "sensor": sensor_names[code],
                    "type": "dropout",
                    "onset": big_gaps[0][0],
                    "score": float(sum(gap for _, gap in big_gaps)),
                    "code": code,
                    "estimate": None,
                })

    # 2. Bias & Latency GLR detection on LOO innovations
    thr_lat = 80.0
    thr_bias = {2: 120.0, 3: 120.0}
    for code in (0, 1, 2):
        r = (rows or {}).get(code)
        if not r or len(r["t"]) < 5:
            continue
        t = np.asarray(r["t"], dtype=float)
        nu = np.asarray(r["nu"], dtype=float)
        sd = np.asarray(r["sd"], dtype=float)
        g = np.asarray(r["g"], dtype=float)
        N, m = nu.shape
        min_n = min(15, N)
        sd_safe = np.maximum(sd, 1e-6)
        nn = nu / sd_safe
        gn = g / sd_safe

        S_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        n_tail = np.arange(N, 0, -1, dtype=float)
        S_gn_nn = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        S_gn2 = np.cumsum(np.sum(gn * gn, axis=1)[::-1])[::-1]
        valid_tail = n_tail >= min_n

        # Bias GLR
        T_bias = np.where(valid_tail, np.sum(S_nn * S_nn, axis=1) / n_tail, 0.0)
        ib = int(np.argmax(T_bias))
        score_b = float(T_bias[ib] / thr_bias.get(m, 25.0))
        if score_b > 1.0:
            nu_tail = nu[ib:]
            if code == 2 and "z_hat" in r and len(r["z_hat"]) == N:
                zh_r = np.asarray(r["z_hat"], dtype=float)[ib:, 0]
                obs_r = zh_r + nu_tail[:, 0]
                denom_r = float(np.dot(zh_r, zh_r))
                scale = float(np.clip(np.dot(zh_r, obs_r) / denom_r, 0.5, 2.0)) if denom_r > 1e-6 else 1.0
                est_b = {"bias": [0.0, float(np.mean(nu_tail[:, 1])), 0.0], "scale": scale}
            else:
                mean_nu = np.mean(nu_tail, axis=0)
                b3 = [float(mean_nu[j]) if j < m else 0.0 for j in range(3)]
                est_b = {"bias": b3, "scale": 1.0}
            candidates.append({
                "sensor": sensor_names[code],
                "type": "bias",
                "onset": float(t[ib]),
                "score": score_b,
                "code": code,
                "estimate": est_b,
            })

        # Latency GLR
        safe_gn2 = np.where(S_gn2 > 1e-9, S_gn2, 1.0)
        tau_arr = np.where(S_gn2 > 1e-9, S_gn_nn / safe_gn2, 0.0)
        lat_ok = valid_tail & (S_gn2 > 1e-9) & (tau_arr > 0.1) & (tau_arr < 1.0)
        if np.any(lat_ok):
            T_lat = np.where(lat_ok, (S_gn_nn * S_gn_nn) / safe_gn2, 0.0)
            il = int(np.argmax(T_lat))
            score_l = float(T_lat[il] / thr_lat)
            if score_l > 1.0:
                candidates.append({
                    "sensor": sensor_names[code],
                    "type": "latency",
                    "onset": float(t[il]),
                    "score": score_l,
                    "code": code,
                    "estimate": float(tau_arr[il]),
                })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if not candidates:
        return {
            "sensor": None,
            "type": None,
            "onset": None,
            "score": 0.0,
            "code": None,
            "estimate": None,
            "candidates": [],
        }
    return {**candidates[0], "candidates": candidates}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa = np.asarray(xa, dtype=float)
    Pa = np.asarray(Pa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    Pb = np.asarray(Pb, dtype=float)
    Pa_inv = np.linalg.inv(Pa)
    Pb_inv = np.linalg.inv(Pb)
    ia = Pa_inv @ xa
    ib = Pb_inv @ xb

    best_tr = float("inf")
    P_best = None
    w_best = 0.5
    for w in np.linspace(0.0, 1.0, n_grid):
        P = np.linalg.inv(float(w) * Pa_inv + (1.0 - float(w)) * Pb_inv)
        tr = float(np.trace(P))
        if tr < best_tr:
            best_tr = tr
            P_best = P
            w_best = float(w)
    P_best = 0.5 * (P_best + P_best.T)
    x_best = P_best @ (w_best * ia + (1.0 - w_best) * ib)
    return x_best, P_best, float(w_best)
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t_scan, s_scan, z_scan, e_scan = scan
    if not history or t_scan >= history[-1][0]:
        raise ValueError("scan phải cũ hơn mục cuối trong history")
    idx = next(i for i, h in enumerate(history) if h[0] > t_scan)
    tracker = copy.deepcopy(history[idx][4])
    new_history = list(history[:idx])
    replay = [(t_scan, s_scan, z_scan, e_scan)] + [(h[0], h[1], h[2], h[3]) for h in history[idx:]]
    for t_i, s_i, z_i, e_i in replay:
        new_history.append((t_i, s_i, z_i, e_i, copy.deepcopy(tracker)))
        tracker.predict(t_i)
        tracker.update(s_i, t_i, z_i, e_i)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    arr = np.asarray(s, dtype=float).ravel()
    g = np.zeros(len(arr), dtype=float)
    alarm = None
    cur = 0.0
    for k, val in enumerate(arr):
        cur = max(0.0, cur + float(val) - float(nu))
        g[k] = cur
        if alarm is None and cur > h:
            alarm = k
    return g, alarm
    # END BONUS
