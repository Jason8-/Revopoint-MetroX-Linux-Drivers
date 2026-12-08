"""Multi-frame 3D point-cloud registration, laser triangulation, and mesh reconstruction."""

from __future__ import annotations

import math
import time
from typing import Iterable, Optional

import numpy as np

from .calibration import RgbCalibration, StereoCalibration, colorize_points_from_rgb

_RECTIFY_CACHE: dict[tuple[int, int, int, int], tuple] = {}
_FACTORY_RECT_CACHE: dict[tuple, tuple] = {}


def _get_factory_rectify_maps(
    calib: StereoCalibration,
    in_w: int,
    in_h: int,
    out_w: int,
    out_h: int,
    r1_r2: Optional[tuple[np.ndarray, np.ndarray]] = None,
):
    """Cache fast 16SC2 remap LUTs mapping raw (in_w, in_h) IR -> factory-rectified (out_w, out_h)."""
    import cv2

    r_tag = id(r1_r2) if r1_r2 is not None else 0
    key = (id(calib), in_w, in_h, out_w, out_h, r_tag)
    if key in _FACTORY_RECT_CACHE:
        return _FACTORY_RECT_CACHE[key]

    sx_in = in_w / float(calib.width)
    sy_in = in_h / float(calib.height)
    sx_out = out_w / float(calib.width)
    sy_out = out_h / float(calib.height)

    def scale_k(k, sx_v, sy_v):
        m = np.array(k, dtype=np.float64)
        m[0, 0] *= sx_v
        m[0, 2] *= sx_v
        m[1, 1] *= sy_v
        m[1, 2] *= sy_v
        return m

    k_l = scale_k(calib.camera_matrix_l, sx_in, sy_in)
    k_r = scale_k(calib.camera_matrix_r, sx_in, sy_in)
    d_l = np.array(calib.dist_coeff_l, dtype=np.float64)
    d_r = np.array(calib.dist_coeff_r, dtype=np.float64)

    if r1_r2 is not None:
        r1, r2 = r1_r2
    else:
        r_mat = np.array(calib.stereo_rotation, dtype=np.float64).reshape(3, 3)
        t_vec = np.array(calib.stereo_translation, dtype=np.float64).reshape(3, 1)
        r1, r2, _, _, _, _, _ = cv2.stereoRectify(
            np.array(calib.camera_matrix_l, dtype=np.float64),
            d_l,
            np.array(calib.camera_matrix_r, dtype=np.float64),
            d_r,
            (calib.width, calib.height),
            r_mat,
            t_vec,
            flags=0,
            alpha=0,
        )

    p_l = np.array(calib.p_l, dtype=np.float64).reshape(3, 4)
    p_r = np.array(calib.p_r, dtype=np.float64).reshape(3, 4)
    p_l[0, :] *= sx_out
    p_l[1, :] *= sy_out
    p_r[0, :] *= sx_out
    p_r[1, :] *= sy_out

    m1l, m2l = cv2.initUndistortRectifyMap(k_l, d_l, r1, p_l, (out_w, out_h), cv2.CV_16SC2)
    m1r, m2r = cv2.initUndistortRectifyMap(k_r, d_r, r2, p_r, (out_w, out_h), cv2.CV_16SC2)
    res = (m1l, m2l, m1r, m2r)
    _FACTORY_RECT_CACHE[key] = res
    return res


def rectify_laser_pair(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    calib: StereoCalibration,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
    r1_r2: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Software-rectify raw YUY2 stereo IR frames into factory Q-frame geometry."""
    import cv2

    in_h, in_w = ir_left.shape[:2]
    tw = int(out_w or in_w)
    th = int(out_h or in_h)
    m1l, m2l, m1r, m2r = _get_factory_rectify_maps(calib, in_w, in_h, tw, th, r1_r2=r1_r2)
    rect_l = cv2.remap(ir_left, m1l, m2l, cv2.INTER_LINEAR)
    rect_r = cv2.remap(ir_right, m1r, m2r, cv2.INTER_LINEAR)
    return rect_l, rect_r


def classify_laser_bank(img: np.ndarray) -> str:
    """Classify dominant laser stripe orientation ('\\\\', '/', or '?') using area-downsampled Sobel gradients."""
    import cv2

    h, w = img.shape[:2]
    sub = cv2.resize(img, (400, 300), interpolation=cv2.INTER_AREA) if w > 400 else img
    blur = cv2.GaussianBlur(sub.astype(np.float32), (0, 0), 2.5)
    hp = sub.astype(np.float32) - blur
    m = (hp > 8.0) & (sub > 25)
    if int(m.sum()) < 25:
        return "?"
    gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
    prod = gx[m] * gy[m]
    pos = float((prod > 0).mean())
    neg = float((prod < 0).mean())
    if pos > neg + 0.12:
        return "/"
    if neg > pos + 0.12:
        return "\\"
    return "?"


def _get_rectify_maps(calib: StereoCalibration, w: int, h: int, rect_h: Optional[int] = None):
    """Cache stereo rectification maps and Q matrix for (calib, w, h, rect_h)."""
    import cv2

    out_h = rect_h or h
    key = (id(calib), w, h, out_h)
    if key in _RECTIFY_CACHE:
        return _RECTIFY_CACHE[key]

    sx = w / float(calib.width)
    sy = h / float(calib.height)

    def scale_k(k):
        m = np.array(k, dtype=np.float64)
        m[0, 0] *= sx
        m[0, 2] *= sx
        m[1, 1] *= sy
        m[1, 2] *= sy
        return m

    k_l = scale_k(calib.camera_matrix_l)
    k_r = scale_k(calib.camera_matrix_r)
    d_l = np.array(calib.dist_coeff_l, dtype=np.float64)
    d_r = np.array(calib.dist_coeff_r, dtype=np.float64)
    r_mat = np.array(calib.stereo_rotation, dtype=np.float64).reshape(3, 3)
    t_vec = np.array(calib.stereo_translation, dtype=np.float64).reshape(3, 1)

    new_sz = (w, out_h)
    r1, r2, p1, p2, q_mat, _, _ = cv2.stereoRectify(
        k_l, d_l, k_r, d_r, (w, h), r_mat, t_vec, alpha=1.0, newImageSize=new_sz
    )
    map_lx, map_ly = cv2.initUndistortRectifyMap(k_l, d_l, r1, p1, new_sz, cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(k_r, d_r, r2, p2, new_sz, cv2.CV_32FC1)
    res = (map_lx, map_ly, map_rx, map_ry, q_mat, r1)
    _RECTIFY_CACHE[key] = res
    return res


def _clean_full_field_depth(
    depth_u16: np.ndarray,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    edge_thresh_mm: float = 3.5,
) -> np.ndarray:
    """Reject flying depth-edge discontinuities and apply masked edge-preserving smoothing."""
    d = np.asarray(depth_u16, dtype=np.uint16)
    h, w = d.shape[:2]
    lo = max(1, int(round(z_min_mm * 100.0)))
    hi = min(65535, int(round(z_max_mm * 100.0)))
    valid = (d >= lo) & (d <= hi)
    if not valid.any():
        return np.zeros_like(d, dtype=np.uint16)

    d_masked = np.where(valid, d, 0).astype(np.uint16)
    pad_v = np.pad(valid, 1, mode="constant", constant_values=False)
    pad_hi = np.pad(d_masked, 1, mode="constant", constant_values=0)
    pad_lo = np.pad(np.where(valid, d_masked, 65535).astype(np.uint16), 1, mode="constant", constant_values=65535)
    nb_cnt = np.zeros((h, w), dtype=np.uint8)
    local_max = np.zeros((h, w), dtype=np.uint16)
    local_min = np.full((h, w), 65535, dtype=np.uint16)
    for dy in range(3):
        ys = slice(dy, dy + h)
        for dx in range(3):
            xs = slice(dx, dx + w)
            nb_cnt += pad_v[ys, xs]
            local_max = np.maximum(local_max, pad_hi[ys, xs])
            local_min = np.minimum(local_min, pad_lo[ys, xs])

    thresh_u = max(1, int(round(edge_thresh_mm * 100.0)))
    keep = valid & (nb_cnt >= 4) & ((local_max.astype(np.int32) - local_min.astype(np.int32)) <= thresh_u)
    if not keep.any():
        return np.zeros_like(d, dtype=np.uint16)

    d_clean = np.where(keep, d_masked, 0).astype(np.float64)
    pad_d = np.pad(d_clean, 1, mode="edge")
    pad_m = np.pad(keep, 1, mode="constant", constant_values=False)
    sig_r2 = 2.0 * (250.0 ** 2)
    w_sum = np.zeros((h, w), dtype=np.float64)
    v_sum = np.zeros((h, w), dtype=np.float64)
    for dy in range(3):
        ys = slice(dy, dy + h)
        w_y = 1.0 if dy == 1 else 0.75
        for dx in range(3):
            xs = slice(dx, dx + w)
            w_s = w_y * (1.0 if dx == 1 else 0.75)
            m_nb = pad_m[ys, xs] & keep
            diff = pad_d[ys, xs] - d_clean
            w_ij = np.where(m_nb, w_s * np.exp(-(diff * diff) / sig_r2), 0.0)
            w_sum += w_ij
            v_sum += w_ij * pad_d[ys, xs]
    smoothed = np.where(keep & (w_sum > 1e-6), np.rint(v_sum / np.maximum(w_sum, 1e-6)), 0.0)
    return np.clip(smoothed, 0, 65535).astype(np.uint16)


def depth_to_open3d_pcd(
    depth_u16: np.ndarray,
    ir_left: Optional[np.ndarray],
    calib: StereoCalibration,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    scale_mm_per_unit: float = 0.01,
    outlier_nb: int = 20,
    outlier_std: float = 2.0,
    rgb_bgr: Optional[np.ndarray] = None,
    rgb_calib: Optional[RgbCalibration] = None,
    clean_edges: bool = True,
):
    """Convert a MetroX on-board uint16 depth frame into a denoised Open3D PointCloud."""
    import open3d as o3d

    d_use = depth_u16
    if clean_edges and abs(scale_mm_per_unit - 0.01) < 1e-6 and int((depth_u16 > 0).sum()) >= 400:
        d_use = _clean_full_field_depth(depth_u16, z_min_mm=z_min_mm, z_max_mm=z_max_mm)

    h, w = d_use.shape
    fx, fy, cx, cy = _rectified_intrinsics(calib, w, h)

    v, u = np.nonzero(d_use > 0)
    z = d_use[v, u].astype(np.float64) * scale_mm_per_unit
    mask = (z >= z_min_mm) & (z <= z_max_mm)
    u, v, z = u[mask], v[mask], z[mask]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts = np.column_stack((x, y, z))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if rgb_bgr is not None and rgb_calib is not None and len(pts) > 0:
        pts_left = (_get_r1(calib, w, h).T @ pts.T).T
        pcd.colors = o3d.utility.Vector3dVector(colorize_points_from_rgb(pts_left, rgb_bgr, rgb_calib))
    elif ir_left is not None and len(pts) > 0:
        gray = ir_left[v, u].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(np.column_stack((gray, gray, gray)))

    if len(pts) > outlier_nb:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=outlier_nb, std_ratio=outlier_std)
    return pcd


def _rectified_intrinsics(calib: StereoCalibration, w: int, h: int) -> tuple[float, float, float, float]:
    """Return scaled rectified intrinsics (fx, fy, cx, cy) matching hardware Q-frame pixels."""
    q_vals = np.asarray(calib.q_matrix, dtype=np.float64).ravel()
    sx = w / float(calib.width)
    sy = h / float(calib.height)
    if q_vals.size == 16:
        q = q_vals.reshape(4, 4)
        f_q = float(q[2, 3])
        if abs(f_q) > 1.0:
            return f_q * sx, f_q * sy, -float(q[0, 3]) * sx, -float(q[1, 3]) * sy
    return (
        calib.camera_matrix_l[0][0] * sx,
        calib.camera_matrix_l[1][1] * sy,
        calib.camera_matrix_l[0][2] * sx,
        calib.camera_matrix_l[1][2] * sy,
    )


def _get_r1(calib: StereoCalibration, w: int, h: int) -> np.ndarray:
    """Return cached left rectification rotation R1 mapping rectified Q coords -> unrectified left cam."""
    return _get_rectify_maps(calib, w, h, rect_h=int(h * 1.6))[5]


def _raw_disp_bounds(calib: StereoCalibration, h: int, z_min_mm: float, z_max_mm: float) -> tuple[float, float]:
    """Compute valid disparity (yl - yr) bounds at image height h for [z_min_mm, z_max_mm] using Q_full."""
    q_full = np.array(calib.q_matrix, dtype=np.float64).reshape(4, 4)
    sy = calib.height / float(h)
    q23, q32, q33 = float(q_full[2, 3]), float(q_full[3, 2]), float(q_full[3, 3])
    d_near = (q23 / z_min_mm - q33) / q32 / sy
    d_far = (q23 / z_max_mm - q33) / q32 / sy
    return (min(d_near, d_far), max(d_near, d_far))


def _triangulate_raw_q(
    pts_uv_disp: list[tuple[float, float, float]] | np.ndarray,
    calib: StereoCalibration,
    w: int,
    h: int,
    z_min_mm: float,
    z_max_mm: float,
) -> np.ndarray:
    """Triangulate hardware-rectified [(u, v, disp), ...] at (w, h) using full-res Q matrix into Nx3 mm."""
    if pts_uv_disp is None or len(pts_uv_disp) == 0:
        return np.empty((0, 3), dtype=np.float64)
    q_full = np.array(calib.q_matrix, dtype=np.float64).reshape(4, 4)
    sx = calib.width / float(w)
    sy = calib.height / float(h)
    arr = np.asarray(pts_uv_disp, dtype=np.float64)
    hom = np.column_stack((arr[:, 0] * sx, arr[:, 1] * sy, arr[:, 2] * sy, np.ones(len(arr), dtype=np.float64)))
    xyz_h = (q_full @ hom.T).T
    w_div = xyz_h[:, 3:4]
    valid_w = np.abs(w_div[:, 0]) > 1e-8
    xyz = xyz_h[valid_w, :3] / w_div[valid_w]
    z_mask = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] >= z_min_mm) & (xyz[:, 2] <= z_max_mm)
    return xyz[z_mask]


def _detect_markers_and_mask(img: np.ndarray) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    """Detect bright circular retroreflective markers and return ([(cx, cy, area), ...], dilated_mask)."""
    import cv2

    h_img, w_img = img.shape[:2]
    s = w_img / 800.0
    med_bg = float(np.median(img[::4, ::4])) if s >= 1.5 else 0.0
    # Broad mask suppresses both bright and dim/grazing markers so none leak into laser ridges
    b_mask_thr = max(45, int(med_bg + 30)) if s >= 1.5 else 25
    b_mask = (img >= b_mask_thr).astype(np.uint8)
    nm, lab_m, stats_m, _ = cv2.connectedComponentsWithStats(b_mask, connectivity=8)
    mask = np.zeros_like(b_mask)
    if nm > 1:
        min_dim_m = max(3, int(3 * s))
        max_dim_m = max(10, int((45 if s >= 1.5 else 42) * s))
        min_area_m = max(8, int(8 * s * s))
        bw_m = stats_m[1:, cv2.CC_STAT_WIDTH]
        bh_m = stats_m[1:, cv2.CC_STAT_HEIGHT]
        ar_m = stats_m[1:, cv2.CC_STAT_AREA]
        asp_m = bw_m / np.maximum(bh_m, 1).astype(np.float64)
        fill_m = ar_m / np.maximum(bw_m * bh_m, 1).astype(np.float64)
        valid_m = (
            (bw_m >= min_dim_m) & (bw_m <= max_dim_m)
            & (bh_m >= min_dim_m) & (bh_m <= max_dim_m)
            & (ar_m >= min_area_m)
            & (asp_m >= 0.25) & (asp_m <= 3.5) & (fill_m >= 0.40)
        )
        for idx in (np.nonzero(valid_m)[0] + 1).tolist():
            x0 = int(stats_m[idx, cv2.CC_STAT_LEFT])
            y0 = int(stats_m[idx, cv2.CC_STAT_TOP])
            bw = int(stats_m[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats_m[idx, cv2.CC_STAT_HEIGHT])
            sub_lab = lab_m[y0 : y0 + bh, x0 : x0 + bw]
            mask[y0 : y0 + bh, x0 : x0 + bw][sub_lab == idx] = 255
    k_dil = max(3, int(round(7 * s)) | 1)
    mask = cv2.dilate(mask, np.ones((k_dil, 1), np.uint8), iterations=1)
    mask = cv2.dilate(mask, np.ones((1, k_dil), np.uint8), iterations=1)

    # Strict bright markers with intensity-weighted centroids for sub-pixel 3D tracking.
    # Morphological opening strips 1-4px laser lines that intersect markers in IR Right/Left.
    if s >= 1.5:
        bin_thr = max(55, min(110, int(med_bg + 35)))
        peak_thr = max(85, min(165, int(med_bg + 70)))
        min_dim = max(8, int(4.5 * s))
        max_dim = max(12, int(75 * s))
        min_area = max(60, int(18 * s * s))
        min_fill = 0.45
        asp_lo, asp_hi = 0.30, 3.3
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    else:
        bin_thr = 35
        peak_thr = 65
        min_dim = max(4, int(4 * s))
        max_dim = max(12, int(60 * s))
        min_area = max(14, int(14 * s * s))
        min_fill = 0.42
        asp_lo, asp_hi = 0.25, 4.0
        kern = np.ones((3, 3), np.uint8)
    binary = (img >= bin_thr).astype(np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kern)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    markers: list[tuple[float, float, float]] = []
    if n_lab > 1:
        bg_ref = med_bg if s >= 1.5 else float(np.median(img[::4, ::4]))
        bw_a = stats[1:, cv2.CC_STAT_WIDTH]
        bh_a = stats[1:, cv2.CC_STAT_HEIGHT]
        ar_a = stats[1:, cv2.CC_STAT_AREA]
        asp_a = bw_a / np.maximum(bh_a, 1).astype(np.float64)
        fill_a = ar_a / np.maximum(bw_a * bh_a, 1).astype(np.float64)
        valid_a = (
            (bw_a >= min_dim) & (bw_a <= max_dim)
            & (bh_a >= min_dim) & (bh_a <= max_dim)
            & (ar_a >= min_area)
            & (asp_a >= asp_lo) & (asp_a <= asp_hi) & (fill_a >= min_fill)
        )
        for idx in (np.nonzero(valid_a)[0] + 1).tolist():
            x0 = int(stats[idx, cv2.CC_STAT_LEFT])
            y0 = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            sub_comp = labels[y0 : y0 + bh, x0 : x0 + bw] == idx
            sub_img = img[y0 : y0 + bh, x0 : x0 + bw]
            if int(sub_img[sub_comp].max()) >= peak_thr:
                ys, xs = np.nonzero(sub_comp)
                # Clamp background-subtracted weights so laser intersections cannot pull marker centroids
                wt = np.clip(sub_img[ys, xs].astype(np.float64) - bg_ref, 1.0, 30.0)
                wsum = float(wt.sum())
                cx = x0 + float((xs * wt).sum() / wsum)
                cy = y0 + float((ys * wt).sum() / wsum)
                if s >= 1.5:
                    # Reject bright highlights inside illuminated bust surface via dark surround check
                    r_in = max(bw, bh) * 0.65 + 2.0
                    r_out = r_in + 8.0
                    rx0, rx1 = max(0, int(cx - r_out)), min(w_img, int(cx + r_out) + 1)
                    ry0, ry1 = max(0, int(cy - r_out)), min(h_img, int(cy + r_out) + 1)
                    yy_r, xx_r = np.ogrid[ry0:ry1, rx0:rx1]
                    rr_r = (xx_r - cx) ** 2 + (yy_r - cy) ** 2
                    ring = img[ry0:ry1, rx0:rx1][(rr_r >= r_in ** 2) & (rr_r <= r_out ** 2)]
                    if ring.size > 0 and float(np.median(ring)) > bg_ref + 30.0:
                        continue
                markers.append((cx, cy, float(area)))
    return markers, mask


def _match_markers_raw_with_dx(
    ml: list[tuple[float, float, float]],
    mr: list[tuple[float, float, float]],
    calib: StereoCalibration,
    w: int,
    h: int,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
) -> tuple[np.ndarray, float]:
    """Match stereo markers along vertical epipolar lines and return (Nx3 mm, median xl-xr)."""
    s = w / 800.0
    d_lo, d_hi = _raw_disp_bounds(calib, h, z_min_mm, z_max_mm)
    pairs: list[tuple[int, int, float, float, float, float, float]] = []
    for i, (xl, yl, al) in enumerate(ml):
        for j, (xr, yr, ar) in enumerate(mr):
            dx = xl - xr
            dy = yl - yr
            ratio = max(al, ar) / max(min(al, ar), 1.0)
            if abs(dx) <= 5.5 * s and d_lo <= dy <= d_hi and ratio <= 5.5:
                pairs.append((i, j, xl, yl, dy, dx, ratio))

    if len(pairs) < 3:
        return np.empty((0, 3), dtype=np.float64), 0.0

    # Primary path: seeded RANSAC fitting disparity plane dy = a*x + b*y + c (planar turntable markers)
    best_in = np.empty(0, dtype=int)
    if len(pairs) >= 4:
        p_mat = np.array([[p[2], p[3], 1.0] for p in pairs], dtype=np.float64)
        y_vec = np.array([p[4] for p in pairs], dtype=np.float64)
        rng = np.random.default_rng(42)
        n_p = len(pairs)
        thresh_px = 18.0 * s
        for _ in range(min(600, n_p * n_p)):
            idx = rng.choice(n_p, 3, replace=False)
            if len({pairs[k][0] for k in idx}) < 3 or len({pairs[k][1] for k in idx}) < 3:
                continue
            sub_p = p_mat[idx]
            if abs(np.linalg.det(sub_p)) < 1e-3:
                continue
            coef = np.linalg.solve(sub_p, y_vec[idx])
            inl = np.nonzero(np.abs(p_mat @ coef - y_vec) <= thresh_px)[0]
            if len(inl) > len(best_in):
                best_in = inl

    if len(best_in) >= 4:
        cands = sorted((abs(pairs[k][5]), k) for k in best_in)
    else:
        # Fallback path: densest disparity cluster within +-120*s px (supports non-planar marker layouts)
        ds = np.array([p[4] for p in pairs], dtype=np.float64)
        win = 120.0 * s
        best_med = float(np.median(ds))
        best_cnt = 0
        for d0 in ds:
            in_win = np.abs(ds - d0) <= win
            cnt = int(in_win.sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_med = float(np.median(ds[in_win]))
        cands = [
            (abs(pairs[k][5]) * 20.0 + abs(pairs[k][4] - best_med) * 0.15, k)
            for k in range(len(pairs))
            if abs(pairs[k][4] - best_med) <= win
        ]
        cands.sort()

    used_l: set[int] = set()
    used_r: set[int] = set()
    matched_uvd: list[tuple[float, float, float]] = []
    matched_dxs: list[float] = []
    for _, k in cands:
        i, j, xl, yl, dy, dx_m, _ = pairs[k]
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        matched_uvd.append((xl, yl, dy))
        matched_dxs.append(dx_m)
    pts = _triangulate_raw_q(matched_uvd, calib, w, h, z_min_mm, z_max_mm)
    dx_bias = float(np.median(matched_dxs)) if len(matched_dxs) >= 3 else 0.0
    return pts, dx_bias


def _match_markers_raw(
    ml: list[tuple[float, float, float]],
    mr: list[tuple[float, float, float]],
    calib: StereoCalibration,
    w: int,
    h: int,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
) -> np.ndarray:
    """Match stereo markers 1-to-1 along vertical epipolar lines and triangulate with Q_full."""
    return _match_markers_raw_with_dx(ml, mr, calib, w, h, z_min_mm=z_min_mm, z_max_mm=z_max_mm)[0]


def _smooth_curve_points(
    xs_s: np.ndarray, ys_s: np.ndarray, min_span: int, s: float
) -> Optional[dict[int, float]]:
    """Apply vectorized 5-tap median spike rejection and banded O(N) Gaussian smoothing to one curve."""
    n_pts = len(xs_s)
    if n_pts < min_span:
        return None
    pad_y = np.pad(ys_s, 2, mode="edge")
    win5 = np.lib.stride_tricks.sliding_window_view(pad_y, 5)
    meds = np.median(win5, axis=1)
    keep_m = np.abs(ys_s - meds) <= 1.5 * s
    if int(keep_m.sum()) < min_span:
        return None
    kx = xs_s[keep_m]
    ky = ys_s[keep_m]
    rad = int(math.ceil(3.0 * s))
    inv_2sig2 = 0.5 / ((1.5 * s) ** 2)
    n_k = len(kx)
    num = ky.copy()
    den = np.ones(n_k, dtype=np.float64)
    for d in range(1, rad + 1):
        if d >= n_k:
            break
        dx_r = (kx[d:] - kx[:-d]).astype(np.float64)
        ok = dx_r <= 3.0 * s
        if not ok.any():
            break
        w = np.where(ok, np.exp(-(dx_r * dx_r) * inv_2sig2), 0.0)
        num[:-d] += w * ky[d:]
        den[:-d] += w
        num[d:] += w * ky[:-d]
        den[d:] += w
    ky_smooth = num / np.maximum(den, 1e-12)
    return dict(zip(kx.tolist(), ky_smooth.tolist()))


def _link_peaks_into_curves(
    all_xs: np.ndarray,
    all_ysub: np.ndarray,
    all_vals: np.ndarray,
    k_link: int,
    min_span: int,
    s: float,
) -> list[dict[int, float]]:
    """Link sparse (x, ysub, val) peaks into continuous smoothed curves without full-frame dilation."""
    if len(all_xs) < min_span:
        return []
    order = np.lexsort((all_ysub, all_xs))
    xs_l = all_xs[order].tolist()
    ys_l = all_ysub[order].tolist()
    vs_l = all_vals[order].tolist()

    # Each active curve: [last_x, last_y, dict[x -> (ysub, val)]]
    active: list[list] = []
    finished: list[dict[int, tuple[float, float]]] = []
    max_dx = max(3, int(round(4 * s)))

    i = 0
    n = len(xs_l)
    while i < n:
        cx = xs_l[i]
        still_active: list[list] = []
        for c in active:
            if cx - c[0] <= max_dx:
                still_active.append(c)
            elif len(c[2]) >= min_span:
                finished.append(c[2])
        active = still_active

        # Collect all peaks at column cx
        j = i
        while j < n and xs_l[j] == cx:
            j += 1

        used_curves: set[int] = set()
        for k in range(i, j):
            py, pv = ys_l[k], vs_l[k]
            best_ci = -1
            best_d = 1e9
            for ci, c in enumerate(active):
                if ci in used_curves:
                    continue
                gap_x = max(1, cx - c[0])
                allow_dy = min(6.0 * s, max(2.5 * s, 2.0 * gap_x * s))
                dy = abs(py - c[1])
                if dy <= allow_dy and dy < best_d:
                    best_d = dy
                    best_ci = ci
            if best_ci >= 0:
                c = active[best_ci]
                c[0] = cx
                c[1] = py
                prev = c[2].get(cx)
                if prev is None or pv > prev[1]:
                    c[2][cx] = (py, pv)
                used_curves.add(best_ci)
            else:
                active.append([cx, py, {cx: (py, pv)}])
        i = j

    for c in active:
        if len(c[2]) >= min_span:
            finished.append(c[2])

    curves: list[dict[int, float]] = []
    for cmap in finished:
        if len(cmap) < min_span:
            continue
        xs_s = np.array(sorted(cmap.keys()), dtype=np.int32)
        ys_s = np.array([cmap[int(x)][0] for x in xs_s], dtype=np.float64)
        sm = _smooth_curve_points(xs_s, ys_s, min_span, s)
        if sm is not None:
            curves.append(sm)
    return curves


def _extract_laser_curves(
    img: np.ndarray,
    exclude_mask: Optional[np.ndarray] = None,
    thresh: float = 22.0,
    min_raw: int = 30,
) -> list[dict[int, float]]:
    """Extract smooth sub-pixel vertical laser curves {x: y_subpixel} immune to ISP zero flanks."""
    import cv2

    h, w = img.shape[:2]
    s = w / 800.0
    off = max(5, int(round(5 * s)))
    pad = off + 1
    k_nms = max(5, int(round(13 * s)) | 1)
    k_link = max(5, int(round(9 * s)) | 1)
    min_span = max(4, int(round(4 * s)))
    half_w = max(2, int(round(2 * s)))
    if h <= 2 * pad or w < min_span:
        return []

    # 4-tap vertical median background in int16 (2*f) ignores laser peak and ISP 0-trench flanks
    v0 = img[: h - 2 * pad].astype(np.int16)
    v1 = img[1 : h - 2 * pad + 1].astype(np.int16)
    v2 = img[2 * pad - 1 : h - 1].astype(np.int16)
    v3 = img[2 * pad :].astype(np.int16)
    vmin = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3))
    vmax = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3))
    mid_img = img[pad : h - pad].astype(np.int16)
    both_bg_mid = np.maximum(np.minimum(v0, v1), np.minimum(v2, v3))

    f2 = np.zeros((h, w), dtype=np.int16)
    f2[pad : h - pad] = np.maximum((mid_img << 1) - (v0 + v1 + v2 + v3 - vmin - vmax), 0)
    if exclude_mask is not None:
        f2[exclude_mask > 0] = 0

    loc_max = cv2.dilate(f2, np.ones((k_nms, 1), np.uint8))
    thr2 = int(round(2.0 * thresh))
    is_peak = np.zeros((h, w), dtype=bool)
    f2_mid = f2[pad : h - pad]
    is_peak[pad : h - pad] = (
        (f2_mid >= thr2)
        & ((mid_img - both_bg_mid) >= 5)
        & (img[pad : h - pad] >= min_raw)
        & (f2_mid == loc_max[pad : h - pad])
    )
    is_peak[1:, :] &= ~(is_peak[:-1, :] & (f2[1:, :] == f2[:-1, :]))

    all_ys, all_xs = np.nonzero(is_peak)
    if len(all_xs) < min_span:
        return []
    all_vals = f2[all_ys, all_xs].astype(np.float32) * 0.5
    offs = np.arange(-half_w, half_w + 1, dtype=np.int32)
    wy = np.clip(all_ys[:, None] + offs[None, :], 0, h - 1)
    w_img = img[wy, all_xs[:, None]]
    w_f = f2[wy, all_xs[:, None]].astype(np.float32) * 0.5
    ok_win = (w_img > 0) & (w_f > 0.15 * all_vals[:, None])
    up_ok = np.cumprod(ok_win[:, half_w::-1], axis=1)[:, ::-1]
    dn_ok = np.cumprod(ok_win[:, half_w:], axis=1)
    mask_win = np.concatenate((up_ok[:, :-1], dn_ok), axis=1).astype(np.float32)
    wt_win = w_f * mask_win
    wsum_win = np.maximum(wt_win.sum(axis=1), 1e-6)
    all_ysub = (wt_win * wy.astype(np.float32)).sum(axis=1) / wsum_win
    return _link_peaks_into_curves(all_xs, all_ysub, all_vals, k_link, min_span, s)


def _match_laser_curves(
    curves_l: list[dict[int, float]],
    curves_r: list[dict[int, float]],
    calib: StereoCalibration,
    w: int,
    h: int,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    center_3d: Optional[np.ndarray] = None,
    plane_n: Optional[np.ndarray] = None,
    max_radius_mm: float = 125.0,
    dx_bias: float = 0.0,
) -> np.ndarray:
    """Match left/right continuous laser curves with strict 1-to-1 curve locking into Nx3 mm."""
    s = w / 800.0
    min_cols = max(8, int(round(8 * s)))
    if not curves_l or not curves_r:
        return np.empty((0, 3), dtype=np.float64)
    d_lo, d_hi = _raw_disp_bounds(calib, h, z_min_mm + 0.1, z_max_mm - 0.1)
    min_overlap = 0.40 if center_3d is not None else 0.45

    use_dx = abs(float(dx_bias)) >= 1e-3
    if use_dx:
        shift_i = math.floor(-float(dx_bias))
        frac_s = -float(dx_bias) - shift_i
        if frac_s >= 1.0 - 1e-6:
            shift_i += 1
            frac_s = 0.0
    else:
        shift_i = 0
        frac_s = 0.0

    l_prep: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for i, cl in enumerate(curves_l):
        n_l = len(cl)
        if n_l < min_cols:
            continue
        xs_a = np.fromiter(sorted(cl.keys()), dtype=np.int32, count=n_l)
        ys_a = np.array([cl[int(x)] for x in xs_a], dtype=np.float64)
        l_prep.append((i, n_l, xs_a, ys_a))

    r_prep: list[tuple[int, int, np.ndarray]] = []
    for j, cr in enumerate(curves_r):
        n_r = len(cr)
        if n_r < min_cols:
            continue
        xs_r = np.fromiter(cr.keys(), dtype=np.int32, count=n_r)
        ys_r = np.fromiter(cr.values(), dtype=np.float64, count=n_r)
        valid_r = (xs_r >= 0) & (xs_r < w)
        if int(valid_r.sum()) < min_cols:
            continue
        lut = np.full(w + 2, np.nan, dtype=np.float64)
        lut[xs_r[valid_r]] = ys_r[valid_r]
        r_prep.append((j, n_r, lut))

    pure_int = frac_s < 1e-6
    scored: list[tuple[float, int, int, np.ndarray, float, float]] = []
    for i, n_l, xs_a, ys_a in l_prep:
        x0 = xs_a + shift_i
        inb = ((x0 >= 0) & (x0 < w)) if pure_int else ((x0 >= 0) & (x0 + 1 < w))
        if int(inb.sum()) < min_cols:
            continue
        xs_in = xs_a[inb]
        ys_in = ys_a[inb]
        x0_in = x0[inb]
        x1_in = x0_in + 1
        for j, n_r, r_lut in r_prep:
            yr = r_lut[x0_in] if pure_int else ((1.0 - frac_s) * r_lut[x0_in] + frac_s * r_lut[x1_in])
            ok_x = np.isfinite(yr)
            n_com = int(ok_x.sum())
            if n_com < min_cols:
                continue
            overlap = n_com / float(min(n_l, n_r))
            if overlap < min_overlap:
                continue
            x_c = xs_in[ok_x]
            yl_c = ys_in[ok_x]
            ds = yl_c - yr[ok_x]
            valid_d = (ds >= d_lo) & (ds <= d_hi)
            if int(valid_d.sum()) < min_cols:
                continue
            ds_valid = ds[valid_d]
            if len(ds_valid) >= 2:
                dd = np.abs(np.diff(ds_valid))
                if float(np.median(dd)) > 2.5 * s or float(np.percentile(dd, 90)) > 5.0 * s:
                    continue
            uvd_valid = np.column_stack((x_c[valid_d].astype(np.float64), yl_c[valid_d], ds_valid))
            xyz = _triangulate_raw_q(uvd_valid, calib, w, h, z_min_mm, z_max_mm)
            if len(xyz) != len(uvd_valid) or len(xyz) < min_cols:
                continue
            med_rad = float("nan")
            if center_3d is not None and plane_n is not None:
                rel = xyz - center_3d
                h_ab = rel @ plane_n
                rad = np.linalg.norm(rel - np.outer(h_ab, plane_n), axis=1)
                in_scene = (h_ab >= -10.0) & (h_ab <= 300.0) & (rad <= max_radius_mm + 40.0)
                if int(in_scene.sum()) < max(min_cols, int(0.45 * len(xyz))):
                    continue
                in_ws = (h_ab >= 2.5) & (h_ab <= 300.0) & (rad <= max_radius_mm)
                if int(in_ws.sum()) < min_cols:
                    continue
                med_rad = float(np.median(rad[in_ws]))
                if med_rad > max_radius_mm * 0.92 and int(in_ws.sum()) < int(14 * s):
                    continue
                xyz_ok = xyz[in_ws]
            else:
                xyz_ok = xyz

            # Strip isolated >3.5 mm stereo jump spikes within each continuous curve
            if len(xyz_ok) >= 3:
                step_d = np.linalg.norm(np.diff(xyz_ok, axis=0), axis=1)
                adj_ok = np.ones(len(xyz_ok), dtype=bool)
                adj_ok[0] = step_d[0] <= 3.5
                adj_ok[-1] = step_d[-1] <= 3.5
                adj_ok[1:-1] = (step_d[:-1] <= 3.5) | (step_d[1:] <= 3.5)
                if not adj_ok.all():
                    xyz_ok = xyz_ok[adj_ok]
            if len(xyz_ok) < min_cols:
                continue

            dist_pen = float(np.median(np.linalg.norm(xyz_ok - center_3d, axis=1))) if center_3d is not None else 0.0
            score = len(xyz_ok) * (0.5 + overlap) - 0.2 * dist_pen
            scored.append((score, i, j, xyz_ok, float(np.median(xyz_ok[:, 2])), med_rad))

    scored.sort(key=lambda item: -item[0])
    used_l: set[int] = set()
    used_r: set[int] = set()
    all_xyz: list[np.ndarray] = []
    ambig_min_len = int(round(18 * s))
    for idx_s, (sc_b, i, j, xyz_ok, mz_b, mrad_b) in enumerate(scored):
        if i in used_l or j in used_r:
            continue
        skip_ambig = False
        for sc_c, ic, jc, _, mz_c, mrad_c in scored[idx_s + 1 :]:
            if ic in used_l or jc in used_r:
                continue
            if sc_c < 0.80 * sc_b:
                break
            if (ic == i or jc == j) and abs(mz_c - mz_b) > 10.0:
                if center_3d is not None and np.isfinite(mrad_b) and np.isfinite(mrad_c):
                    if not (mrad_b < mrad_c - 6.0) and len(xyz_ok) < ambig_min_len:
                        skip_ambig = True
                        break
                elif len(xyz_ok) < ambig_min_len:
                    skip_ambig = True
                    break
        if skip_ambig:
            continue
        used_l.add(i)
        used_r.add(j)
        all_xyz.append(xyz_ok)
    return np.vstack(all_xyz) if all_xyz else np.empty((0, 3), dtype=np.float64)


def laser_pair_with_markers(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    calib: StereoCalibration,
    thresh: int = 22,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    rgb_bgr: Optional[np.ndarray] = None,
    rgb_calib: Optional[RgbCalibration] = None,
    center_3d: Optional[np.ndarray] = None,
    plane_n: Optional[np.ndarray] = None,
    max_radius_mm: float = 125.0,
):
    """Extract laser-line 3D points (excluding markers) AND 3D marker centroids from hardware-rectified IR."""
    import open3d as o3d

    h, w = ir_left.shape[:2]
    ml, mask_l = _detect_markers_and_mask(ir_left)
    mr, mask_r = _detect_markers_and_mask(ir_right)
    markers_3d = _match_markers_raw(ml, mr, calib, w, h, z_min_mm=z_min_mm, z_max_mm=z_max_mm)

    curves_l = _extract_laser_curves(ir_left, exclude_mask=mask_l, thresh=float(thresh))
    curves_r = _extract_laser_curves(ir_right, exclude_mask=mask_r, thresh=float(thresh))
    xyz = _match_laser_curves(
        curves_l,
        curves_r,
        calib,
        w,
        h,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        center_3d=center_3d,
        plane_n=plane_n,
        max_radius_mm=max_radius_mm,
    )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if rgb_bgr is not None and rgb_calib is not None and len(xyz) > 0:
        r1 = _get_r1(calib, w, h)
        pts_left = (r1.T @ xyz.T).T
        pcd.colors = o3d.utility.Vector3dVector(colorize_points_from_rgb(pts_left, rgb_bgr, rgb_calib))
    elif len(xyz) > 0:
        pcd.paint_uniform_color([0.2, 0.7, 1.0])
    if len(xyz) > 20:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return pcd, markers_3d


def laser_pair_to_open3d_pcd(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    calib: StereoCalibration,
    thresh: int = 22,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
):
    """Extract sub-pixel laser lines from a stereo IR pair (excluding markers) and triangulate to 3D."""
    pcd, _ = laser_pair_with_markers(ir_left, ir_right, calib, thresh=thresh, z_min_mm=z_min_mm, z_max_mm=z_max_mm)
    return pcd


def remove_turntable_plane(pcd, distance_threshold: float = 2.5, min_plane_ratio: float = 0.25):
    """Strip the dominant flat turntable plane via RANSAC so ICP tracks only the object."""
    if len(pcd.points) < 300:
        return pcd
    _, inliers = pcd.segment_plane(distance_threshold=distance_threshold, ransac_n=3, num_iterations=250)
    if len(inliers) >= int(len(pcd.points) * min_plane_ratio):
        return pcd.select_by_index(inliers, invert=True)
    return pcd


def _rodrigues_axis_angle(r_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract unit rotation axis and angle (rad >= 0) from a 3x3 SO(3) matrix."""
    cos_a = float(np.clip((np.trace(r_mat) - 1.0) * 0.5, -1.0, 1.0))
    ang = float(np.arccos(cos_a))
    skew = np.array(
        [r_mat[2, 1] - r_mat[1, 2], r_mat[0, 2] - r_mat[2, 0], r_mat[1, 0] - r_mat[0, 1]],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(skew))
    if norm < 1e-8 or ang < 1e-6:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64), 0.0
    return skew / norm, ang


def _axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Build a 3x3 SO(3) matrix from a unit axis and angle (rad)."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return c * np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * np.outer(ax, ax)


def _kabsch_rigid_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute 4x4 rigid SE(3) transform T mapping src -> dst (Nx3 arrays)."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    h_mat = (src - src_c).T @ (dst - dst_c)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    r_mat = vt_mat.T @ u_mat.T
    if np.linalg.det(r_mat) < 0:
        vt_mat[-1, :] *= -1
        r_mat = vt_mat.T @ u_mat.T
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = r_mat
    t_mat[:3, 3] = dst_c - r_mat @ src_c
    return t_mat


def _rot_step_deg(t_a: np.ndarray, t_b: np.ndarray) -> float:
    """Compute rotation angle (degrees) between two 4x4 SE(3) transforms."""
    r_rel = t_a[:3, :3].T @ t_b[:3, :3]
    cos_a = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def _align_by_markers_ransac(
    src_markers: np.ndarray,
    ref_markers: np.ndarray,
    init_transform: Optional[np.ndarray] = None,
    inlier_thresh_mm: float = 3.5,
    max_step_deg: Optional[float] = None,
) -> Optional[tuple[np.ndarray, int, float]]:
    """Align src_markers (Nx3) to ref_markers (Mx3) using Kabsch + triangle-congruence RANSAC."""
    if len(src_markers) < 3 or len(ref_markers) < 3:
        return None

    def score_transform(t_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        transformed = (t_mat[:3, :3] @ src_markers.T).T + t_mat[:3, 3]
        dists = np.linalg.norm(transformed[:, None, :] - ref_markers[None, :, :], axis=2)
        nn_idx = np.argmin(dists, axis=1)
        nn_dist = dists[np.arange(len(src_markers)), nn_idx]
        inlier_mask = nn_dist <= inlier_thresh_mm
        rmse = float(np.sqrt(np.mean(nn_dist[inlier_mask] ** 2))) if inlier_mask.any() else 999.0
        return inlier_mask, nn_idx, rmse

    best_t = None
    best_inliers = 0
    best_rmse = 999.0

    # 1. Fast hypothesis from previous frame transform (continuous tracking)
    if init_transform is not None:
        for thresh_try in (inlier_thresh_mm, max(inlier_thresh_mm, 12.0), max(inlier_thresh_mm, 24.0)):
            transformed = (init_transform[:3, :3] @ src_markers.T).T + init_transform[:3, 3]
            dists = np.linalg.norm(transformed[:, None, :] - ref_markers[None, :, :], axis=2)
            nn_idx = np.argmin(dists, axis=1)
            nn_dist = dists[np.arange(len(src_markers)), nn_idx]
            mask = nn_dist <= thresh_try
            if int(mask.sum()) >= 3:
                refined = _kabsch_rigid_transform(src_markers[mask], ref_markers[nn_idx[mask]])
                if max_step_deg is not None and _rot_step_deg(init_transform, refined) > max_step_deg:
                    continue
                mask2, nn_idx2, rmse2 = score_transform(refined)
                n_in = int(mask2.sum())
                if n_in >= 3:
                    # One extra Kabsch polish on the strict inliers
                    refined2 = _kabsch_rigid_transform(src_markers[mask2], ref_markers[nn_idx2[mask2]])
                    if max_step_deg is None or _rot_step_deg(init_transform, refined2) <= max_step_deg:
                        mask3, _, rmse3 = score_transform(refined2)
                        if int(mask3.sum()) >= n_in:
                            refined, n_in, rmse2 = refined2, int(mask3.sum()), rmse3
                    if n_in > best_inliers or (n_in == best_inliers and rmse2 < best_rmse):
                        best_t, best_inliers, best_rmse = refined, n_in, rmse2
        if best_t is not None and (
            (best_inliers >= 4 and best_rmse <= 1.8)
            or (len(src_markers) <= 5 and best_inliers >= 3 and best_rmse <= 1.2)
        ):
            return best_t, best_inliers, best_rmse

    # 2. Triangle-congruence RANSAC over 3-marker combinations
    src_d = np.linalg.norm(src_markers[:, None, :] - src_markers[None, :, :], axis=2)
    ref_d = np.linalg.norm(ref_markers[:, None, :] - ref_markers[None, :, :], axis=2)

    n_src = len(src_markers)
    n_ref = len(ref_markers)
    ref_tris = []
    for a in range(n_ref):
        for b in range(a + 1, n_ref):
            dab = ref_d[a, b]
            if dab < 12.0:
                continue
            for c in range(b + 1, n_ref):
                dac, dbc = ref_d[a, c], ref_d[b, c]
                if dac < 12.0 or dbc < 12.0:
                    continue
                edges = sorted(((dab, (a, b)), (dac, (a, c)), (dbc, (b, c))))
                ref_tris.append((edges[0][0], edges[1][0], edges[2][0], a, b, c))

    if not ref_tris:
        return (best_t, best_inliers, best_rmse) if best_t is not None else None

    ref_arr = np.array([[t[0], t[1], t[2]] for t in ref_tris], dtype=np.float64)
    checked = 0
    for i in range(n_src):
        for j in range(i + 1, n_src):
            dij = src_d[i, j]
            if dij < 12.0:
                continue
            for k in range(j + 1, n_src):
                dik, djk = src_d[i, k], src_d[j, k]
                if dik < 12.0 or djk < 12.0:
                    continue
                se = np.sort([dij, dik, djk])
                # Skip near-collinear triangles
                if se[0] + se[1] - se[2] < 3.0:
                    continue
                matches = np.nonzero(np.max(np.abs(ref_arr - se), axis=1) <= 2.5)[0]
                for m_idx in matches[:6]:
                    _, _, _, ra, rb, rc = ref_tris[m_idx]
                    src_tri = src_markers[[i, j, k]]
                    # Test the 6 vertex permutations of (ra, rb, rc) whose edges match
                    for perm in ((ra, rb, rc), (ra, rc, rb), (rb, ra, rc), (rb, rc, ra), (rc, ra, rb), (rc, rb, ra)):
                        p0, p1, p2 = perm
                        if (
                            abs(dij - ref_d[p0, p1]) > 2.5
                            or abs(dik - ref_d[p0, p2]) > 2.5
                            or abs(djk - ref_d[p1, p2]) > 2.5
                        ):
                            continue
                        t_cand = _kabsch_rigid_transform(src_tri, ref_markers[[p0, p1, p2]])
                        mask, nn_idx, rmse = score_transform(t_cand)
                        n_in = int(mask.sum())
                        if n_in > best_inliers or (n_in == best_inliers and rmse < best_rmse):
                            if n_in >= 3:
                                t_ref = _kabsch_rigid_transform(src_markers[mask], ref_markers[nn_idx[mask]])
                                if (
                                    init_transform is not None
                                    and max_step_deg is not None
                                    and _rot_step_deg(init_transform, t_ref) > max_step_deg
                                ):
                                    continue
                                mask2, _, rmse2 = score_transform(t_ref)
                                n_in2 = int(mask2.sum())
                                if n_in2 > best_inliers or (n_in2 == best_inliers and rmse2 < best_rmse):
                                    best_t, best_inliers, best_rmse = t_ref, n_in2, rmse2
                checked += 1
                if checked >= 120 and best_inliers >= max(5, int(0.55 * n_src)):
                    break
            if checked >= 120 and best_inliers >= max(5, int(0.55 * n_src)):
                break
        if checked >= 120 and best_inliers >= max(5, int(0.55 * n_src)):
            break

    min_req = max(3, min(5, int(0.4 * min(n_src, n_ref))))
    if best_t is None or best_inliers < min_req:
        return None
    return best_t, best_inliers, best_rmse


def _bundle_adjust_laser_frames(
    frame_markers: list[np.ndarray],
    init_poses: list[np.ndarray],
    init_markers: np.ndarray,
    n_iters: int = 25,
) -> tuple[np.ndarray, list[np.ndarray], list[float], list[int]]:
    """Refine global 3D markers and per-frame poses over 360 deg via alternating Kabsch BA."""
    markers = init_markers.copy()
    poses = [p.copy() for p in init_poses]
    if len(markers) < 3 or not frame_markers:
        return markers, poses, [999.0] * len(frame_markers), [0] * len(frame_markers)

    frame_matches: list[tuple[np.ndarray, np.ndarray]] = []
    for it in range(n_iters):
        if it in (0, 5, 10) and len(markers) > 1:
            merged = []
            used = np.zeros(len(markers), dtype=bool)
            for i in range(len(markers)):
                if used[i]:
                    continue
                d = np.linalg.norm(markers - markers[i], axis=1)
                grp = np.nonzero((~used) & (d <= 6.0))[0]
                used[grp] = True
                merged.append(markers[grp].mean(axis=0))
            markers = np.asarray(merged, dtype=np.float64)

        tol_mm = 2.5 if it < 15 else 1.2
        sums = np.zeros_like(markers)
        cnts = np.zeros(len(markers), dtype=int)
        frame_matches = []
        for m3d, pose in zip(frame_markers, poses):
            if len(m3d) == 0:
                frame_matches.append((np.empty(0, dtype=int), np.empty(0, dtype=int)))
                continue
            tm = (pose[:3, :3] @ m3d.T).T + pose[:3, 3]
            dists = np.linalg.norm(tm[:, None, :] - markers[None, :, :], axis=2)
            nn = np.argmin(dists, axis=1)
            nd = dists[np.arange(len(tm)), nn]
            ok = nd <= tol_mm
            if it >= 15 and int(ok.sum()) < 4:
                ok = nd <= 2.0
            oi = np.nonzero(ok)[0]
            mi = nn[ok]
            frame_matches.append((oi, mi))
            for o_idx, m_idx in zip(oi, mi):
                sums[m_idx] += tm[o_idx]
                cnts[m_idx] += 1

        valid_m = cnts > 0
        if np.any(valid_m):
            markers[valid_m] = sums[valid_m] / cnts[valid_m, None]

        for fi in range(len(poses)):
            oi, mi = frame_matches[fi]
            if len(oi) >= 4:
                poses[fi] = _kabsch_rigid_transform(frame_markers[fi][oi], markers[mi])
        gauge = np.linalg.inv(poses[0])
        markers = (gauge[:3, :3] @ markers.T).T + gauge[:3, 3]
        poses = [gauge @ p for p in poses]

    rmses: list[float] = []
    inlier_counts: list[int] = []
    for m3d, pose in zip(frame_markers, poses):
        if len(m3d) == 0 or len(markers) == 0:
            rmses.append(999.0)
            inlier_counts.append(0)
            continue
        tm = (pose[:3, :3] @ m3d.T).T + pose[:3, 3]
        nd = np.linalg.norm(tm[:, None, :] - markers[None, :, :], axis=2).min(axis=1)
        inl = nd[nd <= 2.0]
        inlier_counts.append(int(len(inl)))
        rmses.append(float(np.sqrt(np.mean(inl**2))) if len(inl) > 0 else 999.0)
    return markers, poses, rmses, inlier_counts


class IncrementalFuser:
    """Streaming multi-frame 3D fuser supporting unlimited-duration full-field and laser scans."""

    def __init__(
        self,
        calib: StereoCalibration,
        voxel_size: float = 0.8,
        min_fitness: float = 0.35,
        z_min_mm: float = 120.0,
        z_max_mm: float = 550.0,
        remove_plane: bool = True,
        mode: str = "full-field",
        rgb_calib: Optional[RgbCalibration] = None,
    ) -> None:
        import open3d as o3d

        self.calib = calib
        self.voxel_size = voxel_size
        self.min_fitness = min_fitness
        self.z_min_mm = z_min_mm
        self.z_max_mm = z_max_mm
        self.remove_plane = remove_plane
        self.mode = mode
        self.rgb_calib = rgb_calib
        self.global_pcd = o3d.geometry.PointCloud()
        self.global_markers = np.empty((0, 3), dtype=np.float64)
        self.prev_transform = np.eye(4, dtype=np.float64)
        self.last_kf_transform = np.eye(4, dtype=np.float64)
        self.keyframes: list[tuple[object, np.ndarray]] = []
        self.frame_count = 0
        self.accepted_count = 0
        self._ff_missed_streak = 0
        self._ff_axis: Optional[np.ndarray] = None
        self._ff_omega: float = 0.0
        self._ff_last_ts: float = 0.0
        self._ff_pivot: Optional[np.ndarray] = None
        self._plane_c: Optional[np.ndarray] = None
        self._plane_n: Optional[np.ndarray] = None
        self._workspace_radius: float = 125.0
        self._laser_frames: list[tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]] = []
        self._ff_tsdf_frames: list[tuple[np.ndarray, np.ndarray, int]] = []
        self._ff_kf_markers: list[np.ndarray] = []
        self.last_tsdf_mesh = None
        self.tracking_state: str = "idle"
        self.tracking_warning: str = ""
        self.missed_streak: int = 0
        self.recovery_count: int = 0
        self.last_fitness: float = 0.0
        self.last_rmse: float = 0.0
        self.last_markers_count: int = 0
        self._epipolar_dx: Optional[float] = None
        self.laser_bank_counts: dict[str, int] = {"\\": 0, "/": 0, "?": 0}

    def _update_tracking(
        self, accepted: bool, recovered: bool, fitness: float, rmse: float, n_markers: int = 0
    ) -> None:
        self.last_fitness = float(fitness)
        self.last_rmse = float(rmse)
        self.last_markers_count = int(n_markers)
        if accepted:
            self.missed_streak = 0
            self._ff_missed_streak = 0
            if recovered:
                self.recovery_count += 1
                self.tracking_state = "recovered"
                self.tracking_warning = (
                    f"Tracking automatically recovered (total recoveries: {self.recovery_count})"
                )
            else:
                self.tracking_state = "ok"
                self.tracking_warning = ""
        else:
            self.missed_streak += 1
            self._ff_missed_streak = self.missed_streak
            if self.missed_streak >= 3:
                self.tracking_state = "lost"
                if self.mode == "laser":
                    self.tracking_warning = (
                        f"Tracking lost ({self.missed_streak} frames, {n_markers} markers) — "
                        "keep >=4 markers visible; auto-recovering..."
                    )
                else:
                    self.tracking_warning = (
                        f"Tracking lost ({self.missed_streak} frames) — "
                        "slow or hold turntable; auto-relocalizing..."
                    )
            else:
                self.tracking_state = "degraded"
                self.tracking_warning = (
                    f"Low tracking confidence ({self.missed_streak} missed frame"
                    f"{'s' if self.missed_streak > 1 else ''})"
                )

    def _merge_markers(
        self, transformed_markers: np.ndarray, merge_dist_mm: float = 4.0, update_existing: bool = False
    ) -> None:
        if len(transformed_markers) == 0:
            return
        if len(self.global_markers) == 0:
            self.global_markers = transformed_markers.copy()
            return
        dists = np.linalg.norm(transformed_markers[:, None, :] - self.global_markers[None, :, :], axis=2)
        nn = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(transformed_markers)), nn]
        if update_existing:
            upd = min_d <= 1.8
            for pt, g_idx in zip(transformed_markers[upd], nn[upd]):
                self.global_markers[g_idx] = 0.85 * self.global_markers[g_idx] + 0.15 * pt
        novel = transformed_markers[min_d > merge_dist_mm]
        if len(novel) > 0:
            self.global_markers = np.vstack((self.global_markers, novel))

    def _add_laser_frame(
        self, a: np.ndarray, b: np.ndarray, rgb_bgr: Optional[np.ndarray], idx: int
    ) -> tuple[int, int, float, float, bool]:
        import open3d as o3d

        h, w = a.shape[:2]
        s = w / 800.0
        ml, mask_l = _detect_markers_and_mask(a)
        mr, mask_r = _detect_markers_and_mask(b)
        markers_3d, dx_cur = _match_markers_raw_with_dx(ml, mr, self.calib, w, h, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm)
        if len(markers_3d) >= 4 and abs(dx_cur) <= 3.0 * s:
            self._epipolar_dx = dx_cur if self._epipolar_dx is None else (0.85 * self._epipolar_dx + 0.15 * dx_cur)

        relocalized = False
        # Rigid pose via 3D marker tracking (never silently reuse stale pose when markers fail)
        if len(markers_3d) >= 4 and (
            len(self.global_markers) == 0
            or (self.accepted_count <= 1 and len(self.global_markers) < 8 and len(markers_3d) >= len(self.global_markers) + 2)
        ):
            self._laser_frames.clear()
            self.global_pcd.clear()
            self.accepted_count = 0
            self.prev_transform = np.eye(4, dtype=np.float64)
            self.global_markers = markers_3d.copy()
            t_use = np.eye(4, dtype=np.float64)
            fitness, rmse, n_inliers = 1.0, 0.0, len(markers_3d)
            plane_c = markers_3d.mean(axis=0)
            _, _, vh = np.linalg.svd(markers_3d - plane_c)
            plane_n = vh[-1]
            if float(np.dot(plane_n, -plane_c)) < 0.0:
                plane_n = -plane_n
            self._plane_c = plane_c
            self._plane_n = plane_n
            self._workspace_radius = min(
                75.0,
                max(60.0, float(np.percentile(np.linalg.norm(markers_3d - plane_c, axis=1), 70))),
            )
        elif len(markers_3d) >= 3 and len(self.global_markers) >= 4:
            def _reloc_plausible(cand_t: np.ndarray, nin: int, r_err: float) -> bool:
                d_r = np.linalg.inv(self.prev_transform) @ cand_t
                c_a = float(np.clip((np.trace(d_r[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
                reloc_deg = float(np.degrees(np.arccos(c_a)))
                if reloc_deg > 75.0 and not (nin >= 5 and r_err <= 1.0):
                    return False
                return True

            relocalized = False
            aligned = _align_by_markers_ransac(
                markers_3d,
                self.global_markers,
                init_transform=self.prev_transform,
                inlier_thresh_mm=2.5,
                max_step_deg=35.0,
            )
            if aligned is None and self.missed_streak >= 2 and len(markers_3d) >= 4:
                g_cand = _align_by_markers_ransac(
                    markers_3d, self.global_markers, init_transform=None, inlier_thresh_mm=2.5
                )
                if g_cand is not None and _reloc_plausible(*g_cand):
                    aligned = g_cand
                    relocalized = True
            if aligned is None:
                self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
                return idx, 0, 0.0, 0.0, False
            t_use, n_inliers, rmse = aligned
            delta = np.linalg.inv(self.prev_transform) @ t_use
            cos_ang = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            step_deg = float(np.degrees(np.arccos(cos_ang)))
            if (not relocalized) and self.missed_streak >= 2 and len(markers_3d) >= 4 and step_deg > 25.0:
                g_aligned = _align_by_markers_ransac(
                    markers_3d, self.global_markers, init_transform=None, inlier_thresh_mm=2.5
                )
                if g_aligned is not None:
                    g_t, g_inl, g_rmse = g_aligned
                    if g_inl >= max(4, int(0.45 * len(markers_3d))) and g_rmse <= 1.3 and _reloc_plausible(g_t, g_inl, g_rmse):
                        t_use, n_inliers, rmse = g_t, g_inl, g_rmse
                        relocalized = True
                        step_deg = 0.0
            if n_inliers < 3 or (n_inliers == 3 and (rmse > 1.5 or step_deg > 20.0)):
                self._update_tracking(False, False, n_inliers / float(len(markers_3d)), float(rmse), len(markers_3d))
                return idx, 0, 0.0, float(rmse), False
            strong_reloc = relocalized or (n_inliers >= 4 and rmse <= 1.4 and step_deg <= 35.0) or (
                n_inliers >= max(5, int(0.5 * len(markers_3d))) and rmse <= 1.2
            )
            if rmse > 2.0 or (step_deg > 25.0 and not strong_reloc):
                self._update_tracking(False, False, n_inliers / float(len(markers_3d)), float(rmse), len(markers_3d))
                return idx, 0, 0.0, float(rmse), False
            if self.missed_streak >= 2 and step_deg > 20.0 and strong_reloc:
                relocalized = True
            fitness = n_inliers / float(len(markers_3d))
            if len(self.global_markers) < 40 and (
                (n_inliers >= 5 and rmse <= 1.1)
                or (n_inliers >= 4 and len(self.global_markers) < 14 and rmse <= 1.2)
            ):
                near_mask = markers_3d[:, 2] <= 370.0
                if near_mask.any():
                    t_markers = (t_use[:3, :3] @ markers_3d[near_mask].T).T + t_use[:3, 3]
                    self._merge_markers(t_markers, update_existing=(n_inliers >= 5 and rmse <= 1.1))
        elif len(self.global_markers) >= 4:
            self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
            return idx, 0, 0.0, 0.0, False
        elif idx < 12:
            # Wait for markers during initial frames so ICP fallback never poisons global_pcd
            self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
            return idx, 0, 0.0, 0.0, False
        else:
            relocalized = False
            # Markerless ICP fallback only before global_markers is ever initialized
            curves_l = _extract_laser_curves(a, exclude_mask=mask_l)
            curves_r = _extract_laser_curves(b, exclude_mask=mask_r)
            local_xyz = _match_laser_curves(
                curves_l, curves_r, self.calib, w, h, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm
            )
            if len(local_xyz) < 20:
                self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
                return idx, len(local_xyz), 0.0, 0.0, False
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(local_xyz)
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            if len(pcd.points) < 20:
                self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
                return idx, len(pcd.points), 0.0, 0.0, False
            if rgb_bgr is not None and self.rgb_calib is not None:
                pts_left = (_get_r1(self.calib, w, h).T @ np.asarray(pcd.points).T).T
                pcd.colors = o3d.utility.Vector3dVector(colorize_points_from_rgb(pts_left, rgb_bgr, self.rgb_calib))
            else:
                pcd.paint_uniform_color([0.2, 0.7, 1.0])
            pcd_ds = pcd.voxel_down_sample(voxel_size=self.voxel_size)
            if len(self.global_pcd.points) == 0:
                t_use = np.eye(4, dtype=np.float64)
                fitness, rmse = 1.0, 0.0
            else:
                target_ds = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size)
                reg_c = o3d.pipelines.registration.registration_icp(
                    pcd_ds,
                    target_ds,
                    max_correspondence_distance=10.0,
                    init=self.prev_transform,
                    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=35),
                )
                reg_f = o3d.pipelines.registration.registration_icp(
                    pcd_ds,
                    target_ds,
                    max_correspondence_distance=3.0,
                    init=reg_c.transformation,
                    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=45),
                )
                if reg_f.fitness < 0.25:
                    self._update_tracking(False, False, float(reg_f.fitness), float(reg_f.inlier_rmse), len(markers_3d))
                    return idx, len(pcd_ds.points), float(reg_f.fitness), float(reg_f.inlier_rmse), False
                t_use = reg_f.transformation
                fitness = float(reg_f.fitness)
                rmse = float(reg_f.inlier_rmse)
            self.prev_transform = t_use
            pcd_ds.transform(t_use)
            self.global_pcd += pcd_ds
            self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            self.accepted_count += 1
            self._update_tracking(True, False, float(fitness), float(rmse), len(markers_3d))
            return idx, len(pcd_ds.points), float(fitness), float(rmse), True

        flood_lit = (float(np.percentile(a, 75)) > 25.0) or (float((a >= 254).mean()) > 0.035)
        bl = classify_laser_bank(a)
        br = classify_laser_bank(b)
        bank_mismatch = bl in ("\\", "/") and br in ("\\", "/") and bl != br
        local_xyz = np.empty((0, 3), dtype=np.float64)
        local_cols: Optional[np.ndarray] = None
        if not flood_lit and not bank_mismatch:
            c_cam = n_cam = None
            if self._plane_c is not None and self._plane_n is not None:
                t_inv = np.linalg.inv(t_use)
                c_cam = t_inv[:3, :3] @ self._plane_c + t_inv[:3, 3]
                n_cam = t_inv[:3, :3] @ self._plane_n
            curves_l = _extract_laser_curves(a, exclude_mask=mask_l)
            curves_r = _extract_laser_curves(b, exclude_mask=mask_r)
            local_xyz = _match_laser_curves(
                curves_l,
                curves_r,
                self.calib,
                w,
                h,
                z_min_mm=self.z_min_mm,
                z_max_mm=self.z_max_mm,
                center_3d=c_cam,
                plane_n=n_cam,
                max_radius_mm=self._workspace_radius,
                dx_bias=self._epipolar_dx or 0.0,
            )

        self.prev_transform = t_use
        was_reloc = locals().get("relocalized", False)
        if len(local_xyz) > 0:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(local_xyz)
            if len(local_xyz) > 20:
                pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
                local_xyz = np.asarray(pcd.points, dtype=np.float64)
            if len(local_xyz) > 0 and rgb_bgr is not None and self.rgb_calib is not None:
                pts_left = (_get_r1(self.calib, w, h).T @ local_xyz.T).T
                local_cols = np.asarray(colorize_points_from_rgb(pts_left, rgb_bgr, self.rgb_calib), dtype=np.float64)
                pcd.colors = o3d.utility.Vector3dVector(local_cols)
            elif len(local_xyz) > 0:
                pcd.paint_uniform_color([0.2, 0.7, 1.0])
            self._laser_frames.append((markers_3d, local_xyz, local_cols, t_use.copy()))
            if len(local_xyz) > 0:
                pcd_ds = pcd.voxel_down_sample(voxel_size=self.voxel_size)
                pcd_ds.transform(t_use)
                self.global_pcd += pcd_ds
                self.accepted_count += 1
                self.laser_bank_counts[bl] = self.laser_bank_counts.get(bl, 0) + 1
                if self.accepted_count % 15 == 0:
                    self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
                self._update_tracking(True, was_reloc, float(fitness), float(rmse), len(markers_3d))
                return idx, len(pcd_ds.points), float(fitness), float(rmse), True
            self._update_tracking(False, False, float(fitness), float(rmse), len(markers_3d))
            return idx, 0, float(fitness), float(rmse), False

        self._laser_frames.append((markers_3d, local_xyz, local_cols, t_use.copy()))
        if flood_lit:
            self.accepted_count += 1
            self._update_tracking(True, was_reloc, float(fitness), float(rmse), len(markers_3d))
            return idx, 0, float(fitness), float(rmse), True
        self._update_tracking(False, False, float(fitness), float(rmse), len(markers_3d))
        return idx, 0, float(fitness), float(rmse), False

    def _build_tsdf_frame(
        self,
        clean_depth: np.ndarray,
        ir_left: Optional[np.ndarray],
        pcd_obj,
        rgb_bgr: Optional[np.ndarray],
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Build a masked uint16 depth map and RGB uint8 image containing only the segmented object."""
        pts = np.asarray(pcd_obj.points, dtype=np.float64)
        if len(pts) == 0:
            return None
        h, w = clean_depth.shape[:2]
        fx, fy, cx, cy = _rectified_intrinsics(self.calib, w, h)
        z_ok = pts[:, 2] > 1e-6
        pts_v = pts[z_ok]
        u = np.rint(pts_v[:, 0] * fx / pts_v[:, 2] + cx).astype(int)
        v = np.rint(pts_v[:, 1] * fy / pts_v[:, 2] + cy).astype(int)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not inb.any():
            return None
        obj_mask = np.zeros((h, w), dtype=bool)
        obj_mask[v[inb], u[inb]] = True
        pad_m = np.pad(obj_mask, 1, mode="constant", constant_values=False)
        dil_mask = np.zeros((h, w), dtype=bool)
        for dy in range(3):
            for dx in range(3):
                dil_mask |= pad_m[dy : dy + h, dx : dx + w]
        obj_depth = np.where(dil_mask & (clean_depth > 0), clean_depth, 0).astype(np.uint16)
        if int((obj_depth > 0).sum()) < 50:
            return None

        if ir_left is not None and ir_left.shape[:2] == (h, w):
            color_img = np.repeat(ir_left[:, :, None], 3, axis=2).astype(np.uint8)
        else:
            color_img = np.full((h, w, 3), 200, dtype=np.uint8)
        if rgb_bgr is not None and self.rgb_calib is not None:
            vv, uu = np.nonzero(obj_depth > 0)
            zz = obj_depth[vv, uu].astype(np.float64) * 0.01
            p_v = np.column_stack(((uu - cx) * zz / fx, (vv - cy) * zz / fy, zz))
            p_v_left = (_get_r1(self.calib, w, h).T @ p_v.T).T
            rgb01 = np.asarray(colorize_points_from_rgb(p_v_left, rgb_bgr, self.rgb_calib), dtype=np.float64)
            color_img[vv, uu] = (rgb01 * 255.0).clip(0, 255).astype(np.uint8)
        return obj_depth, color_img

    def _relocalize_full_field(
        self, pcd_ds, target_ds, markers_3d: np.ndarray
    ) -> Optional[tuple[np.ndarray, float, float]]:
        """Attempt global relocalization after repeated full-field tracking misses."""
        import open3d as o3d

        reg_mod = o3d.pipelines.registration
        p2pl = reg_mod.TransformationEstimationPointToPlane()
        min_reloc_fit = max(0.65, self.min_fitness + 0.20)

        def accept_reloc(reg, min_fit_override: Optional[float] = None, max_rmse_override: Optional[float] = None) -> bool:
            req_fit = min_reloc_fit if min_fit_override is None else min_fit_override
            req_rmse = 0.80 if max_rmse_override is None else max_rmse_override
            if reg.fitness < req_fit or reg.inlier_rmse > req_rmse:
                return False
            if self._ff_axis is not None:
                tilt = float(np.dot(reg.transformation[:3, :3] @ self._ff_axis, self._ff_axis))
                if tilt < 0.92:
                    return False
            return True

        # Tier 1: Global marker RANSAC + fine point-to-plane ICP
        if len(markers_3d) >= 4 and len(self.global_markers) >= 4:
            aligned = _align_by_markers_ransac(
                markers_3d, self.global_markers, init_transform=None, inlier_thresh_mm=3.0
            )
            if aligned is not None:
                reg = reg_mod.registration_icp(
                    pcd_ds, target_ds, 2.0, aligned[0], p2pl, reg_mod.ICPConvergenceCriteria(max_iteration=50)
                )
                if accept_reloc(reg):
                    return reg.transformation.copy(), float(reg.fitness), float(reg.inlier_rmse)

        # Tier 2: Bounded +-90 deg yaw sweep around known turntable axis/pivot (never 360-deg fold)
        if self._ff_axis is not None and self._ff_pivot is not None:
            cands: list[tuple[float, np.ndarray]] = []
            crit_c = reg_mod.ICPConvergenceCriteria(max_iteration=15)
            for deg in range(-90, 91, 15):
                r_rot = _axis_angle_to_mat(self._ff_axis, float(np.deg2rad(deg)))
                t_rot = np.eye(4, dtype=np.float64)
                t_rot[:3, :3] = r_rot
                t_rot[:3, 3] = self._ff_pivot - r_rot @ self._ff_pivot
                init_c = t_rot @ self.prev_transform
                reg_c = reg_mod.registration_icp(pcd_ds, target_ds, 8.0, init_c, p2pl, crit_c)
                cands.append((float(reg_c.fitness), reg_c.transformation.copy()))
            cands.sort(key=lambda x: x[0], reverse=True)
            best_reg = None
            for _, cand_t in cands[:2]:
                reg_f = reg_mod.registration_icp(
                    pcd_ds, target_ds, 2.5, cand_t, p2pl, reg_mod.ICPConvergenceCriteria(max_iteration=35)
                )
                if accept_reloc(reg_f, min_fit_override=0.70, max_rmse_override=0.75) and (
                    best_reg is None or reg_f.fitness > best_reg.fitness
                ):
                    best_reg = reg_f
            if best_reg is not None:
                return best_reg.transformation.copy(), float(best_reg.fitness), float(best_reg.inlier_rmse)

        # Tier 3: FPFH + Fast Global Registration + fine ICP
        try:
            src_f = pcd_ds.voxel_down_sample(voxel_size=3.0)
            dst_f = target_ds.voxel_down_sample(voxel_size=3.0)
            if len(src_f.points) >= 30 and len(dst_f.points) >= 30:
                src_f.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6.0, max_nn=30))
                dst_f.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6.0, max_nn=30))
                fpfh_r = o3d.geometry.KDTreeSearchParamHybrid(radius=15.0, max_nn=100)
                src_feat = reg_mod.compute_fpfh_feature(src_f, fpfh_r)
                dst_feat = reg_mod.compute_fpfh_feature(dst_f, fpfh_r)
                fgr = reg_mod.registration_fgr_based_on_feature_matching(
                    src_f, dst_f, src_feat, dst_feat,
                    reg_mod.FastGlobalRegistrationOption(maximum_correspondence_distance=4.5),
                )
                reg_f = reg_mod.registration_icp(
                    pcd_ds, target_ds, 2.5, fgr.transformation, p2pl, reg_mod.ICPConvergenceCriteria(max_iteration=40)
                )
                if accept_reloc(reg_f):
                    return reg_f.transformation.copy(), float(reg_f.fitness), float(reg_f.inlier_rmse)
        except Exception:
            pass
        return None

    def add_frame(
        self,
        a: np.ndarray,
        b: np.ndarray,
        rgb_bgr: Optional[np.ndarray] = None,
        ir_right: Optional[np.ndarray] = None,
    ) -> tuple[int, int, float, float, bool]:
        """Process and fuse one frame; returns (frame_idx, frame_pts, fitness, rmse, accepted)."""
        import open3d as o3d

        idx = self.frame_count
        self.frame_count += 1
        if self.mode == "laser":
            return self._add_laser_frame(a, b, rgb_bgr, idx)

        clean_depth = (
            _clean_full_field_depth(a, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm)
            if int((a > 0).sum()) >= 400
            else np.asarray(a, dtype=np.uint16)
        )

        h_d, w_d = clean_depth.shape[:2]
        markers_3d = np.empty((0, 3), dtype=np.float64)
        if b is not None and ir_right is not None and b.ndim == 2 and ir_right.ndim == 2:
            ml_ff, _ = _detect_markers_and_mask(b)
            mr_ff, _ = _detect_markers_and_mask(ir_right)
            markers_3d = _match_markers_raw(
                ml_ff, mr_ff, self.calib, w_d, h_d, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm
            )
        elif b is not None and b.ndim == 2:
            ml_ff, _ = _detect_markers_and_mask(b)
            if ml_ff:
                fx, fy, cx0, cy0 = _rectified_intrinsics(self.calib, w_d, h_d)
                m_pts: list[list[float]] = []
                for mx, my, _ in ml_ff:
                    ix, iy = int(round(mx)), int(round(my))
                    if 2 <= ix < w_d - 2 and 2 <= iy < h_d - 2:
                        patch = clean_depth[iy - 2 : iy + 3, ix - 2 : ix + 3]
                        valid_z = patch[patch > 0].astype(np.float64) * 0.01
                        valid_z = valid_z[(valid_z >= self.z_min_mm) & (valid_z <= self.z_max_mm)]
                        if len(valid_z) >= 3:
                            mz = float(np.median(valid_z))
                            m_pts.append([(mx - cx0) * mz / fx, (my - cy0) * mz / fy, mz])
                if m_pts:
                    markers_3d = np.asarray(m_pts, dtype=np.float64)

        is_first_frame = len(self.global_pcd.points) == 0
        if is_first_frame and len(markers_3d) >= 4 and self._plane_c is None:
            pc = markers_3d.mean(axis=0)
            _, _, pvh = np.linalg.svd(markers_3d - pc, full_matrices=False)
            pn = pvh[-1]
            if float(np.dot(pn, -pc)) < 0.0:
                pn = -pn
            self._plane_c, self._plane_n = pc, pn

        # Attempt marker lock up front so turntable cropping can use the calibrated cylinder workspace
        t_marker: Optional[np.ndarray] = None
        marker_locked = False
        marker_reloc = False
        m_inl, m_rmse = 0, 999.0
        if (not is_first_frame) and len(markers_3d) >= 4 and len(self.global_markers) >= 4:
            aligned = _align_by_markers_ransac(
                markers_3d, self.global_markers, init_transform=self.prev_transform, inlier_thresh_mm=2.5
            )
            if aligned is None and self._ff_missed_streak >= 2:
                aligned = _align_by_markers_ransac(
                    markers_3d, self.global_markers, init_transform=None, inlier_thresh_mm=2.5
                )
                marker_reloc = aligned is not None
            if aligned is not None and aligned[1] >= 4 and aligned[2] <= 1.8:
                t_marker, m_inl, m_rmse = aligned
                marker_locked = True

        pcd = depth_to_open3d_pcd(
            clean_depth, b, self.calib, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm,
            rgb_bgr=rgb_bgr, rgb_calib=self.rgb_calib, clean_edges=False,
        )

        cropped_by_plane = False
        if self._plane_c is not None and self._plane_n is not None and (is_first_frame or marker_locked) and len(pcd.points) > 0:
            t_pose = np.eye(4, dtype=np.float64) if is_first_frame else t_marker
            t_inv = np.linalg.inv(t_pose)
            c_cam = t_inv[:3, :3] @ self._plane_c + t_inv[:3, 3]
            n_cam = t_inv[:3, :3] @ self._plane_n
            raw_pts = np.asarray(pcd.points)
            rel_c = raw_pts - c_cam
            h_ab = rel_c @ n_cam
            rad_c = np.linalg.norm(rel_c - np.outer(h_ab, n_cam), axis=1)
            keep_ws = (h_ab >= 2.0) & (h_ab <= 280.0) & (rad_c <= 115.0)
            if int(keep_ws.sum()) >= 150:
                pcd = pcd.select_by_index(np.nonzero(keep_ws)[0])
                cropped_by_plane = True

        if (not cropped_by_plane) and self.remove_plane and len(pcd.points) >= 300:
            pcd = remove_turntable_plane(pcd)

        # In full-field mode, strip small isolated clusters (e.g. turntable markers) via coarse DBSCAN
        if len(pcd.points) >= 150:
            pcd_c = pcd.voxel_down_sample(voxel_size=max(1.5, self.voxel_size * 2.0))
            if len(pcd_c.points) >= 30:
                labels = np.array(pcd_c.cluster_dbscan(eps=10.0, min_points=5))
                valid_labels = labels[labels >= 0]
                if len(valid_labels) > 0:
                    counts = np.bincount(valid_labels)
                    keep_ids = set(np.nonzero(counts >= max(20, int(0.05 * len(pcd_c.points))))[0].tolist())
                    if keep_ids:
                        keep_c_idx = np.nonzero(np.isin(labels, list(keep_ids)))[0]
                        c_keep = np.asarray(pcd_c.select_by_index(keep_c_idx).points)
                        raw_pts = np.asarray(pcd.points)
                        try:
                            from scipy.spatial import cKDTree as _cKDTree

                            d_nn, _ = _cKDTree(c_keep).query(raw_pts, k=1, workers=-1)
                            keep_idx = np.nonzero(d_nn <= max(3.5, self.voxel_size * 3.0))[0]
                            if len(keep_idx) >= 150:
                                pcd = pcd.select_by_index(keep_idx)
                        except ImportError:
                            pcd = pcd_c.select_by_index(keep_c_idx)

        if len(pcd.points) < 150:
            self._update_tracking(False, False, 0.0, 0.0, len(markers_3d))
            return idx, len(pcd.points), 0.0, 0.0, False

        pcd_ds = pcd.voxel_down_sample(voxel_size=self.voxel_size)

        if is_first_frame:
            pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))
            self.keyframes.append((o3d.geometry.PointCloud(pcd_ds), np.eye(4, dtype=np.float64)))
            self._ff_kf_markers.append(markers_3d.copy() if len(markers_3d) > 0 else np.empty((0, 3), dtype=np.float64))
            tsdf_pair = self._build_tsdf_frame(clean_depth, b, pcd, rgb_bgr)
            if tsdf_pair is not None:
                self._ff_tsdf_frames.append((tsdf_pair[0], tsdf_pair[1], 0))
            self.last_kf_transform = np.eye(4, dtype=np.float64)
            self.global_pcd += pcd_ds
            self._merge_markers(markers_3d)
            self._ff_last_ts = time.monotonic()
            self._ff_pivot = np.asarray(pcd_ds.get_center(), dtype=np.float64)
            self.accepted_count += 1
            self._update_tracking(True, False, 1.0, 0.0, len(markers_3d))
            return idx, len(pcd_ds.points), 1.0, 0.0, True

        now = time.monotonic()
        pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))
        target_ds = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size)
        target_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))

        init_t = t_marker if (marker_locked and t_marker is not None) else self.prev_transform

        if not marker_locked and self._ff_axis is not None and self._ff_omega > 0.01 and self._ff_pivot is not None:
            dt_pred = min(3.0, max(0.0, now - self._ff_last_ts))
            if dt_pred > 0.02:
                r_pred = _axis_angle_to_mat(self._ff_axis, self._ff_omega * dt_pred)
                t_pred = np.eye(4, dtype=np.float64)
                t_pred[:3, :3] = r_pred
                t_pred[:3, 3] = self._ff_pivot - r_pred @ self._ff_pivot
                init_t = t_pred @ self.prev_transform

        if not marker_locked:
            coarse_dist = 12.0 if self._ff_missed_streak >= 2 else 6.0
            reg_coarse = o3d.pipelines.registration.registration_icp(
                pcd_ds,
                target_ds,
                max_correspondence_distance=coarse_dist,
                init=init_t,
                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
            )
            init_t = reg_coarse.transformation

        reg_fine = o3d.pipelines.registration.registration_icp(
            pcd_ds,
            target_ds,
            max_correspondence_distance=1.5 if marker_locked else 3.0,
            init=init_t,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        t_cand = reg_fine.transformation
        fit_use = float(reg_fine.fitness)
        rmse_use = float(reg_fine.inlier_rmse)
        if marker_locked and t_marker is not None:
            d_m = np.linalg.inv(t_marker) @ reg_fine.transformation
            m_trans = float(np.linalg.norm(reg_fine.transformation[:3, 3] - t_marker[:3, 3]))
            m_deg = float(np.degrees(np.arccos(np.clip((np.trace(d_m[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))
            if not (reg_fine.fitness >= 0.40 and reg_fine.inlier_rmse <= 0.9 and m_trans <= 1.5 and m_deg <= 1.5):
                t_cand = t_marker
                fit_use = m_inl / float(len(markers_3d))
                rmse_use = float(m_rmse)

        # Reject drifted/jumped/flipped ICP poses using centroid shift, turntable axis tilt, and spin direction
        delta = np.linalg.inv(self.prev_transform) @ t_cand
        obj_center = np.asarray(pcd_ds.get_center(), dtype=np.float64)
        p_prev = self.prev_transform[:3, :3] @ obj_center + self.prev_transform[:3, 3]
        p_new = t_cand[:3, :3] @ obj_center + t_cand[:3, 3]
        step_trans = float(np.linalg.norm(p_new - p_prev))
        cos_ang = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        step_deg = float(np.degrees(np.arccos(cos_ang)))
        dt_since_acc = max(0.1, now - self._ff_last_ts)
        max_step_trans = 60.0 if marker_locked else min(45.0, max(18.0, 25.0 * dt_since_acc + 3.0 * self._ff_missed_streak))
        max_step_deg = 65.0 if marker_locked else min(50.0, max(20.0, 28.0 * dt_since_acc + 4.0 * self._ff_missed_streak))
        min_fit_req = max(0.45, self.min_fitness) if (not marker_locked and self._ff_missed_streak >= 2) else self.min_fitness
        max_rmse_req = 1.0 if (not marker_locked and self._ff_missed_streak >= 2) else 1.2
        axis_ok = True
        d_ang_signed = 0.0
        if self._ff_axis is not None:
            tilt_cos = float(np.dot(t_cand[:3, :3] @ self._ff_axis, self._ff_axis))
            d_r_w = t_cand[:3, :3] @ self.prev_transform[:3, :3].T
            v_skew = 0.5 * np.array(
                [d_r_w[2, 1] - d_r_w[1, 2], d_r_w[0, 2] - d_r_w[2, 0], d_r_w[1, 0] - d_r_w[0, 1]],
                dtype=np.float64,
            )
            d_ang_signed = float(np.arctan2(float(np.dot(v_skew, self._ff_axis)), 0.5 * (np.trace(d_r_w) - 1.0)))
            if tilt_cos < 0.90 or ((not marker_reloc) and self._ff_omega > 0.02 and d_ang_signed < -0.14):
                axis_ok = False
        if marker_locked:
            accepted = axis_ok and (marker_reloc or (step_trans <= max_step_trans and step_deg <= max_step_deg))
        else:
            accepted = (
                axis_ok
                and fit_use >= min_fit_req
                and rmse_use <= max_rmse_req
                and step_trans <= max_step_trans
                and step_deg <= max_step_deg
            )
        recovered = bool(accepted and marker_reloc)
        t_use = t_cand
        if not accepted and self.missed_streak >= 3:
            reloc = self._relocalize_full_field(pcd_ds, target_ds, markers_3d)
            if reloc is not None:
                t_use, fit_use, rmse_use = reloc
                accepted = True
                recovered = True

        if accepted:
            if not recovered:
                if self._ff_axis is None:
                    ax_g, ang_g = _rodrigues_axis_angle(t_use[:3, :3])
                    if ang_g >= 0.21:
                        self._ff_axis = ax_g
                        dt_init = max(0.1, now - self._ff_last_ts)
                        self._ff_omega = ang_g / dt_init
                else:
                    dt_acc = now - self._ff_last_ts
                    if 0.02 < dt_acc < 2.0 and 0.005 < d_ang_signed < 0.8:
                        inst_w = d_ang_signed / dt_acc
                        self._ff_omega = inst_w if self._ff_omega <= 0.0 else (0.7 * self._ff_omega + 0.3 * inst_w)
            self._ff_last_ts = now
            self.prev_transform = t_use
            if len(markers_3d) >= 4:
                t_m = (self.prev_transform[:3, :3] @ markers_3d.T).T + self.prev_transform[:3, 3]
                self._merge_markers(t_m)
            kf_delta = np.linalg.inv(self.last_kf_transform) @ self.prev_transform
            kf_cos = float(np.clip((np.trace(kf_delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            kf_deg = float(np.degrees(np.arccos(kf_cos)))
            if kf_deg >= 5.0 or recovered:
                if len(self.keyframes) < 120:
                    kf_idx = len(self.keyframes)
                    self.keyframes.append((o3d.geometry.PointCloud(pcd_ds), self.prev_transform.copy()))
                    self._ff_kf_markers.append(
                        markers_3d.copy() if len(markers_3d) > 0 else np.empty((0, 3), dtype=np.float64)
                    )
                    if len(self._ff_tsdf_frames) < 90:
                        tsdf_pair = self._build_tsdf_frame(clean_depth, b, pcd, rgb_bgr)
                        if tsdf_pair is not None:
                            self._ff_tsdf_frames.append((tsdf_pair[0], tsdf_pair[1], kf_idx))
                self.last_kf_transform = self.prev_transform.copy()
                pcd_ds.transform(self.prev_transform)
                self.global_pcd += pcd_ds
                self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            self.accepted_count += 1
        self._update_tracking(accepted, recovered, fit_use, rmse_use, len(markers_3d))

        return idx, len(pcd_ds.points), fit_use, rmse_use, accepted

    def _finalize_laser(self):
        """Run 360-deg marker bundle adjustment, re-fuse laser points, and orient normals toward cameras."""
        import open3d as o3d

        if len(self._laser_frames) >= 2 and len(self.global_markers) >= 4:
            frame_markers = [rec[0] for rec in self._laser_frames]
            init_poses = [rec[3] for rec in self._laser_frames]
            merged_m, poses, rmses, inlier_counts = _bundle_adjust_laser_frames(
                frame_markers, init_poses, self.global_markers
            )
            self.global_markers = merged_m

            # Fit exact 360-deg turntable plane & center from bundle-adjusted markers
            g_plane_c = merged_m.mean(axis=0)
            _, _, g_vh = np.linalg.svd(merged_m - g_plane_c, full_matrices=False)
            g_plane_n = g_vh[-1]
            if float(np.dot(g_plane_n, -g_plane_c)) < 0.0:
                g_plane_n = -g_plane_n
            g_inl = merged_m[np.abs((merged_m - g_plane_c) @ g_plane_n) <= 3.0]
            if len(g_inl) >= 6:
                g_plane_c = g_inl.mean(axis=0)
                _, _, g_vh2 = np.linalg.svd(g_inl - g_plane_c, full_matrices=False)
                g_plane_n = g_vh2[-1]
                if float(np.dot(g_plane_n, -g_plane_c)) < 0.0:
                    g_plane_n = -g_plane_n
            g_ws_rad = (
                min(72.0, max(58.0, float(np.percentile(np.linalg.norm(g_inl - g_plane_c, axis=1), 70))))
                if len(g_inl) >= 6
                else 70.0
            )

            all_pts_raw: list[np.ndarray] = []
            all_views_raw: list[np.ndarray] = []
            all_cols_raw: list[np.ndarray] = []
            n_nonempty = sum(1 for rec in self._laser_frames if len(rec[1]) > 0)
            n_vstrict = sum(
                1 for (_, l_xyz, _, _), rmse, nin in zip(self._laser_frames, rmses, inlier_counts)
                if len(l_xyz) > 0 and nin >= 5 and rmse <= 0.9
            )
            n_strict = sum(
                1 for (_, l_xyz, _, _), rmse, nin in zip(self._laser_frames, rmses, inlier_counts)
                if len(l_xyz) > 0 and nin >= 4 and rmse <= 1.15
            )
            if n_vstrict >= 40 and n_vstrict >= int(0.65 * n_nonempty):
                min_inliers, max_rmse = 5, 0.9
            elif n_strict >= 15:
                min_inliers, max_rmse = 4, 1.15
            else:
                min_inliers, max_rmse = 4, 1.4
            def _gather_laser_points(poses_in: list[np.ndarray]):
                pts_out: list[np.ndarray] = []
                views_out: list[np.ndarray] = []
                cols_out: list[np.ndarray] = []
                for (_, l_xyz, l_cols, _), pose, rmse, nin in zip(
                    self._laser_frames, poses_in, rmses, inlier_counts
                ):
                    if len(l_xyz) == 0 or nin < min_inliers or rmse > max_rmse:
                        continue
                    pts_w = (pose[:3, :3] @ l_xyz.T).T + pose[:3, 3]
                    rel_w = pts_w - g_plane_c
                    h_w = rel_w @ g_plane_n
                    keep_h = (h_w >= 2.2) & (h_w <= 280.0)
                    if not keep_h.any():
                        continue
                    pts_w = pts_w[keep_h]
                    pts_out.append(pts_w)
                    view_vec = pose[:3, 3][None, :] - pts_w
                    vnorm = np.linalg.norm(view_vec, axis=1, keepdims=True)
                    views_out.append(view_vec / np.maximum(vnorm, 1e-8))
                    if l_cols is not None and len(l_cols) == len(keep_h):
                        cols_out.append(l_cols[keep_h])
                    else:
                        cols_out.append(np.tile(np.array([[0.2, 0.7, 1.0]]), (len(pts_w), 1)))
                return pts_out, views_out, cols_out

            all_pts_raw, all_views_raw, all_cols_raw = _gather_laser_points(poses)
            if not all_pts_raw:
                return None

            # Bounded per-frame Point-to-Plane ICP polish eliminates +-0.7-1.2mm marker disparity jitter
            if len(self._laser_frames) >= 20:
                ref_pts0 = np.vstack(all_pts_raw)
                ref_rel0 = ref_pts0 - g_plane_c
                ref_h0 = ref_rel0 @ g_plane_n
                ref_rad0 = np.linalg.norm(ref_rel0 - np.outer(ref_h0, g_plane_n), axis=1)
                ref_ws = ref_pts0[ref_rad0 <= g_ws_rad]
                if len(ref_ws) >= 300:
                    ref_ba = o3d.geometry.PointCloud()
                    ref_ba.points = o3d.utility.Vector3dVector(ref_ws)
                    ref_ba = ref_ba.voxel_down_sample(voxel_size=0.4)
                    if len(ref_ba.points) >= 150:
                        ref_ba.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
                        reg_mod = o3d.pipelines.registration
                        p2pl_l = reg_mod.TransformationEstimationPointToPlane()
                        crit_l = reg_mod.ICPConvergenceCriteria(max_iteration=15)
                        poses_pol = [p.copy() for p in poses]
                        for fi, ((_, l_xyz, _, _), pose, rmse, nin) in enumerate(
                            zip(self._laser_frames, poses, rmses, inlier_counts)
                        ):
                            if len(l_xyz) < 40 or nin < min_inliers or rmse > max_rmse:
                                continue
                            fp = o3d.geometry.PointCloud()
                            fp.points = o3d.utility.Vector3dVector(l_xyz)
                            reg = reg_mod.registration_icp(fp, ref_ba, 1.6, pose, p2pl_l, crit_l)
                            d_p = np.linalg.inv(pose) @ reg.transformation
                            c_l = l_xyz.mean(axis=0)
                            shift = float(
                                np.linalg.norm(
                                    (reg.transformation[:3, :3] @ c_l + reg.transformation[:3, 3])
                                    - (pose[:3, :3] @ c_l + pose[:3, 3])
                                )
                            )
                            ang_d = float(
                                np.degrees(np.arccos(np.clip((np.trace(d_p[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)))
                            )
                            if (
                                reg.fitness >= 0.65
                                and reg.inlier_rmse <= 0.65
                                and shift <= 1.4
                                and ang_d <= 1.4
                            ):
                                poses_pol[fi] = reg.transformation.copy()
                        poses = poses_pol
                        all_pts_raw, all_views_raw, all_cols_raw = _gather_laser_points(poses)
                        if not all_pts_raw:
                            return None

            pts_cat = np.vstack(all_pts_raw)
            views_cat = np.vstack(all_views_raw)
            cols_cat = np.vstack(all_cols_raw) if len(all_cols_raw) == len(all_pts_raw) else None

            # Pass 1: crop around marker plane center to locate the bust centroid without backdrop
            rel_cat = pts_cat - g_plane_c
            h_cat = rel_cat @ g_plane_n
            rad_cat = np.linalg.norm(rel_cat - np.outer(h_cat, g_plane_n), axis=1)
            keep_w = rad_cat <= g_ws_rad

            # Re-center radial crop on the inner bust cluster so off-center markers never clip one side
            bust_ctr = g_plane_c
            if keep_w.sum() >= 300 and len(self._laser_frames) >= 40:
                p1 = o3d.geometry.PointCloud()
                p1.points = o3d.utility.Vector3dVector(pts_cat[keep_w])
                p1 = p1.voxel_down_sample(voxel_size=max(0.5, self.voxel_size))
                lbl1 = np.array(p1.cluster_dbscan(eps=8.0, min_points=15))
                vl1 = lbl1[lbl1 >= 0]
                if len(vl1) > 0:
                    cnt1 = np.bincount(vl1)
                    lg1 = int(np.argmax(cnt1))
                    cands1 = np.nonzero(cnt1 >= min(300, int(cnt1[lg1])))[0]
                    pts1 = np.asarray(p1.points)
                    best1, best_sc1 = lg1, -1.0
                    for cid in cands1.tolist():
                        cp = pts1[lbl1 == cid]
                        crel = cp - g_plane_c
                        ch = crel @ g_plane_n
                        crad = float(np.median(np.linalg.norm(crel - np.outer(ch, g_plane_n), axis=1)))
                        sc = float(cnt1[cid]) / (1.0 + (crad / 30.0) ** 3)
                        if sc > best_sc1:
                            best_sc1, best1 = sc, cid
                    bust_c = pts1[lbl1 == best1].mean(axis=0)
                    bust_ctr = bust_c
                    rel_b = pts_cat - bust_c
                    hb = rel_b @ g_plane_n
                    rad_b = np.linalg.norm(rel_b - np.outer(hb, g_plane_n), axis=1)
                    keep_w = (rad_b <= 62.0) & (rad_cat <= 85.0)

            if not keep_w.any():
                return None

            pts_cat = pts_cat[keep_w]
            views_cat = views_cat[keep_w]
            cols_cat = cols_cat[keep_w] if cols_cat is not None else np.tile(np.array([[0.2, 0.7, 1.0]]), (len(pts_cat), 1))

            if len(pts_cat) > 0:
                raw_pcd = o3d.geometry.PointCloud()
                raw_pcd.points = o3d.utility.Vector3dVector(pts_cat)
                raw_pcd.colors = o3d.utility.Vector3dVector(cols_cat)

                pcd = raw_pcd.voxel_down_sample(voxel_size=self.voxel_size)
                is_sparse = len(pcd.points) < 20000
                if len(pcd.points) > 50:
                    pcd, _ = pcd.remove_statistical_outlier(
                        nb_neighbors=25, std_ratio=1.5 if is_sparse else 1.35
                    )
                    if len(pcd.points) > 100:
                        nb_rad = 4 if is_sparse else (8 if self.voxel_size <= 0.25 else 6)
                        rad_r = 2.5 if is_sparse else 2.0
                        pcd_rad, _ = pcd.remove_radius_outlier(nb_points=nb_rad, radius=rad_r)
                        if len(pcd_rad.points) >= int(0.65 * len(pcd.points)):
                            pcd = pcd_rad
                    eps_pre = 8.0 if is_sparse else (3.0 if self.voxel_size <= 0.25 else 4.5)
                    min_p_pre = 10 if is_sparse else 20
                    labels = np.array(pcd.cluster_dbscan(eps=eps_pre, min_points=min_p_pre))
                    valid_labels = labels[labels >= 0]
                    if len(valid_labels) > 0:
                        counts = np.bincount(valid_labels)
                        largest_id = int(np.argmax(counts))
                        pts_arr = np.asarray(pcd.points)
                        if is_sparse and int(counts[largest_id]) < int(0.70 * len(pcd.points)):
                            keep_ids = np.nonzero(counts >= max(30, int(0.05 * len(pcd.points))))[0]
                            if len(keep_ids) > 0:
                                pcd = pcd.select_by_index(np.nonzero(np.isin(labels, keep_ids))[0])
                        else:
                            min_cand = min(300, int(counts[largest_id]))
                            cands = np.nonzero(counts >= min_cand)[0]
                            if len(cands) > 1 and len(self._laser_frames) >= 40:
                                best_id, best_score = largest_id, -1.0
                                for cid in cands.tolist():
                                    c_pts = pts_arr[labels == cid]
                                    c_rel = c_pts - g_plane_c
                                    c_h = c_rel @ g_plane_n
                                    c_rad = float(np.median(np.linalg.norm(c_rel - np.outer(c_h, g_plane_n), axis=1)))
                                    sc = float(counts[cid]) / (1.0 + (c_rad / 30.0) ** 3)
                                    if sc > best_score:
                                        best_score, best_id = sc, cid
                                pcd = pcd.select_by_index(np.nonzero(labels == best_id)[0])
                            elif len(self._laser_frames) >= 40 or int(counts[largest_id]) >= int(0.70 * len(pcd.points)):
                                pcd = pcd.select_by_index(np.nonzero(labels == largest_id)[0])
                            else:
                                keep_ids = np.nonzero(counts >= max(50, int(0.15 * len(pcd.points))))[0]
                                if len(keep_ids) > 0:
                                    pcd = pcd.select_by_index(np.nonzero(np.isin(labels, keep_ids))[0])
                if len(pcd.points) >= 10:
                    # 2-pass quadratic MLS projection with full-radius k_mls=90 neighborhood and quad damping
                    if len(pcd.points) >= 100:
                        mls_r = 2.2 if is_sparse else (1.0 if self.voxel_size <= 0.15 else 1.4)
                        mls_sig2 = 2.0 * (0.5 * mls_r) ** 2
                        mls_pts = np.asarray(pcd.points, dtype=np.float64).copy()
                        reg_mat = np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4])
                        try:
                            from scipy.spatial import cKDTree as _cKDTree
                        except ImportError:
                            _cKDTree = None
                        for _ in range(2):
                            if _cKDTree is not None:
                                tree_s = _cKDTree(mls_pts)
                                k_mls = min(90, len(mls_pts))
                                d_knn, idx_knn = tree_s.query(mls_pts, k=k_mls, workers=-1)
                                nb = mls_pts[idx_knn]  # (N, K, 3)
                                d2 = d_knn * d_knn
                                in_r = d_knn <= mls_r
                                min_k = min(16, k_mls)
                                too_few = in_r.sum(axis=1) < min_k
                                if np.any(too_few):
                                    in_r[too_few, :min_k] = True
                                w = np.where(in_r, np.exp(-d2 / mls_sig2), 0.0)
                                w_sum = w.sum(axis=1, keepdims=True)
                                ok_w = w_sum[:, 0] > 1e-12
                                w[ok_w] /= w_sum[ok_w]
                                ctr = (nb * w[:, :, None]).sum(axis=1)  # (N, 3)
                                diff = nb - ctr[:, None, :]  # (N, K, 3)
                                cov = np.einsum("nk,nki,nkj->nij", w, diff, diff)
                                _, eigvecs = np.linalg.eigh(cov)
                                vh_m = eigvecs[:, :, ::-1].transpose(0, 2, 1)
                                loc = np.einsum("nki,nji->nkj", diff, vh_m)
                                u_m, v_m, z_m = loc[:, :, 0], loc[:, :, 1], loc[:, :, 2]
                                ones = np.ones_like(u_m)
                                mat_a = np.stack((u_m * u_m, u_m * v_m, v_m * v_m, u_m, v_m, ones), axis=2)
                                sw = np.sqrt(w)[:, :, None]
                                mat_aw = mat_a * sw
                                ata = np.einsum("nki,nkj->nij", mat_aw, mat_aw) + reg_mat[None, :, :]
                                atb = np.einsum("nki,nk->ni", mat_aw, z_m * np.sqrt(w))
                                coef = np.linalg.solve(ata, atb[..., None])[..., 0]
                                q_m = np.einsum("ni,nji->nj", mls_pts - ctr, vh_m)
                                z_fit = (
                                    coef[:, 0] * q_m[:, 0] ** 2
                                    + coef[:, 1] * q_m[:, 0] * q_m[:, 1]
                                    + coef[:, 2] * q_m[:, 1] ** 2
                                    + coef[:, 3] * q_m[:, 0]
                                    + coef[:, 4] * q_m[:, 1]
                                    + coef[:, 5]
                                )
                                keep_mls = (~ok_w) | (np.abs(q_m[:, 2] - z_fit) <= 1.0)
                                delta_z = np.clip(z_fit - q_m[:, 2], -0.85, 0.85)
                                q_proj = np.stack((q_m[:, 0], q_m[:, 1], q_m[:, 2] + delta_z), axis=1)
                                new_pts = np.where(ok_w[:, None], ctr + np.einsum("ni,nij->nj", q_proj, vh_m), mls_pts)
                                mls_pts = new_pts[keep_mls]
                            else:
                                tmp_pcd = o3d.geometry.PointCloud()
                                tmp_pcd.points = o3d.utility.Vector3dVector(mls_pts)
                                mls_tree = o3d.geometry.KDTreeFlann(tmp_pcd)
                                new_pts = mls_pts.copy()
                                keep_mls = np.ones(len(mls_pts), dtype=bool)
                                for pi in range(len(mls_pts)):
                                    _, n_idx, n_d2 = mls_tree.search_radius_vector_3d(mls_pts[pi], mls_r)
                                    if len(n_idx) < 16:
                                        _, n_idx, n_d2 = mls_tree.search_knn_vector_3d(mls_pts[pi], min(35, len(mls_pts)))
                                    if len(n_idx) < 6:
                                        continue
                                    nb = mls_pts[n_idx]
                                    w = np.exp(-np.asarray(n_d2, dtype=np.float64) / mls_sig2)
                                    w_sum = float(w.sum())
                                    if w_sum <= 1e-12:
                                        continue
                                    w /= w_sum
                                    ctr = (nb * w[:, None]).sum(axis=0)
                                    diff = nb - ctr
                                    _, _, vh_m = np.linalg.eigh((diff * w[:, None]).T @ diff)
                                    vh_m = vh_m[:, ::-1].T
                                    loc = diff @ vh_m.T
                                    u_m, v_m, z_m = loc[:, 0], loc[:, 1], loc[:, 2]
                                    mat_a = np.column_stack((u_m * u_m, u_m * v_m, v_m * v_m, u_m, v_m, np.ones_like(u_m)))
                                    mat_aw = mat_a * np.sqrt(w)[:, None]
                                    coef, *_ = np.linalg.lstsq(
                                        mat_aw.T @ mat_aw + reg_mat, mat_aw.T @ (z_m * np.sqrt(w)), rcond=None
                                    )
                                    q_m = (mls_pts[pi] - ctr) @ vh_m.T
                                    z_fit = (
                                        coef[0] * q_m[0] ** 2
                                        + coef[1] * q_m[0] * q_m[1]
                                        + coef[2] * q_m[1] ** 2
                                        + coef[3] * q_m[0]
                                        + coef[4] * q_m[1]
                                        + coef[5]
                                    )
                                    if abs(q_m[2] - z_fit) > 1.0:
                                        keep_mls[pi] = False
                                    else:
                                        dz = float(np.clip(z_fit - q_m[2], -0.85, 0.85))
                                        new_pts[pi] = ctr + np.array([q_m[0], q_m[1], q_m[2] + dz]) @ vh_m
                                mls_pts = new_pts[keep_mls]
                            if len(mls_pts) < 50:
                                break
                        if len(mls_pts) >= 50:
                            if pcd.has_colors():
                                old_cols = np.asarray(pcd.colors)
                                if _cKDTree is not None:
                                    _, c_idx = _cKDTree(np.asarray(pcd.points)).query(mls_pts, k=1, workers=-1)
                                    mls_cols = old_cols[c_idx]
                                else:
                                    col_tree = o3d.geometry.KDTreeFlann(pcd)
                                    mls_cols = np.array([old_cols[col_tree.search_knn_vector_3d(p, 1)[1][0]] for p in mls_pts])
                                pcd.points = o3d.utility.Vector3dVector(mls_pts)
                                pcd.colors = o3d.utility.Vector3dVector(np.clip(mls_cols, 0.0, 1.0))
                            else:
                                pcd.points = o3d.utility.Vector3dVector(mls_pts)

                    if len(pcd.points) > 100:
                        pcd_post, _ = pcd.remove_radius_outlier(nb_points=6, radius=2.0)
                        if len(pcd_post.points) >= int(0.75 * len(pcd.points)):
                            pcd = pcd_post
                        eps_post = 6.0 if is_sparse else (2.2 if self.voxel_size <= 0.25 else 3.5)
                        min_p_post = 15 if is_sparse else 20
                        post_lbl = np.array(pcd.cluster_dbscan(eps=eps_post, min_points=min_p_post))
                        post_vl = post_lbl[post_lbl >= 0]
                        if len(post_vl) > 0:
                            post_cnt = np.bincount(post_vl)
                            lg_post = int(np.argmax(post_cnt))
                            if int(post_cnt[lg_post]) >= int(0.55 * len(pcd.points)):
                                pcd = pcd.select_by_index(np.nonzero(post_lbl == lg_post)[0])
                            else:
                                keep_p = np.nonzero(post_cnt >= max(30, int(0.05 * len(pcd.points))))[0]
                                if len(keep_p) > 0:
                                    pcd = pcd.select_by_index(np.nonzero(np.isin(post_lbl, keep_p))[0])

                    pcd.estimate_normals(
                        o3d.geometry.KDTreeSearchParamHybrid(radius=max(2.5, self.voxel_size * 10.0), max_nn=50)
                    )
                    pcd_pts = np.asarray(pcd.points)
                    nrms = np.asarray(pcd.normals).copy()
                    k_view = min(20, len(views_cat))
                    k_vote = min(35, len(pcd_pts))
                    k_cons = min(15, len(pcd_pts))
                    if _cKDTree is not None:
                        _, nn_i = _cKDTree(np.asarray(raw_pcd.points)).query(pcd_pts, k=k_view, workers=-1)
                        mean_v = views_cat[nn_i].mean(axis=1) if k_view > 1 else views_cat[nn_i]
                        v_dot = (nrms * mean_v).sum(axis=1)
                        nrms[v_dot < 0.0] *= -1.0
                        graz = np.abs(v_dot) < 0.20
                        if np.any(graz):
                            rel_g = pcd_pts - bust_ctr
                            rad_v = rel_g - np.outer(rel_g @ g_plane_n, g_plane_n)
                            flip_g = graz & ((nrms * rad_v).sum(axis=1) < 0.0)
                            nrms[flip_g] *= -1.0
                        pcd_tree_c = _cKDTree(pcd_pts)
                        _, nn_v = pcd_tree_c.query(pcd_pts, k=k_vote, workers=-1)
                        for _ in range(4):
                            avg_v = nrms[nn_v].mean(axis=1) if k_vote > 1 else nrms[nn_v]
                            nrms[(nrms * avg_v).sum(axis=1) < 0.0] *= -1.0
                        _, nn_c = pcd_tree_c.query(pcd_pts, k=k_cons, workers=-1)
                        mean_n = nrms[nn_c].mean(axis=1) if k_cons > 1 else nrms[nn_c]
                        nrms_out = mean_n / np.maximum(np.linalg.norm(mean_n, axis=1, keepdims=True), 1e-8)
                    else:
                        raw_tree = o3d.geometry.KDTreeFlann(raw_pcd)
                        for pi in range(len(pcd_pts)):
                            _, nn_i, _ = raw_tree.search_knn_vector_3d(pcd_pts[pi], k_view)
                            mean_v = views_cat[nn_i].mean(axis=0)
                            if float(np.dot(nrms[pi], mean_v)) < 0.0:
                                nrms[pi] = -nrms[pi]
                        pcd_tree = o3d.geometry.KDTreeFlann(pcd)
                        nrms_out = nrms.copy()
                        for pi in range(len(pcd_pts)):
                            _, nn_c, _ = pcd_tree.search_knn_vector_3d(pcd_pts[pi], k_cons)
                            if float(np.dot(nrms[pi], nrms[nn_c].mean(axis=0))) < 0.0:
                                nrms_out[pi] = -nrms[pi]
                    pcd.normals = o3d.utility.Vector3dVector(nrms_out)
                used_rmses = [
                    r for (_, l_xyz, _, _), r, nin in zip(self._laser_frames, rmses, inlier_counts)
                    if len(l_xyz) > 0 and nin >= min_inliers and r <= max_rmse
                ]
                if used_rmses:
                    self.last_rmse = float(np.median(used_rmses))
                self.global_pcd = pcd
                return pcd

        pcd = self.global_pcd
        if len(pcd.points) > 50:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
            labels = np.array(pcd.cluster_dbscan(eps=5.0, min_points=15))
            valid_labels = labels[labels >= 0]
            if len(valid_labels) > 0:
                largest_id = int(np.argmax(np.bincount(valid_labels)))
                pcd = pcd.select_by_index(np.nonzero(labels == largest_id)[0])
            pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=max(2.0, self.voxel_size * 6.0), max_nn=30)
            )
            pcd.orient_normals_consistent_tangent_plane(15)
        return pcd

    def finalize(self):
        """Run 360-deg pose-graph loop closure (full-field) or BA (laser), strip outliers, and orient normals."""
        import open3d as o3d

        if self.mode == "laser":
            return self._finalize_laser()

        opt_poses = [t_i.copy() for _, t_i in self.keyframes]
        valid_kf = [True] * len(self.keyframes)
        n_kf = len(self.keyframes)
        use_ba = (
            n_kf >= 2
            and len(self._ff_kf_markers) == n_kf
            and sum(len(m) >= 4 for m in self._ff_kf_markers) >= 6
            and len(self.global_markers) >= 6
        )
        if use_ba:
            ba_m, ba_poses, ba_rmses, ba_inliers = _bundle_adjust_laser_frames(
                self._ff_kf_markers, opt_poses, self.global_markers
            )
            self.global_markers = ba_m
            for i in range(n_kf):
                if ba_inliers[i] >= 4 and ba_rmses[i] <= 1.8:
                    opt_poses[i] = ba_poses[i]
                else:
                    valid_kf[i] = False
            if not any(valid_kf):
                valid_kf = [True] * n_kf
            fused = o3d.geometry.PointCloud()
            for i, (kf_pcd, _) in enumerate(self.keyframes):
                if not valid_kf[i]:
                    continue
                p_kf = o3d.geometry.PointCloud(kf_pcd)
                p_kf.transform(opt_poses[i])
                fused += p_kf
            fused_ds = fused.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            if len(fused_ds.points) >= int(0.4 * len(self.global_pcd.points)):
                self.global_pcd = fused_ds
        elif n_kf >= 6:
            reg_mod = o3d.pipelines.registration
            pg = reg_mod.PoseGraph()
            for _, t_i in self.keyframes:
                pg.nodes.append(reg_mod.PoseGraphNode(t_i.copy()))

            icp_crit = reg_mod.ICPConvergenceCriteria(max_iteration=40)
            p2pl = reg_mod.TransformationEstimationPointToPlane()

            # Sequential odometry edges: always uncertain=False so the certain-edge spanning tree stays connected
            for i in range(n_kf - 1):
                src, t_src = self.keyframes[i]
                dst, t_dst = self.keyframes[i + 1]
                init_rel = np.linalg.inv(t_dst) @ t_src
                reg = reg_mod.registration_icp(src, dst, 3.0, init_rel, p2pl, icp_crit)
                if reg.fitness >= 0.35:
                    t_edge = reg.transformation
                    info = reg_mod.get_information_matrix_from_point_clouds(src, dst, 3.0, t_edge)
                else:
                    t_edge = init_rel
                    info = np.eye(6, dtype=np.float64) * 0.05
                pg.edges.append(reg_mod.PoseGraphEdge(i, i + 1, t_edge, info, uncertain=False))

            # Loop-closure edges across overlapping views (including 360-deg wrap-around)
            for i in range(n_kf):
                src, t_src = self.keyframes[i]
                for j in range(i + 4, n_kf):
                    is_wrap = (i < 8 and j >= n_kf - 10)
                    if not is_wrap and n_kf > 36 and (j - i) % 2 != 0:
                        continue
                    dst, t_dst = self.keyframes[j]
                    r_rel = t_dst[:3, :3].T @ t_src[:3, :3]
                    cos_r = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
                    if float(np.degrees(np.arccos(cos_r))) > 40.0:
                        continue
                    init_rel = np.linalg.inv(t_dst) @ t_src
                    reg = reg_mod.registration_icp(src, dst, 4.0, init_rel, p2pl, icp_crit)
                    if reg.fitness >= 0.55 and reg.inlier_rmse <= 0.9:
                        info = reg_mod.get_information_matrix_from_point_clouds(src, dst, 4.0, reg.transformation)
                        pg.edges.append(reg_mod.PoseGraphEdge(i, j, reg.transformation, info, uncertain=True))

            reg_mod.global_optimization(
                pg,
                reg_mod.GlobalOptimizationLevenbergMarquardt(),
                reg_mod.GlobalOptimizationConvergenceCriteria(),
                reg_mod.GlobalOptimizationOption(
                    max_correspondence_distance=3.0,
                    edge_prune_threshold=0.25,
                    preference_loop_closure=1.0,
                    reference_node=0,
                ),
            )
            opt_poses = [np.asarray(pg.nodes[i].pose, dtype=np.float64) for i in range(n_kf)]
            fused = o3d.geometry.PointCloud()
            for i, (kf_pcd, _) in enumerate(self.keyframes):
                p_kf = o3d.geometry.PointCloud(kf_pcd)
                p_kf.transform(opt_poses[i])
                fused += p_kf
            fused_ds = fused.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            if len(fused_ds.points) >= int(0.5 * len(self.global_pcd.points)):
                self.global_pcd = fused_ds

        tsdf_frames = [
            (obj_d, col_rgb, kf_idx)
            for obj_d, col_rgb, kf_idx in self._ff_tsdf_frames
            if kf_idx < len(opt_poses) and valid_kf[kf_idx]
        ]
        if len(tsdf_frames) >= 2 and len(opt_poses) >= 2:
            try:
                vl = max(0.4, float(self.voxel_size))
                vbg = o3d.t.geometry.VoxelBlockGrid(
                    attr_names=("tsdf", "weight", "color"),
                    attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
                    attr_channels=((1,), (1,), (3,)),
                    voxel_size=vl,
                    block_resolution=16,
                    block_count=20000,
                    device=o3d.core.Device("CPU:0"),
                )
                h_d, w_d = tsdf_frames[0][0].shape[:2]
                fx, fy, cx, cy = _rectified_intrinsics(self.calib, w_d, h_d)
                k_t = o3d.core.Tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=o3d.core.float64)
                for obj_d, col_rgb, kf_idx in tsdf_frames:
                    d_t = o3d.t.geometry.Image(np.ascontiguousarray(obj_d))
                    c_t = o3d.t.geometry.Image(np.ascontiguousarray(col_rgb))
                    ext_t = o3d.core.Tensor(np.linalg.inv(opt_poses[kf_idx]), dtype=o3d.core.float64)
                    frustum = vbg.compute_unique_block_coordinates(
                        d_t, k_t, ext_t, depth_scale=100.0, depth_max=float(self.z_max_mm)
                    )
                    try:
                        vbg.integrate(
                            frustum, d_t, c_t, k_t, ext_t,
                            depth_scale=100.0, depth_max=float(self.z_max_mm), trunc_voxel_multiplier=8.0,
                        )
                    except TypeError:
                        vbg.integrate(
                            frustum, d_t, c_t, k_t, ext_t,
                            depth_scale=100.0, depth_max=float(self.z_max_mm),
                        )
                tsdf_mesh = vbg.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
                if tsdf_mesh.has_vertex_colors():
                    vc = np.asarray(tsdf_mesh.vertex_colors, dtype=np.float64)
                    if len(vc) > 0:
                        if vc.max() > 1.0:
                            vc = vc / 255.0
                        tsdf_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc, 0.0, 1.0))
                if len(tsdf_mesh.triangles) > 0:
                    tsdf_mesh.remove_non_manifold_edges()
                    tsdf_mesh.remove_degenerate_triangles()
                    tsdf_mesh.remove_duplicated_triangles()
                    tri_clusters, cluster_n_tris, _ = tsdf_mesh.cluster_connected_triangles()
                    tri_clusters = np.asarray(tri_clusters)
                    cluster_n_tris = np.asarray(cluster_n_tris)
                    if len(cluster_n_tris) > 1:
                        total_tris = int(cluster_n_tris.sum())
                        largest_c = int(np.argmax(cluster_n_tris))
                        if int(cluster_n_tris[largest_c]) >= int(0.65 * total_tris):
                            tsdf_mesh.remove_triangles_by_mask(tri_clusters != largest_c)
                        else:
                            min_keep = max(300, int(0.10 * total_tris))
                            keep_c = cluster_n_tris >= min_keep
                            if not keep_c.any():
                                keep_c[largest_c] = True
                            tsdf_mesh.remove_triangles_by_mask(~keep_c[tri_clusters])
                        tsdf_mesh.remove_unreferenced_vertices()
                if len(tsdf_mesh.triangles) >= 500 and len(tsdf_mesh.vertices) >= 300:
                    tsdf_mesh = tsdf_mesh.filter_smooth_taubin(number_of_iterations=4)
                    if tsdf_mesh.has_vertex_colors():
                        vc2 = np.asarray(tsdf_mesh.vertex_colors, dtype=np.float64)
                        if len(vc2) > 0:
                            tsdf_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc2, 0.0, 1.0))
                    tsdf_mesh.compute_vertex_normals()
                    self.last_tsdf_mesh = tsdf_mesh
                    out_pcd = o3d.geometry.PointCloud()
                    out_pcd.points = tsdf_mesh.vertices
                    out_pcd.normals = tsdf_mesh.vertex_normals
                    if tsdf_mesh.has_vertex_colors():
                        out_pcd.colors = tsdf_mesh.vertex_colors
                    self.global_pcd = out_pcd
                    return out_pcd
            except Exception:
                self.last_tsdf_mesh = None

        pcd = self.global_pcd
        if len(pcd.points) > 50:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            labels = np.array(pcd.cluster_dbscan(eps=4.0, min_points=20))
            valid_labels = labels[labels >= 0]
            if len(valid_labels) > 0:
                largest_id = int(np.argmax(np.bincount(valid_labels)))
                pcd = pcd.select_by_index(np.nonzero(labels == largest_id)[0])
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.5, max_nn=30))
            if opt_poses:
                cam_pos = np.array([p[:3, 3] for p in opt_poses], dtype=np.float64)
                pts_f = np.asarray(pcd.points)
                nrms_f = np.asarray(pcd.normals).copy()
                try:
                    from scipy.spatial import cKDTree as _cKDTree
                except ImportError:
                    _cKDTree = None
                if _cKDTree is not None and len(cam_pos) > 0:
                    kf_centers = np.array([np.asarray(k[0].get_center()) @ opt_poses[i][:3, :3].T + opt_poses[i][:3, 3] for i, k in enumerate(self.keyframes)])
                    _, nn_k = _cKDTree(kf_centers).query(pts_f, k=1)
                    view_d = cam_pos[nn_k] - pts_f
                    nrms_f[(nrms_f * view_d).sum(axis=1) < 0.0] *= -1.0
                    _, nn_c = _cKDTree(pts_f).query(pts_f, k=min(15, len(pts_f)))
                    if len(nn_c.shape) == 2:
                        nrms_f[(nrms_f * nrms_f[nn_c].mean(axis=1)).sum(axis=1) < 0.0] *= -1.0
                    pcd.normals = o3d.utility.Vector3dVector(nrms_f)
                else:
                    pcd.orient_normals_consistent_tangent_plane(15)
            else:
                pcd.orient_normals_consistent_tangent_plane(15)
        return pcd


def fuse_turntable_scan(
    frames: Iterable[tuple[np.ndarray, np.ndarray]],
    calib: StereoCalibration,
    voxel_size: float = 0.8,
    min_fitness: float = 0.35,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    remove_plane: bool = True,
    mode: str = "full-field",
):
    """Register and fuse a sequence of frames via multi-scale ICP (full-field) or 3D markers (laser).

    For mode='full-field', frames are (depth_u16, ir_left_u8).
    For mode='laser', frames are (ir_left_u8, ir_right_u8).
    Returns (fused_pcd, stats_list).
    """
    fuser = IncrementalFuser(
        calib=calib,
        voxel_size=voxel_size,
        min_fitness=min_fitness,
        z_min_mm=z_min_mm,
        z_max_mm=z_max_mm,
        remove_plane=remove_plane,
        mode=mode,
    )
    stats = [fuser.add_frame(a, b) for a, b in frames]
    return fuser.finalize(), stats


def build_poisson_mesh(pcd, depth: int = 9, density_quantile: float = 0.01, max_dist_mm: float = 6.0, smooth_iters: int = 8):
    """Build a smooth, distance- and density-trimmed Poisson surface mesh from an oriented PointCloud."""
    import open3d as o3d

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(densities)
    mv = np.asarray(mesh.vertices)
    remove_mask = np.zeros(len(mv), dtype=bool)
    if len(dens) > 0:
        remove_mask |= dens < np.quantile(dens, density_quantile)
    if len(pcd.points) > 0 and len(mv) > 0:
        mv_pcd = o3d.geometry.PointCloud()
        mv_pcd.points = mesh.vertices
        far = np.asarray(mv_pcd.compute_point_cloud_distance(pcd)) > max_dist_mm
        remove_mask |= far
    mesh.remove_vertices_by_mask(remove_mask)
    if len(mesh.triangles) > 0:
        mesh.remove_non_manifold_edges()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        cluster_n_tris = np.asarray(cluster_n_tris)
        if len(cluster_n_tris) > 1:
            largest_c = int(np.argmax(cluster_n_tris))
            mesh.remove_triangles_by_mask(tri_clusters != largest_c)
            mesh.remove_unreferenced_vertices()
    if smooth_iters > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iters)
    mesh.compute_vertex_normals()
    return mesh
