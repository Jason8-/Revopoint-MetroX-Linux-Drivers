"""Multi-frame 3D point-cloud registration, laser triangulation, and mesh reconstruction."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .calibration import RgbCalibration, StereoCalibration, colorize_points_from_rgb

_RECTIFY_CACHE: dict[tuple[int, int, int, int], tuple] = {}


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
):
    """Convert a MetroX on-board uint16 depth frame into a denoised Open3D PointCloud."""
    import open3d as o3d

    h, w = depth_u16.shape
    fx = calib.camera_matrix_l[0][0] * (w / float(calib.width))
    fy = calib.camera_matrix_l[1][1] * (h / float(calib.height))
    cx = calib.camera_matrix_l[0][2] * (w / float(calib.width))
    cy = calib.camera_matrix_l[1][2] * (h / float(calib.height))

    v, u = np.nonzero(depth_u16 > 0)
    z = depth_u16[v, u].astype(np.float64) * scale_mm_per_unit
    mask = (z >= z_min_mm) & (z <= z_max_mm)
    u, v, z = u[mask], v[mask], z[mask]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts = np.column_stack((x, y, z))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if rgb_bgr is not None and rgb_calib is not None and len(pts) > 0:
        pcd.colors = o3d.utility.Vector3dVector(colorize_points_from_rgb(pts, rgb_bgr, rgb_calib))
    elif ir_left is not None and len(pts) > 0:
        gray = ir_left[v, u].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(np.column_stack((gray, gray, gray)))

    if len(pts) > outlier_nb:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=outlier_nb, std_ratio=outlier_std)
    return pcd


def _detect_markers_and_mask(rect_img: np.ndarray, marker_thresh: int = 30) -> tuple[list[tuple[float, float, float]], np.ndarray]:
    """Detect circular retroreflective markers and return ([(cx, cy, area), ...], dilated_mask)."""
    import cv2

    binary = (rect_img >= marker_thresh).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    markers: list[tuple[float, float, float]] = []
    mask = np.zeros_like(binary)

    for idx in range(1, num_labels):
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if 4 <= bw <= 45 and 4 <= bh <= 45 and area >= 14:
            aspect = bw / float(max(bh, 1))
            fill = area / float(bw * bh)
            if 0.30 <= aspect <= 3.0 and fill >= 0.35:
                markers.append((float(centroids[idx, 0]), float(centroids[idx, 1]), float(area)))
                mask[labels == idx] = 255

    if markers:
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
    return markers, mask


def _extract_vertical_peaks(
    img: np.ndarray,
    thresh: int = 20,
    exclude_mask: Optional[np.ndarray] = None,
    max_width: int = 7,
) -> list[np.ndarray]:
    """Find sub-pixel vertical laser-line centers (row indices) for each column x, excluding thick blobs."""
    h, w = img.shape
    f = img.astype(np.float32)
    if exclude_mask is not None:
        f = np.where(exclude_mask > 0, 0.0, f)
    peaks_per_col: list[np.ndarray] = []
    # Local vertical maxima above threshold
    is_peak = f >= thresh
    is_peak[1:-1, :] &= (f[1:-1, :] >= f[:-2, :]) & (f[1:-1, :] > f[2:, :])
    is_peak[0, :] = False
    is_peak[-1, :] = False

    half_w = max_width // 2 + 1
    for x in range(w):
        ys = np.nonzero(is_peak[:, x])[0]
        if len(ys) == 0:
            peaks_per_col.append(np.empty(0, dtype=np.float32))
            continue
        valid_sub: list[float] = []
        col = f[:, x]
        for y0 in ys:
            # Reject wide bright blobs that survived the mask
            y_check_lo = max(0, y0 - half_w)
            y_check_hi = min(h, y0 + half_w + 1)
            if int((col[y_check_lo:y_check_hi] >= thresh).sum()) > max_width:
                continue
            y_lo = max(0, y0 - 2)
            y_hi = min(h, y0 + 3)
            weights = col[y_lo:y_hi]
            idx = np.arange(y_lo, y_hi, dtype=np.float32)
            valid_sub.append(float((weights * idx).sum() / max(float(weights.sum()), 1e-6)))
        peaks_per_col.append(np.array(valid_sub, dtype=np.float32) if valid_sub else np.empty(0, dtype=np.float32))
    return peaks_per_col


def _triangulate_uv_disp(pts_uv_disp: list[tuple[float, float, float]], q_mat: np.ndarray, z_min_mm: float, z_max_mm: float) -> np.ndarray:
    """Triangulate [(u, v, disp), ...] with Q matrix into Nx3 mm coordinates filtered by Z range."""
    if not pts_uv_disp:
        return np.empty((0, 3), dtype=np.float64)
    arr = np.array(pts_uv_disp, dtype=np.float64)
    hom = np.column_stack((arr, np.ones(len(arr), dtype=np.float64)))
    xyz_h = (q_mat @ hom.T).T
    w_div = xyz_h[:, 3:4]
    valid_w = np.abs(w_div[:, 0]) > 1e-8
    xyz = xyz_h[valid_w, :3] / w_div[valid_w]
    z_mask = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] >= z_min_mm) & (xyz[:, 2] <= z_max_mm)
    return xyz[z_mask]


def laser_pair_with_markers(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    calib: StereoCalibration,
    thresh: int = 20,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    rgb_bgr: Optional[np.ndarray] = None,
    rgb_calib: Optional[RgbCalibration] = None,
):
    """Extract laser-line 3D points (excluding markers) AND 3D marker centroids."""
    import cv2
    import open3d as o3d

    h, w = ir_left.shape[:2]
    rect_h = int(h * 1.6)
    map_lx, map_ly, map_rx, map_ry, q_mat, r1 = _get_rectify_maps(calib, w, h, rect_h=rect_h)

    rect_l = cv2.remap(ir_left, map_lx, map_ly, cv2.INTER_LINEAR)
    rect_r = cv2.remap(ir_right, map_rx, map_ry, cv2.INTER_LINEAR)

    markers_l, mask_l = _detect_markers_and_mask(rect_l)
    markers_r, mask_r = _detect_markers_and_mask(rect_r)

    # Triangulate stereo markers along vertical epipolar lines (|xl - xr| <= 6.5 px)
    marker_uvd: list[tuple[float, float, float]] = []
    for cxl, cyl, areal in markers_l:
        best = None
        best_dx = 6.5
        for cxr, cyr, arear in markers_r:
            dx = abs(cxl - cxr)
            disp = cyl - cyr
            if dx <= best_dx and 20.0 < abs(disp) < float(rect_h):
                ratio = max(areal, arear) / max(min(areal, arear), 1.0)
                if ratio <= 2.5:
                    best_dx = dx
                    best = disp
        if best is not None:
            marker_uvd.append((cxl, cyl, best))
    markers_3d = _triangulate_uv_disp(marker_uvd, q_mat, z_min_mm, z_max_mm)

    peaks_l = _extract_vertical_peaks(rect_l, thresh=thresh, exclude_mask=mask_l)
    peaks_r = _extract_vertical_peaks(rect_r, thresh=thresh, exclude_mask=mask_r)

    exact_disps = [
        float(yl - yr)
        for x in range(w)
        if len(peaks_l[x]) > 0 and len(peaks_l[x]) == len(peaks_r[x])
        for yl, yr in zip(peaks_l[x], peaks_r[x])
        if 20.0 < abs(yl - yr) < float(rect_h)
    ]
    if exact_disps:
        ref_disp = float(np.median(exact_disps))
    elif marker_uvd:
        ref_disp = float(np.median([d[2] for d in marker_uvd]))
    else:
        ref_disp = -480.0

    pts_2d_disp: list[tuple[float, float, float]] = []
    for x in range(w):
        pl = peaks_l[x]
        pr = peaks_r[x]
        if len(pl) == 0 or len(pr) == 0:
            continue
        if len(pl) == len(pr):
            for yl, yr in zip(pl, pr):
                d = yl - yr
                if abs(d - ref_disp) <= 80.0 and 20.0 < abs(d) < float(rect_h):
                    pts_2d_disp.append((float(x), float(yl), float(d)))
        else:
            for yl in pl:
                diffs = yl - pr
                valid_idx = np.nonzero((np.abs(diffs - ref_disp) <= 60.0) & (np.abs(diffs) > 20.0))[0]
                if len(valid_idx) >= 1:
                    best_i = valid_idx[int(np.argmin(np.abs(diffs[valid_idx] - ref_disp)))]
                    pts_2d_disp.append((float(x), float(yl), float(diffs[best_i])))

    xyz = _triangulate_uv_disp(pts_2d_disp, q_mat, z_min_mm, z_max_mm)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if rgb_bgr is not None and rgb_calib is not None and len(xyz) > 0:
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
    thresh: int = 20,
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


def _align_by_markers_ransac(
    src_markers: np.ndarray,
    ref_markers: np.ndarray,
    init_transform: Optional[np.ndarray] = None,
    inlier_thresh_mm: float = 3.5,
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
        for thresh_try in (inlier_thresh_mm, max(inlier_thresh_mm, 12.0)):
            transformed = (init_transform[:3, :3] @ src_markers.T).T + init_transform[:3, 3]
            dists = np.linalg.norm(transformed[:, None, :] - ref_markers[None, :, :], axis=2)
            nn_idx = np.argmin(dists, axis=1)
            nn_dist = dists[np.arange(len(src_markers)), nn_idx]
            mask = nn_dist <= thresh_try
            if int(mask.sum()) >= 3:
                refined = _kabsch_rigid_transform(src_markers[mask], ref_markers[nn_idx[mask]])
                mask2, nn_idx2, rmse2 = score_transform(refined)
                n_in = int(mask2.sum())
                if n_in >= 3:
                    # One extra Kabsch polish on the strict inliers
                    refined2 = _kabsch_rigid_transform(src_markers[mask2], ref_markers[nn_idx2[mask2]])
                    mask3, _, rmse3 = score_transform(refined2)
                    if int(mask3.sum()) >= n_in:
                        refined, n_in, rmse2 = refined2, int(mask3.sum()), rmse3
                    if n_in > best_inliers or (n_in == best_inliers and rmse2 < best_rmse):
                        best_t, best_inliers, best_rmse = refined, n_in, rmse2
                    if n_in >= max(4, int(0.55 * len(src_markers))) and rmse2 < 2.0:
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

    min_req = max(3, int(0.4 * min(n_src, n_ref)))
    if best_t is None or best_inliers < min_req:
        return None
    return best_t, best_inliers, best_rmse


class IncrementalFuser:
    """Streaming multi-frame 3D fuser supporting unlimited-duration full-field and laser scans."""

    def __init__(
        self,
        calib: StereoCalibration,
        voxel_size: float = 0.8,
        min_fitness: float = 0.45,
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

    def _merge_markers(self, transformed_markers: np.ndarray, merge_dist_mm: float = 4.0) -> None:
        if len(transformed_markers) == 0:
            return
        if len(self.global_markers) == 0:
            self.global_markers = transformed_markers.copy()
            return
        dists = np.linalg.norm(transformed_markers[:, None, :] - self.global_markers[None, :, :], axis=2)
        novel = transformed_markers[np.min(dists, axis=1) > merge_dist_mm]
        if len(novel) > 0:
            self.global_markers = np.vstack((self.global_markers, novel))

    def add_frame(self, a: np.ndarray, b: np.ndarray, rgb_bgr: Optional[np.ndarray] = None) -> tuple[int, int, float, float, bool]:
        """Process and fuse one frame; returns (frame_idx, frame_pts, fitness, rmse, accepted)."""
        import open3d as o3d

        idx = self.frame_count
        self.frame_count += 1
        markers_3d = np.empty((0, 3), dtype=np.float64)

        if self.mode == "laser":
            pcd, markers_3d = laser_pair_with_markers(
                a, b, self.calib, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm,
                rgb_bgr=rgb_bgr, rgb_calib=self.rgb_calib,
            )
        else:
            pcd = depth_to_open3d_pcd(
                a, b, self.calib, z_min_mm=self.z_min_mm, z_max_mm=self.z_max_mm,
                rgb_bgr=rgb_bgr, rgb_calib=self.rgb_calib,
            )

        if self.remove_plane and self.mode != "laser" and len(pcd.points) >= 300:
            pcd = remove_turntable_plane(pcd)

        # In full-field mode, strip small isolated clusters (e.g. turntable markers) before ICP
        if self.mode != "laser" and len(pcd.points) >= 150:
            labels = np.array(pcd.cluster_dbscan(eps=10.0, min_points=10))
            valid_labels = labels[labels >= 0]
            if len(valid_labels) > 0:
                counts = np.bincount(valid_labels)
                keep_ids = set(np.nonzero(counts >= max(80, int(0.15 * len(pcd.points))))[0].tolist())
                if keep_ids:
                    keep_idx = np.nonzero(np.isin(labels, list(keep_ids)))[0]
                    pcd = pcd.select_by_index(keep_idx)

        if self.mode == "laser":
            flood_lit = float(np.percentile(a, 75)) > 12.0
            aligned = None
            if len(markers_3d) >= 3:
                if len(self.global_markers) == 0:
                    self.global_markers = markers_3d.copy()
                else:
                    aligned = _align_by_markers_ransac(markers_3d, self.global_markers, init_transform=self.prev_transform)

            # On bright flood-LED flash frames, only update marker pose and skip noisy lit-scene peaks
            if flood_lit and len(markers_3d) >= 4:
                if aligned is not None:
                    t_new, n_inliers, rmse = aligned
                    fitness = n_inliers / float(len(markers_3d))
                    self.prev_transform = t_new
                    if fitness >= 0.45 and rmse <= 2.5:
                        t_markers = (t_new[:3, :3] @ markers_3d.T).T + t_new[:3, 3]
                        self._merge_markers(t_markers)
                    self.accepted_count += 1
                    return idx, 0, float(fitness), float(rmse), True
                if len(self.global_markers) > 0 and self.accepted_count == 0:
                    self.accepted_count += 1
                    return idx, 0, 1.0, 0.0, True
                return idx, 0, 0.0, 0.0, False

            if len(pcd.points) < 20:
                return idx, len(pcd.points), 0.0, 0.0, False

            pcd_ds = pcd.voxel_down_sample(voxel_size=self.voxel_size)
            if aligned is not None:
                t_new, n_inliers, rmse = aligned
                fitness = n_inliers / float(max(len(markers_3d), 1))
                if fitness >= 0.45 and rmse <= 2.5:
                    t_markers = (t_new[:3, :3] @ markers_3d.T).T + t_new[:3, 3]
                    self._merge_markers(t_markers)
            elif len(self.global_markers) >= 3 and not flood_lit:
                t_new = self.prev_transform
                fitness, rmse = 1.0, 0.0
            elif len(self.global_pcd.points) == 0:
                t_new = np.eye(4, dtype=np.float64)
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
                    return idx, len(pcd_ds.points), float(reg_f.fitness), float(reg_f.inlier_rmse), False
                t_new = reg_f.transformation
                fitness = float(reg_f.fitness)
                rmse = float(reg_f.inlier_rmse)

            self.prev_transform = t_new
            pcd_ds.transform(t_new)
            self.global_pcd += pcd_ds
            self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            self.accepted_count += 1
            return idx, len(pcd_ds.points), float(fitness), float(rmse), True

        if len(pcd.points) < 150:
            return idx, len(pcd.points), 0.0, 0.0, False

        pcd_ds = pcd.voxel_down_sample(voxel_size=self.voxel_size)

        if len(self.global_pcd.points) == 0:
            pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))
            self.keyframes.append((o3d.geometry.PointCloud(pcd_ds), np.eye(4, dtype=np.float64)))
            self.last_kf_transform = np.eye(4, dtype=np.float64)
            self.global_pcd += pcd_ds
            self._merge_markers(markers_3d)
            self.accepted_count += 1
            return idx, len(pcd_ds.points), 1.0, 0.0, True

        pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))
        target_ds = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size)
        target_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.0, max_nn=30))

        reg_coarse = o3d.pipelines.registration.registration_icp(
            pcd_ds,
            target_ds,
            max_correspondence_distance=8.0,
            init=self.prev_transform,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
        )
        reg_fine = o3d.pipelines.registration.registration_icp(
            pcd_ds,
            target_ds,
            max_correspondence_distance=2.0,
            init=reg_coarse.transformation,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        # Reject drifted/jumped ICP poses using object centroid shift (not camera-origin lever arm)
        delta = np.linalg.inv(self.prev_transform) @ reg_fine.transformation
        obj_center = np.asarray(pcd_ds.get_center(), dtype=np.float64)
        p_prev = self.prev_transform[:3, :3] @ obj_center + self.prev_transform[:3, 3]
        p_new = reg_fine.transformation[:3, :3] @ obj_center + reg_fine.transformation[:3, 3]
        step_trans = float(np.linalg.norm(p_new - p_prev))
        cos_ang = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        step_deg = float(np.degrees(np.arccos(cos_ang)))
        accepted = (
            reg_fine.fitness >= self.min_fitness
            and reg_fine.inlier_rmse <= 1.0
            and step_trans <= 12.0
            and step_deg <= 12.0
        )
        if accepted:
            self.prev_transform = reg_fine.transformation
            kf_delta = np.linalg.inv(self.last_kf_transform) @ self.prev_transform
            kf_cos = float(np.clip((np.trace(kf_delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            kf_deg = float(np.degrees(np.arccos(kf_cos)))
            if kf_deg >= 5.0:
                if len(self.keyframes) < 120:
                    self.keyframes.append((o3d.geometry.PointCloud(pcd_ds), self.prev_transform.copy()))
                self.last_kf_transform = self.prev_transform.copy()
                pcd_ds.transform(self.prev_transform)
                self.global_pcd += pcd_ds
                self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=self.voxel_size * 0.75)
            self.accepted_count += 1

        return idx, len(pcd_ds.points), float(reg_fine.fitness), float(reg_fine.inlier_rmse), accepted

    def finalize(self):
        """Strip outliers and marker clusters, then orient normals outward from object center."""
        import open3d as o3d

        pcd = self.global_pcd
        if len(pcd.points) > 50:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            if self.mode != "laser":
                if self.rgb_calib is None and pcd.has_colors():
                    cols = np.asarray(pcd.colors)
                    non_marker = np.nonzero(cols.mean(axis=1) < 0.82)[0]
                    if len(non_marker) > 100:
                        pcd = pcd.select_by_index(non_marker)
                labels = np.array(pcd.cluster_dbscan(eps=4.0, min_points=20))
            else:
                labels = np.array(pcd.cluster_dbscan(eps=15.0, min_points=10))
            valid_labels = labels[labels >= 0]
            if len(valid_labels) > 0:
                largest_id = int(np.argmax(np.bincount(valid_labels)))
                pcd = pcd.select_by_index(np.nonzero(labels == largest_id)[0])
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3.5, max_nn=30))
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
        pcd_tree = o3d.geometry.KDTreeFlann(pcd)
        max_d2 = max_dist_mm ** 2
        far = np.array([pcd_tree.search_knn_vector_3d(v, 1)[2][0] > max_d2 for v in mv])
        remove_mask |= far
    mesh.remove_vertices_by_mask(remove_mask)
    if smooth_iters > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iters)
    mesh.compute_vertex_normals()
    return mesh
