"""Multi-frame 3D point-cloud registration, laser triangulation, and mesh reconstruction."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .calibration import StereoCalibration


def depth_to_open3d_pcd(
    depth_u16: np.ndarray,
    ir_left: Optional[np.ndarray],
    calib: StereoCalibration,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
    scale_mm_per_unit: float = 0.01,
    outlier_nb: int = 20,
    outlier_std: float = 2.0,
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
    if ir_left is not None and len(pts) > 0:
        gray = ir_left[v, u].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(np.column_stack((gray, gray, gray)))

    if len(pts) > outlier_nb:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=outlier_nb, std_ratio=outlier_std)
    return pcd


def _extract_vertical_peaks(img: np.ndarray, thresh: int = 40) -> list[np.ndarray]:
    """Find sub-pixel vertical laser-line centers (row indices) for each column x."""
    h, w = img.shape
    f = img.astype(np.float32)
    peaks_per_col: list[np.ndarray] = []
    # Local vertical maxima above threshold
    is_peak = (f >= thresh)
    is_peak[1:-1, :] &= (f[1:-1, :] >= f[:-2, :]) & (f[1:-1, :] > f[2:, :])
    is_peak[0, :] = False
    is_peak[-1, :] = False

    for x in range(w):
        ys = np.nonzero(is_peak[:, x])[0]
        if len(ys) == 0:
            peaks_per_col.append(np.empty(0, dtype=np.float32))
            continue
        sub_ys = np.empty(len(ys), dtype=np.float32)
        for k, y0 in enumerate(ys):
            y_lo = max(0, y0 - 2)
            y_hi = min(h, y0 + 3)
            weights = f[y_lo:y_hi, x]
            idx = np.arange(y_lo, y_hi, dtype=np.float32)
            sub_ys[k] = float((weights * idx).sum() / max(float(weights.sum()), 1e-6))
        peaks_per_col.append(sub_ys)
    return peaks_per_col


def laser_pair_to_open3d_pcd(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    calib: StereoCalibration,
    thresh: int = 20,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
):
    """Extract sub-pixel laser lines from a stereo IR pair and triangulate to 3D."""
    import cv2
    import open3d as o3d

    h, w = ir_left.shape[:2]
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

    r1, r2, p1, p2, q_mat, _, _ = cv2.stereoRectify(k_l, d_l, k_r, d_r, (w, h), r_mat, t_vec)
    map_lx, map_ly = cv2.initUndistortRectifyMap(k_l, d_l, r1, p1, (w, h), cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(k_r, d_r, r2, p2, (w, h), cv2.CV_32FC1)

    rect_l = cv2.remap(ir_left, map_lx, map_ly, cv2.INTER_LINEAR)
    rect_r = cv2.remap(ir_right, map_rx, map_ry, cv2.INTER_LINEAR)

    peaks_l = _extract_vertical_peaks(rect_l, thresh=thresh)
    peaks_r = _extract_vertical_peaks(rect_r, thresh=thresh)

    pts_2d_disp = []
    for x in range(w):
        pl = peaks_l[x]
        pr = peaks_r[x]
        if len(pl) == 0 or len(pr) == 0:
            continue
        # Ordered / nearest-disparity match along vertical epipolar column
        if len(pl) == len(pr):
            for yl, yr in zip(pl, pr):
                d = yl - yr
                if 20.0 < abs(d) < 600.0:
                    pts_2d_disp.append((float(x), float(yl), float(d)))
        else:
            for yl in pl:
                diffs = yl - pr
                valid = pr[(np.abs(diffs) > 20.0) & (np.abs(diffs) < 600.0)]
                if len(valid) == 1:
                    d = yl - valid[0]
                    pts_2d_disp.append((float(x), float(yl), float(d)))

    pcd = o3d.geometry.PointCloud()
    if not pts_2d_disp:
        return pcd

    arr = np.array(pts_2d_disp, dtype=np.float64)
    hom = np.column_stack((arr, np.ones(len(arr), dtype=np.float64)))
    xyz_h = (q_mat @ hom.T).T
    w_div = xyz_h[:, 3:4]
    valid_w = np.abs(w_div[:, 0]) > 1e-8
    xyz = xyz_h[valid_w, :3] / w_div[valid_w]
    z_mask = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] >= z_min_mm) & (xyz[:, 2] <= z_max_mm)
    xyz = xyz[z_mask]

    pcd.points = o3d.utility.Vector3dVector(xyz)
    if len(xyz) > 0:
        pcd.paint_uniform_color([0.2, 0.7, 1.0])
    if len(xyz) > 20:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return pcd


def remove_turntable_plane(pcd, distance_threshold: float = 2.5, min_plane_ratio: float = 0.25):
    """Strip the dominant flat turntable plane via RANSAC so ICP tracks only the object."""
    if len(pcd.points) < 300:
        return pcd
    _, inliers = pcd.segment_plane(distance_threshold=distance_threshold, ransac_n=3, num_iterations=250)
    if len(inliers) >= int(len(pcd.points) * min_plane_ratio):
        return pcd.select_by_index(inliers, invert=True)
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
    """Register and fuse a sequence of frames via multi-scale Point-to-Plane ICP.

    For mode='full-field', frames are (depth_u16, ir_left_u8).
    For mode='laser', frames are (ir_left_u8, ir_right_u8).
    Returns (fused_pcd, stats_list).
    """
    import open3d as o3d

    global_pcd = o3d.geometry.PointCloud()
    prev_transform = np.eye(4)
    stats = []

    for idx, (a, b) in enumerate(frames):
        if mode == "laser":
            pcd = laser_pair_to_open3d_pcd(a, b, calib, z_min_mm=z_min_mm, z_max_mm=z_max_mm)
        else:
            pcd = depth_to_open3d_pcd(a, b, calib, z_min_mm=z_min_mm, z_max_mm=z_max_mm)

        if remove_plane and len(pcd.points) >= 300:
            pcd = remove_turntable_plane(pcd)

        if len(pcd.points) < 150:
            stats.append((idx, len(pcd.points), 0.0, 0.0, False))
            continue

        pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)
        pcd_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=30))

        if len(global_pcd.points) == 0:
            global_pcd += pcd_ds
            stats.append((idx, len(pcd_ds.points), 1.0, 0.0, True))
            continue

        target_ds = global_pcd.voxel_down_sample(voxel_size=voxel_size)
        target_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=30))

        reg_coarse = o3d.pipelines.registration.registration_icp(
            pcd_ds,
            target_ds,
            max_correspondence_distance=8.0,
            init=prev_transform,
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

        accepted = reg_fine.fitness >= min_fitness
        if accepted:
            prev_transform = reg_fine.transformation
            pcd_ds.transform(prev_transform)
            global_pcd += pcd_ds
            global_pcd = global_pcd.voxel_down_sample(voxel_size=voxel_size * 0.75)

        stats.append((idx, len(pcd_ds.points), float(reg_fine.fitness), float(reg_fine.inlier_rmse), accepted))

    if len(global_pcd.points) > 50:
        global_pcd, _ = global_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        global_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=30))
        global_pcd.orient_normals_consistent_tangent_plane(30)
    return global_pcd, stats


def build_poisson_mesh(pcd, depth: int = 8, density_quantile: float = 0.08):
    """Build a trimmed Poisson surface mesh from an oriented Open3D PointCloud."""
    import open3d as o3d

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    dens = np.asarray(densities)
    if len(dens) > 0:
        thresh = np.quantile(dens, density_quantile)
        mesh.remove_vertices_by_mask(dens < thresh)
    mesh.compute_vertex_normals()
    return mesh
