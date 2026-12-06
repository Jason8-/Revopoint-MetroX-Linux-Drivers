"""Multi-frame 3D point-cloud registration and mesh reconstruction using Open3D."""

from __future__ import annotations

from pathlib import Path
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


def fuse_turntable_scan(
    frames: Iterable[tuple[np.ndarray, np.ndarray]],
    calib: StereoCalibration,
    voxel_size: float = 0.8,
    min_fitness: float = 0.35,
    z_min_mm: float = 120.0,
    z_max_mm: float = 550.0,
):
    """Register and fuse a sequence of (depth_u16, ir_left_u8) frames via multi-scale ICP.

    Returns (fused_pcd, stats_list).
    """
    import open3d as o3d

    global_pcd = o3d.geometry.PointCloud()
    prev_transform = np.eye(4)
    stats = []

    for idx, (depth_u16, ir_left) in enumerate(frames):
        pcd = depth_to_open3d_pcd(depth_u16, ir_left, calib, z_min_mm=z_min_mm, z_max_mm=z_max_mm)
        if len(pcd.points) < 200:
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

        # Coarse -> fine point-to-plane ICP starting from previous frame pose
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
