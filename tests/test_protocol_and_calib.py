"""Offline unit tests for MetroX USB/HID protocol builders and calibration parsing."""

from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

from metrox_linux.calibration import parse_camparam_yaml, parse_float_bin, write_ply
from metrox_linux.protocol import (
    CMD_FILE_READ,
    CMD_FILE_READ_ERR,
    CMD_FILE_READ_OK,
    HID_MAGIC,
    HID_PACKET_SIZE,
    build_file_read_packet,
    build_hid_packet,
    build_imu_packet,
    build_shell_packet,
    parse_file_read_header,
    preisp_cmd,
)

SAMPLE_YAML = """%YAML:1.0
---
deviceID: "D24B37555H6K10L18"
lastTime: "20241222093130"
width: "1600"
height: "1200"
cameraMatrixL: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 2000., 0., 800., 0., 2000., 600., 0., 0., 1. ]
distCoeffL: !!opencv-matrix
   rows: 5
   cols: 1
   dt: d
   data: [ -0.05, 0.08, 0., 0., -0.01 ]
cameraMatrixR: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 2000., 0., 800., 0., 2000., 600., 0., 0., 1. ]
distCoeffR: !!opencv-matrix
   rows: 5
   cols: 1
   dt: d
   data: [ -0.05, 0.08, 0., 0., 0.01 ]
steroRotation: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]
steroTranslation: !!opencv-matrix
   rows: 3
   cols: 1
   dt: d
   data: [ 0., 145., 31. ]
pL: !!opencv-matrix
   rows: 3
   cols: 4
   dt: d
   data: [ 2000., 0., 800., 0., 0., 2000., 600., 0., 0., 0., 1., 0. ]
pR: !!opencv-matrix
   rows: 3
   cols: 4
   dt: d
   data: [ 2000., 0., 800., 0., 0., 2000., 600., 300000., 0., 0., 1., 0. ]
Q: !!opencv-matrix
   rows: 4
   cols: 4
   dt: d
   data: [ 1., 0., 0., -800., 0., 1., 0., -600., 0., 0., 0., 2000., 0., 0., -0.006, 6.5 ]
"""


class ProtocolTests(unittest.TestCase):
    def test_file_read_packet_layout(self) -> None:
        pkt = build_file_read_packet("/data/camparam/camparam.yaml")
        self.assertEqual(len(pkt), HID_PACKET_SIZE)
        magic, cmd, sub = struct.unpack_from("<IHH", pkt, 0)
        self.assertEqual(magic, HID_MAGIC)
        self.assertEqual(cmd, CMD_FILE_READ)
        self.assertEqual(sub, 0)
        self.assertEqual(struct.unpack_from("<I", pkt, 40)[0], 0x0100)
        self.assertTrue(pkt[44:].startswith(b"/data/camparam/camparam.yaml\x00"))

    def test_shell_packet_has_length_prefix(self) -> None:
        cmd = "echo s 0xb05 1 > /dev/rk_preisp"
        pkt = build_shell_packet(cmd)
        self.assertEqual(len(pkt), HID_PACKET_SIZE)
        self.assertEqual(pkt[:8], b"ZZZZ\x01\x01\x00\x10")
        slen = struct.unpack_from("<I", pkt, 40)[0]
        self.assertEqual(slen, len(cmd) + 1)
        self.assertTrue(pkt[44:].startswith(cmd.encode("utf-8") + b"\x00"))

    def test_imu_packet_layout(self) -> None:
        pkt = build_imu_packet("imu&get_IMUStatus")
        self.assertEqual(len(pkt), HID_PACKET_SIZE)
        self.assertEqual(pkt[:8], b"ZZZZ\x04\x01\x00\x00")
        self.assertTrue(pkt[40:].startswith(b"imu&get_IMUStatus\x00"))

    def test_parse_file_read_header_ok_and_err(self) -> None:
        resp_ok = bytearray(HID_PACKET_SIZE)
        struct.pack_into("<IHBB", resp_ok, 0, HID_MAGIC, CMD_FILE_READ, CMD_FILE_READ_OK, 0)
        struct.pack_into("<I", resp_ok, 40, 1234)
        resp_ok[44:49] = b"hello"
        status, total_len, chunk = parse_file_read_header(bytes(resp_ok))
        self.assertEqual(status, CMD_FILE_READ_OK)
        self.assertEqual(total_len, 1234)
        self.assertTrue(chunk.startswith(b"hello"))

        resp_err = bytearray(HID_PACKET_SIZE)
        struct.pack_into("<IHBB", resp_err, 0, HID_MAGIC, CMD_FILE_READ, CMD_FILE_READ_ERR, 0)
        status, total_len, chunk = parse_file_read_header(bytes(resp_err))
        self.assertEqual(status, CMD_FILE_READ_ERR)
        self.assertEqual(total_len, 0)
        self.assertEqual(chunk, b"")

    def test_preisp_cmd(self) -> None:
        self.assertEqual(preisp_cmd(0xB05, 1), "echo s 0xb05 1 > /dev/rk_preisp")
        self.assertEqual(preisp_cmd(0x702, 800, 600, target="/dev/rk_preisp_1"), "echo s 0x702 800 600 > /dev/rk_preisp_1")


class CalibrationTests(unittest.TestCase):
    def test_parse_camparam_yaml(self) -> None:
        cal = parse_camparam_yaml(SAMPLE_YAML)
        self.assertEqual(cal.device_id, "D24B37555H6K10L18")
        self.assertEqual(cal.width, 1600)
        self.assertEqual(cal.height, 1200)
        self.assertEqual(len(cal.camera_matrix_l), 3)
        self.assertEqual(len(cal.q_matrix), 4)
        self.assertAlmostEqual(cal.stereo_translation[1], 145.0)

    def test_parse_float_bin_and_write_ply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_p = Path(tmp, "q.bin")
            bin_p.write_bytes(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
            vals = parse_float_bin(bin_p, fmt="f")
            self.assertEqual(vals, [1.0, 2.0, 3.0, 4.0])

            ply_p = Path(tmp, "out.ply")
            n = write_ply(ply_p, [[1.0, 2.0, 300.0], [0.0, 0.0, -5.0]])
            self.assertEqual(n, 1)
            txt = ply_p.read_text()
            self.assertIn("element vertex 1", txt)
            self.assertIn("1.000 2.000 300.000", txt)


class MarkerAlignmentTests(unittest.TestCase):
    def test_align_by_markers_ransac_recovers_se3(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _align_by_markers_ransac

        ref = np.array([
            [0.0, 0.0, 300.0],
            [45.0, 10.0, 305.0],
            [-30.0, 50.0, 315.0],
            [20.0, -40.0, 290.0],
            [60.0, -25.0, 325.0],
            [-55.0, -15.0, 300.0],
        ])
        theta = 0.35
        r_gt = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ])
        t_gt = np.array([12.0, -8.0, 5.0])
        # src transformed by inverse, then shuffled, plus 1 outlier
        t_true = np.eye(4)
        t_true[:3, :3] = r_gt
        t_true[:3, 3] = t_gt
        t_inv = np.linalg.inv(t_true)
        src_clean = (t_inv[:3, :3] @ ref.T).T + t_inv[:3, 3]
        src = np.vstack((src_clean[[3, 0, 5, 1, 4]], np.array([[200.0, 200.0, 400.0]])))

        res = _align_by_markers_ransac(src, ref)
        self.assertIsNotNone(res)
        t_est, n_inliers, rmse = res
        self.assertEqual(n_inliers, 5)
        self.assertLess(rmse, 1e-4)
        self.assertTrue(np.allclose(t_est, t_true, atol=1e-3))

    def test_triangulate_raw_q_zero_disp_and_resolutions(self) -> None:
        import numpy as np
        from metrox_linux.calibration import StereoCalibration
        from metrox_linux.scanner import _raw_disp_bounds, _triangulate_raw_q

        q_real = [
            [1.0, 0.0, 0.0, -813.51129150390625],
            [0.0, 1.0, 0.0, -1121.9173469543457],
            [0.0, 0.0, 0.0, 2087.6420496156625],
            [0.0, 0.0, -6.7365275499856447e-03, 6.5219427147479188],
        ]
        cal = StereoCalibration(
            device_id="TEST",
            last_time="20241222093130",
            width=1600,
            height=1200,
            camera_matrix_l=[[2082.4, 0.0, 812.7], [0.0, 2082.4, 644.5], [0.0, 0.0, 1.0]],
            dist_coeff_l=[0.0] * 5,
            camera_matrix_r=[[2092.8, 0.0, 811.4], [0.0, 2092.8, 640.0], [0.0, 0.0, 1.0]],
            dist_coeff_r=[0.0] * 5,
            stereo_rotation=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            stereo_translation=[0.76, 145.11, 31.27],
            p_l=[[2087.642, 0.0, 813.511, 0.0], [0.0, 2087.642, 1121.917, 0.0], [0.0, 0.0, 1.0, 0.0]],
            p_r=[[2087.642, 0.0, 813.511, 0.0], [0.0, 2087.642, 153.771, 309898.836], [0.0, 0.0, 1.0, 0.0]],
            q_matrix=q_real,
        )
        # Zero disparity in MetroX Q sits near Z = 320.1 mm and must NOT be filtered out
        pts_800 = _triangulate_raw_q([(400.0, 300.0, 0.0), (425.0, 250.0, -10.0)], cal, 800, 600, 120.0, 550.0)
        pts_1600 = _triangulate_raw_q([(800.0, 600.0, 0.0), (850.0, 500.0, -20.0)], cal, 1600, 1200, 120.0, 550.0)
        self.assertEqual(len(pts_800), 2)
        self.assertAlmostEqual(float(pts_800[0, 2]), 320.095, delta=0.1)
        self.assertTrue(np.allclose(pts_800, pts_1600, atol=1e-6))
        d_lo, d_hi = _raw_disp_bounds(cal, 600, 150.0, 520.0)
        self.assertLess(d_lo, 0.0)
        self.assertGreater(d_hi, 0.0)

    def test_bundle_adjust_laser_frames_360_loop_closure(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _bundle_adjust_laser_frames

        rng = np.random.default_rng(7)
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        radii = 60.0 + 12.0 * np.cos(2.0 * angles)
        true_markers = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), np.full(16, 300.0)))

        frame_markers = []
        init_poses = []
        n_frames = 36
        for k in range(n_frames):
            ang = 2.0 * np.pi * k / float(n_frames)
            c, s = np.cos(ang), np.sin(ang)
            r_true = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            t_true = np.eye(4)
            t_true[:3, :3] = r_true
            t_true[:3, 3] = np.array([15.0 * (1.0 - c), 15.0 * s, 0.0])
            # Camera observes markers transformed into local camera coords
            t_inv = np.linalg.inv(t_true)
            vis_idx = np.arange(k, k + 10) % 16
            local_m = (t_inv[:3, :3] @ true_markers[vis_idx].T).T + t_inv[:3, 3]
            frame_markers.append(local_m)
            # Simulate progressive open-loop drift on init_poses (except frame 0 anchored)
            t_drifted = t_true.copy()
            if k > 0:
                drift = 1.2 * np.sin(ang / 2.0)
                t_drifted[:3, 3] += np.array([drift, -0.8 * drift, 0.3 * drift])
            init_poses.append(t_drifted)

        # Simulate duplicate loop-closure markers in init_markers within 2.5mm of true_markers
        dup_markers = true_markers[:6] + rng.uniform(-1.5, 1.5, size=(6, 3))
        init_markers = np.vstack((true_markers + rng.uniform(-0.8, 0.8, size=(16, 3)), dup_markers))

        merged_m, poses, rmses, inlier_counts = _bundle_adjust_laser_frames(frame_markers, init_poses, init_markers)
        self.assertEqual(len(merged_m), 16)
        self.assertEqual(len(poses), n_frames)
        self.assertTrue(all(c == 10 for c in inlier_counts))
        self.assertLess(max(rmses), 0.1)

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_detect_markers_and_extract_laser_curves_zero_flanks(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _detect_markers_and_mask, _extract_laser_curves

        h, w = 600, 800
        # Dark turntable background (3) with a 45-brightness bust region and ISP 0 trenches flanking the stripe
        img = np.full((h, w), 3, dtype=np.uint8)
        img[180:380, 170:440] = 45
        true_centers = {}
        for x in range(180, 421):
            yc = 240.0 + 0.35 * (x - 180)
            yi = int(round(yc))
            true_centers[x] = yc
            img[yi - 2, x] = 0
            img[yi + 2, x] = 0
            for dy in (-1, 0, 1):
                y = yi + dy
                img[y, x] = int(round(45 + 160.0 * np.exp(-0.5 * ((y - yc) / 0.55) ** 2)))

        # Two bright circular markers on the dark background
        yy, xx = np.ogrid[:h, :w]
        markers_gt = [(100.0, 120.0), (600.0, 400.0)]
        for mx, my in markers_gt:
            r2 = (xx - mx) ** 2 + (yy - my) ** 2
            img[r2 <= 25.0] = 220

        markers, mask = _detect_markers_and_mask(img)
        self.assertEqual(len(markers), 2)
        det_sorted = sorted((cx, cy) for cx, cy, _ in markers)
        for (cx, cy), (gx, gy) in zip(det_sorted, markers_gt):
            self.assertAlmostEqual(cx, gx, delta=0.15)
            self.assertAlmostEqual(cy, gy, delta=0.15)
        self.assertEqual(int(mask[120, 100]), 255)
        self.assertEqual(int(mask[400, 600]), 255)

        curves = _extract_laser_curves(img, exclude_mask=mask)
        merged: dict[int, float] = {}
        for c in curves:
            merged.update(c)
        errs = [abs(merged[x] - true_centers[x]) for x in range(195, 405) if x in merged]
        self.assertGreater(len(errs), 180)
        self.assertLess(max(errs), 0.20)
        # Ensure marker pixels did not leak into extracted laser curves
        self.assertFalse(any((90 <= x <= 110) or (590 <= x <= 610) for x in merged))


if __name__ == "__main__":
    unittest.main()