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
    HW_KEY_CODE_LEGACY_MINUS,
    HW_KEY_CODE_LEGACY_PLAY,
    HW_KEY_CODE_LEGACY_PLUS,
    HW_KEY_CODE_MENU,
    HW_KEY_CODE_MINUS,
    HW_KEY_CODE_PLAY,
    HW_KEY_CODE_PLUS,
    FrameButtonState,
    HardwareButtonTracker,
    build_file_read_packet,
    build_hid_packet,
    build_imu_packet,
    build_shell_packet,
    map_button_code,
    parse_file_read_header,
    parse_frame_button_header,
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

    def test_frame_button_header_and_tracker(self) -> None:
        ff_hdr = bytes.fromhex("616263644be198f87200000081d5d1ac")
        ls_hdr = bytes.fromhex("61626364fc94fff97200000081d5d1ac")
        st_ff = parse_frame_button_header(ff_hdr)
        st_ls = parse_frame_button_header(ls_hdr)
        self.assertIsNotNone(st_ff)
        self.assertIsNotNone(st_ls)
        self.assertEqual(st_ff.key_code, HW_KEY_CODE_PLAY)
        self.assertEqual(st_ff.key_level, 0)
        self.assertEqual(st_ff.key_time_ms, 2899432833)
        self.assertEqual(st_ls.key_code, HW_KEY_CODE_PLAY)
        self.assertEqual(st_ls.key_level, 0)
        self.assertEqual(st_ls.key_time_ms, 2899432833)
        self.assertNotEqual(st_ff.frame_tag, st_ls.frame_tag)

        self.assertIsNone(parse_frame_button_header(b"abcd\x00\x00\x00"))
        self.assertIsNone(parse_frame_button_header(b"wxyz" + b"\x00" * 12))

        self.assertEqual(map_button_code(HW_KEY_CODE_PLAY, "D24B37555H6K10L18"), "play")
        self.assertEqual(map_button_code(HW_KEY_CODE_PLUS, "D24B37555H6K10L18"), "plus")
        self.assertEqual(map_button_code(HW_KEY_CODE_MINUS, "D24B37555H6K10L18"), "minus")
        self.assertEqual(map_button_code(HW_KEY_CODE_MENU, "D24B37555H6K10L18"), "menu")
        self.assertEqual(map_button_code(HW_KEY_CODE_PLAY, "D24B37555H6K11L30"), "menu")
        self.assertEqual(map_button_code(HW_KEY_CODE_MENU, "D24B37555H6K11L30"), "play")
        self.assertEqual(map_button_code(HW_KEY_CODE_LEGACY_PLAY, ""), "play")
        self.assertEqual(map_button_code(HW_KEY_CODE_LEGACY_PLUS, ""), "plus")
        self.assertEqual(map_button_code(HW_KEY_CODE_LEGACY_MINUS, ""), "minus")
        self.assertIsNone(map_button_code(0x01, "D24B37555H6K10L18"))

        tracker = HardwareButtonTracker(serial="D24B37555H6K10L18")
        # First 2 frames seed without firing (including boot sentinel 0x48 or prior release)
        self.assertIsNone(tracker.update(None))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_LEGACY_PLAY, 1, 1733650000, 1)))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_LEGACY_PLAY, 1, 1733650000, 2)))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_LEGACY_PLAY, 1, 1733650000, 3)))

        # Normal press + hold + release
        self.assertEqual(tracker.update(FrameButtonState(HW_KEY_CODE_PLUS, 1, 1733650100, 4)), "plus")
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLUS, 1, 1733650100, 5)))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLUS, 0, 1733650200, 6)))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLUS, 0, 1733650200, 7)))

        # Fast tap where down+up both occurred between two UVC frames
        self.assertEqual(tracker.update(FrameButtonState(HW_KEY_CODE_PLAY, 0, 1733650300, 8)), "play")
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLAY, 0, 1733650300, 9)))

        # reset() re-seeds for 2 frames before firing again
        tracker.reset()
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLAY, 1, 1733650400, 10)))
        self.assertIsNone(tracker.update(FrameButtonState(HW_KEY_CODE_PLAY, 1, 1733650400, 11)))
        self.assertEqual(tracker.update(FrameButtonState(HW_KEY_CODE_MINUS, 1, 1733650500, 12)), "minus")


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

    def test_device_io_lock_and_mode_commands(self) -> None:
        import threading
        from metrox_linux.device import MetroXDevice

        dev = MetroXDevice()
        self.assertTrue(hasattr(dev, "_io_lock"))
        cmds: list[str] = []
        active_depth = [0]
        max_concurrent = [0]

        def fake_shell(cmd: str, wait_reply: bool = False):
            with dev._io_lock:
                active_depth[0] += 1
                max_concurrent[0] = max(max_concurrent[0], active_depth[0])
                cmds.append(cmd)
                active_depth[0] -= 1
            return None

        dev.shell = fake_shell  # type: ignore[method-assign]
        dev.configure_full_field(width=800, height=600, exposure_us=1200, gain=6, projector=True)
        self.assertTrue(any("0x48d 0" in c.lower() for c in cmds))
        self.assertTrue(any("0x707 150 500" in c.lower() for c in cmds))
        self.assertTrue(any("0x484 1" in c.lower() for c in cmds))

        cmds.clear()
        dev.configure_laser(width=1600, height=1200, exposure_us=1100, gain=4, laser_on=False, keep_stream=True)
        lowered = [c.lower() for c in cmds]
        self.assertTrue(any("0x484 0" in c for c in lowered))
        self.assertTrue(any("0x3001 7" in c for c in lowered))
        self.assertTrue(any("0x903 0x10" in c for c in lowered))
        self.assertTrue(any("0xb07 58" in c for c in lowered))
        self.assertTrue(any("0x910 7000" in c for c in lowered))
        self.assertTrue(any("0xb01 1" in c for c in lowered))
        self.assertTrue(any("0x48d 0" in c for c in lowered))

        cmds.clear()
        dev.configure_laser(width=800, height=600, exposure_us=950, gain=4, laser_on=True)
        lowered_800 = [c.lower() for c in cmds]
        self.assertTrue(any("0x903 0x10" in c for c in lowered_800))
        self.assertTrue(any("0xb07 58" in c for c in lowered_800))
        self.assertTrue(any("0x910 7000" in c for c in lowered_800))

        cmds.clear()
        dev.set_laser_enabled(True, laser_power=200)
        self.assertTrue(any("0xb01 1" in c.lower() for c in cmds))
        self.assertTrue(any("0x48d 200" in c.lower() for c in cmds))

        cmds.clear()
        dev.soft_reset_device(800, 600)
        lowered = [c.lower() for c in cmds]
        self.assertTrue(any("0x702 800 600" in c and "rk_preisp_1" in c for c in lowered))
        self.assertTrue(any("0x702 800 600" in c and "rk_preisp_2" in c for c in lowered))

        cmds.clear()
        dev.activate_laser_stream(exposure_us=1400, gain=6, laser_power=255, laser_on=True)
        lowered = [c.lower() for c in cmds]
        self.assertTrue(any("0x3001 7" in c for c in lowered))
        self.assertTrue(any("0x903 0x10" in c for c in lowered))
        self.assertTrue(any("0xb07 58" in c for c in lowered))
        self.assertTrue(any("0x910 7000" in c for c in lowered))
        self.assertTrue(any("0x48d 255" in c for c in lowered))
        self.assertTrue(any("0xb04 1" in c for c in lowered))
        self.assertFalse(any("0x702" in c for c in lowered))
        self.assertFalse(any("0x483" in c for c in lowered))

        cmds.clear()
        dev.activate_laser_stream(exposure_us=950, gain=4, laser_power=255, laser_on=True, gain_reg="0x40", b07=81)
        lowered_s = [c.lower() for c in cmds]
        self.assertTrue(any("0x903 0x40" in c for c in lowered_s))
        self.assertTrue(any("0xb07 81" in c for c in lowered_s))

        errors: list[Exception] = []

        def worker() -> None:
            try:
                for i in range(15):
                    dev.set_exposure_gain(1000 + i * 10, 5)
                    dev.set_laser_enabled(i % 2 == 0)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_hard_reset_usb_mocked(self) -> None:
        from unittest.mock import MagicMock, patch
        import sys
        import types
        from metrox_linux.device import MetroXDevice

        fake_usb_core = types.ModuleType("usb.core")
        fake_usb_core.find = MagicMock(return_value=object())  # type: ignore[attr-defined]
        fake_usb = types.ModuleType("usb")
        fake_usb.core = fake_usb_core  # type: ignore[attr-defined]

        dev = MetroXDevice()
        mock_handle = MagicMock()
        dev._dev = mock_handle
        calls: list[str] = []
        dev.close = lambda: (calls.append("close"), setattr(dev, "_dev", None))  # type: ignore[method-assign]
        dev.connect = lambda send_xu_init=False: calls.append("connect")  # type: ignore[method-assign]
        dev.send_uvc_xu_init = lambda: calls.append("xu_init")  # type: ignore[method-assign]
        dev.shell = lambda cmd, wait_reply=False: calls.append(f"shell:{cmd}")  # type: ignore[method-assign]

        with patch.dict(sys.modules, {"usb": fake_usb, "usb.core": fake_usb_core}):
            with patch("metrox_linux.device.time.sleep", return_value=None):
                with patch("metrox_linux.device.find_v4l2_devices", return_value={"depth": ["/dev/video4"], "rgb": ["/dev/video6"], "other": []}):
                    ok_rst = dev.hard_reset_usb(use_reboot=False, wait_s=2.0)
                    self.assertTrue(ok_rst)
                    mock_handle.reset.assert_called_once()
                    self.assertEqual(calls, ["close", "connect", "xu_init"])

                    calls.clear()
                    dev._dev = mock_handle
                    ok_reb = dev.hard_reset_usb(use_reboot=True, wait_s=2.0)
                    self.assertTrue(ok_reb)
                    self.assertIn("shell:reboot", calls)
                    self.assertIn("connect", calls)
                    self.assertIn("xu_init", calls)

    def test_clean_full_field_depth_strips_flying_edges(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _clean_full_field_depth

        d = np.zeros((60, 60), dtype=np.uint16)
        d[15:45, 15:45] = 30000  # 300.0 mm smooth plateau
        # Flying edge pixels along boundary jumping +120 mm
        d[15, 15:45] = 42000
        # Out-of-range pixels
        d[5, 5] = 5000
        d[5, 10:20] = 65000
        # Isolated speckle
        d[52, 52] = 28000
        d[52, 53] = 28000

        cleaned = _clean_full_field_depth(d, z_min_mm=120.0, z_max_mm=550.0, edge_thresh_mm=3.5)
        self.assertTrue(np.all(cleaned[15, 15:45] == 0))
        self.assertEqual(int(cleaned[5, 5]), 0)
        self.assertTrue(np.all(cleaned[5, 10:20] == 0))
        self.assertEqual(int(cleaned[52, 52]), 0)
        interior = cleaned[20:40, 20:40]
        self.assertTrue(np.all(interior >= 29900))
        self.assertTrue(np.all(interior <= 30100))

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_normalize_mode_mappings(self) -> None:
        from metrox_linux.web_ui import _mode_key, _normalize_mode

        self.assertEqual(_normalize_mode("full-field"), ("full-field", False))
        self.assertEqual(_normalize_mode("laser-800"), ("laser", False))
        self.assertEqual(_normalize_mode("laser-2mp"), ("laser", True))
        self.assertEqual(_normalize_mode("laser", True), ("laser", True))
        self.assertEqual(_normalize_mode("laser", False), ("laser", False))
        self.assertEqual(_mode_key("laser", True), "laser-2mp")
        self.assertEqual(_mode_key("laser", False), "laser-800")
        self.assertEqual(_mode_key("full-field", False), "full-field")

    @unittest.skipUnless(
        importlib.util.find_spec("open3d") is not None and importlib.util.find_spec("cv2") is not None,
        "open3d and cv2 required",
    )
    def test_tracking_states_and_relocalization(self) -> None:
        import numpy as np
        from metrox_linux.calibration import parse_camparam_yaml
        from metrox_linux.scanner import IncrementalFuser

        calib = parse_camparam_yaml(SAMPLE_YAML)
        fuser = IncrementalFuser(calib, voxel_size=2.0, min_fitness=0.35, remove_plane=False, mode="full-field")

        # Synthesize an asymmetric curved ridge so ICP has distinct yaw geometry
        h, w = calib.height, calib.width
        fx, fy = calib.camera_matrix_l[0][0], calib.camera_matrix_l[1][1]
        cx, cy = calib.camera_matrix_l[0][2], calib.camera_matrix_l[1][2]
        yy, xx = np.mgrid[120:440, 200:560]

        def render_dome(yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
            a = np.deg2rad(yaw_deg)
            u0 = (xx - cx) / fx * 320.0
            v0 = (yy - cy) / fy * 320.0
            xr = u0 * np.cos(a) + v0 * 0.25 * np.sin(a)
            z = 320.0 - 35.0 * np.exp(-((xr / 42.0) ** 2 + (v0 / 55.0) ** 2)) - 12.0 * np.sin(xr / 28.0) * np.exp(-(v0 / 60.0) ** 2)
            mask = (xr * xr / (58.0 ** 2) + v0 * v0 / (70.0 ** 2)) <= 1.0
            d = np.zeros((h, w), dtype=np.uint16)
            d[yy[mask], xx[mask]] = np.rint(z[mask] * 100.0).astype(np.uint16)
            ir = np.full((h, w), 120, dtype=np.uint8)
            return d, ir

        d0, ir0 = render_dome(0.0)
        _, _, _, _, ok0 = fuser.add_frame(d0, ir0)
        self.assertTrue(ok0)
        self.assertEqual(fuser.tracking_state, "ok")

        # 3 dropped frames transition tracking_state: degraded -> degraded -> lost
        empty_d = np.zeros((h, w), dtype=np.uint16)
        for expected_state in ("degraded", "degraded", "lost"):
            _, _, _, _, acc = fuser.add_frame(empty_d, ir0)
            self.assertFalse(acc)
            self.assertEqual(fuser.tracking_state, expected_state)
        self.assertEqual(fuser.missed_streak, 3)
        self.assertNotEqual(fuser.tracking_warning, "")

        # Next frame (matching reference geometry) should recover cleanly
        d_rec, ir_rec = render_dome(2.0)
        _, _, _, _, acc_rec = fuser.add_frame(d_rec, ir_rec)
        self.assertTrue(acc_rec)
        self.assertEqual(fuser.missed_streak, 0)
        self.assertIn(fuser.tracking_state, ("ok", "recovered"))

        # Explicit Laser _update_tracking cycle verification
        lfuser = IncrementalFuser(calib, voxel_size=0.5, mode="laser")
        lfuser._update_tracking(True, False, 1.0, 0.2, 8)
        self.assertEqual(lfuser.tracking_state, "ok")
        for s_exp in ("degraded", "degraded", "lost"):
            lfuser._update_tracking(False, False, 0.0, 0.0, 1)
            self.assertEqual(lfuser.tracking_state, s_exp)
        lfuser._update_tracking(True, True, 0.8, 0.4, 7)
        self.assertEqual(lfuser.tracking_state, "recovered")
        self.assertEqual(lfuser.recovery_count, 1)

    @unittest.skipUnless(importlib.util.find_spec("open3d") is not None, "open3d not installed")
    def test_tsdf_finalize_outward_normals(self) -> None:
        import numpy as np
        from metrox_linux.calibration import parse_camparam_yaml
        from metrox_linux.scanner import IncrementalFuser

        calib = parse_camparam_yaml(SAMPLE_YAML)
        fuser = IncrementalFuser(calib, voxel_size=2.0, remove_plane=False, mode="full-field")
        h, w = calib.height, calib.width
        fx, fy = calib.camera_matrix_l[0][0], calib.camera_matrix_l[1][1]
        cx, cy = calib.camera_matrix_l[0][2], calib.camera_matrix_l[1][2]
        yy, xx = np.mgrid[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        u0 = (xx - cx) / fx * 300.0
        v0 = (yy - cy) / fy * 300.0
        r2 = u0 * u0 + v0 * v0
        sph = r2 <= (40.0 ** 2)
        z_surf = 300.0 - 25.0 * (1.0 - r2 / (40.0 ** 2))
        d = np.zeros((h, w), dtype=np.uint16)
        d[yy[sph], xx[sph]] = np.rint(z_surf[sph] * 100.0).astype(np.uint16)
        ir = np.full((h, w), 160, dtype=np.uint8)

        # Feed multiple views across >5 deg yaw so TSDF integrates keyframes cleanly
        _, _, _, _, ok0 = fuser.add_frame(d, ir)
        self.assertTrue(ok0)
        self.assertGreater(len(fuser.keyframes), 0)
        for ang_deg in (8.0, 16.0, 24.0):
            a = np.deg2rad(ang_deg)
            c_a, s_a = np.cos(a), np.sin(a)
            t_kf = np.eye(4)
            t_kf[:3, :3] = np.array([[c_a, 0.0, s_a], [0.0, 1.0, 0.0], [-s_a, 0.0, c_a]])
            pivot = np.array([0.0, 0.0, 300.0])
            t_kf[:3, 3] = pivot - t_kf[:3, :3] @ pivot
            kf_idx = len(fuser.keyframes)
            fuser.keyframes.append((fuser.keyframes[0][0], t_kf))
            fuser._ff_tsdf_frames.append((d, np.repeat(ir[:, :, None], 3, axis=2), kf_idx))

        out_pcd = fuser.finalize()
        self.assertIsNotNone(fuser.last_tsdf_mesh)
        self.assertGreater(len(out_pcd.points), 300)
        self.assertTrue(out_pcd.has_normals())
        pts = np.asarray(out_pcd.points)
        nrms = np.asarray(out_pcd.normals)
        # Camera at z~0 looking at dome centered at z~300 -> front normals must face camera (n_z < 0)
        self.assertGreater(float((nrms[:, 2] < 0.0).mean()), 0.90)

    def test_rectified_intrinsics_matches_q_frame(self) -> None:
        import numpy as np
        from metrox_linux.calibration import StereoCalibration
        from metrox_linux.scanner import _rectified_intrinsics, _triangulate_raw_q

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
        u, v, d = 320.0, 210.0, 25.0
        pts_q = _triangulate_raw_q([(u, v, d)], cal, 800, 600, 120.0, 550.0)
        self.assertEqual(len(pts_q), 1)
        fx, fy, cx, cy = _rectified_intrinsics(cal, 800, 600)
        z = float(pts_q[0, 2])
        p_rec = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
        self.assertLess(float(np.linalg.norm(p_rec - pts_q[0])), 1e-4)

    def test_match_laser_curves_strict_one_to_one(self) -> None:
        import numpy as np
        from metrox_linux.calibration import parse_camparam_yaml
        from metrox_linux.scanner import _match_laser_curves

        cal = parse_camparam_yaml(SAMPLE_YAML)
        cl = [{x: 240.0 + 0.1 * (x - 100) for x in range(100, 160)}]
        # Cr0 matches all 60 cols at d ~ +20 px (Z ~ 310 mm); cr1 is a spurious parallel curve on cols 140..160
        cr = [
            {x: (240.0 + 0.1 * (x - 100)) - 20.0 for x in range(100, 160)},
            {x: (240.0 + 0.1 * (x - 100)) - 5.0 for x in range(140, 160)},
        ]
        xyz = _match_laser_curves(cl, cr, cal, 800, 600, z_min_mm=120.0, z_max_mm=550.0)
        # Strict 1-to-1 locking must only match cl[0] to cr[0] (~60 pts), never emitting cr[1] ghost points
        self.assertLessEqual(len(xyz), 60)
        self.assertGreaterEqual(len(xyz), 50)

    @unittest.skipUnless(importlib.util.find_spec("open3d") is not None, "open3d not installed")
    def test_full_field_posegraph_connected_on_gap(self) -> None:
        import numpy as np
        import open3d as o3d
        from metrox_linux.calibration import parse_camparam_yaml
        from metrox_linux.scanner import IncrementalFuser

        cal = parse_camparam_yaml(SAMPLE_YAML)
        fuser = IncrementalFuser(cal, voxel_size=2.0, remove_plane=False, mode="full-field")
        # 7 keyframes where keyframe 3->4 has disjoint non-overlapping dummy patches forcing low ICP fitness
        for i in range(7):
            p = o3d.geometry.PointCloud()
            off = 60.0 if i == 3 else 0.0
            pts = np.column_stack((
                np.linspace(-10 + off, 10 + off, 25),
                np.linspace(-10, 10, 25),
                np.full(25, 300.0) + 0.2 * np.sin(np.linspace(0, 3, 25)),
            ))
            p.points = o3d.utility.Vector3dVector(pts)
            p.estimate_normals()
            fuser.keyframes.append((p, np.eye(4)))
            fuser._ff_kf_markers.append(np.empty((0, 3)))
        fuser.global_pcd = fuser.keyframes[0][0]
        res = fuser.finalize()
        self.assertGreater(len(res.points), 0)

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_clamped_marker_centroid_resists_laser_slash(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _detect_markers_and_mask

        img = np.full((1200, 1600), 15, dtype=np.uint8)
        yy, xx = np.ogrid[:1200, :1600]
        r2 = (xx - 400.0) ** 2 + (yy - 300.0) ** 2
        img[r2 <= 64.0] = 75
        # Saturated 255 laser stripe intersecting one side of the marker
        img[(r2 <= 64.0) & (xx >= 404) & (xx <= 406)] = 255

        markers, _ = _detect_markers_and_mask(img)
        self.assertEqual(len(markers), 1)
        cx, cy, _ = markers[0]
        self.assertAlmostEqual(cx, 400.0, delta=0.5)
        self.assertAlmostEqual(cy, 300.0, delta=0.5)

    def test_align_by_markers_continuous_rejects_180_flip(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _align_by_markers_ransac, _rot_step_deg

        # Near-regular square + outer points where 4/8 match at 5 deg and an accidental 180 deg symmetry exists
        ref_base = np.array([
            [-40.0, -40.0, 300.0],
            [40.0, -40.0, 300.0],
            [40.0, 40.0, 300.0],
            [-40.0, 40.0, 300.0],
            [-75.0, 10.0, 305.0],
            [68.0, -15.0, 295.0],
            [12.0, 82.0, 310.0],
            [-18.0, -78.0, 298.0],
        ])
        a = np.deg2rad(5.0)
        r_small = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        # First 4 markers undergo the true 5-deg rotation; 4 spurious detections mirror ref_base[4:8] by 180 deg
        src_small = (r_small.T @ ref_base[:4].T).T
        src_flip = np.vstack((src_small, -ref_base[4:8] * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, 600.0])))

        res = _align_by_markers_ransac(
            src_flip, ref_base, init_transform=np.eye(4), inlier_thresh_mm=2.5, max_step_deg=35.0
        )
        self.assertIsNotNone(res)
        t_est, n_inl, rmse = res
        self.assertGreaterEqual(n_inl, 4)
        self.assertLess(rmse, 0.2)
        self.assertLess(_rot_step_deg(np.eye(4), t_est), 15.0)

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_2mp_marker_detector_rejects_laser_stripe_and_bright_bust(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _detect_markers_and_mask

        img = np.full((1200, 1600), 15, dtype=np.uint8)
        yy, xx = np.ogrid[:1200, :1600]
        # 1. Valid dark-surround turntable marker (r=12, peak=240)
        img[(xx - 300.0) ** 2 + (yy - 300.0) ** 2 <= 144.0] = 240
        # 2. Bright highlight (r=12, peak=240) sitting on an illuminated bust region (intensity=52 < bin_thr)
        img[(xx - 1000.0) ** 2 + (yy - 400.0) ** 2 <= 1600.0] = 52
        img[(xx - 1000.0) ** 2 + (yy - 400.0) ** 2 <= 144.0] = 240
        # 3. 6-px wide 255 diagonal laser stripe
        for x in range(100, 600):
            yc = int(round(500 + 0.4 * (x - 100)))
            img[yc - 3 : yc + 3, x] = 255

        markers, _ = _detect_markers_and_mask(img)
        self.assertEqual(len(markers), 1)
        self.assertAlmostEqual(markers[0][0], 300.0, delta=0.5)
        self.assertAlmostEqual(markers[0][1], 300.0, delta=0.5)

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_extract_laser_curves_separates_parallel_stripes(self) -> None:
        import numpy as np
        from metrox_linux.scanner import _extract_laser_curves

        h, w = 600, 800
        img = np.full((h, w), 5, dtype=np.uint8)
        gt1, gt2 = {}, {}
        for x in range(150, 351):
            y1 = 220.0 + 0.2 * (x - 150)
            y2 = y1 + 14.0
            gt1[x] = y1
            gt2[x] = y2
            for yc in (y1, y2):
                yi = int(round(yc))
                for dy in (-2, -1, 0, 1, 2):
                    y = yi + dy
                    val = int(round(5 + 180.0 * np.exp(-0.5 * ((y - yc) / 0.65) ** 2)))
                    img[y, x] = max(int(img[y, x]), val)

        curves = _extract_laser_curves(img)
        self.assertGreaterEqual(len(curves), 2)
        # Match one extracted curve closely to gt1 and another distinct curve closely to gt2
        matched_1 = [c for c in curves if len(c) > 150 and np.median([abs(c[x] - gt1[x]) for x in c if x in gt1]) < 0.3]
        matched_2 = [c for c in curves if len(c) > 150 and np.median([abs(c[x] - gt2[x]) for x in c if x in gt2]) < 0.3]
        self.assertGreaterEqual(len(matched_1), 1)
        self.assertGreaterEqual(len(matched_2), 1)
        c1, c2 = matched_1[0], matched_2[0]
        self.assertLess(max(abs(c1[x] - gt1[x]) for x in range(165, 335) if x in c1), 0.30)
        self.assertLess(max(abs(c2[x] - gt2[x]) for x in range(165, 335) if x in c2), 0.30)

        # Verify steep diagonal stripe (slope=0.6) with a masked gap links cleanly and stays accurate
        img_d = np.full((h, w), 5, dtype=np.uint8)
        gt_d = {}
        for x in range(120, 420):
            yc = 140.0 + 0.6 * (x - 120)
            gt_d[x] = yc
            yi = int(round(yc))
            for dy in (-2, -1, 0, 1, 2):
                y = yi + dy
                if 0 <= y < h:
                    img_d[y, x] = int(round(5 + 190.0 * np.exp(-0.5 * ((y - yc) / 0.65) ** 2)))
        mask_d = np.zeros((h, w), dtype=np.uint8)
        mask_d[:, 240:243] = 255  # 3px masked marker gap
        curves_d = _extract_laser_curves(img_d, exclude_mask=mask_d)
        self.assertEqual(len(curves_d), 1)
        cd = curves_d[0]
        self.assertGreater(len(cd), 260)
        self.assertFalse(any(240 <= x <= 242 for x in cd))
        self.assertLess(max(abs(cd[x] - gt_d[x]) for x in range(135, 405) if x in cd and abs(x - 241) >= 3), 0.30)

    def test_bluetooth_turntable_commands_and_adaptive_speed(self) -> None:
        from unittest.mock import MagicMock
        from metrox_linux.bluetooth import (
            RevopointTurntableClient,
            compute_adaptive_speed,
            format_tilt_value_cmd,
            format_turn_angle_cmd,
            format_turn_speed_cmd,
        )

        # Lower FPS -> larger sec/rev (slower); higher FPS -> smaller sec/rev (faster)
        sp_low = compute_adaptive_speed(2.0, mode="laser", high_res=True)
        sp_mid = compute_adaptive_speed(6.0, mode="full-field", high_res=False)
        sp_high = compute_adaptive_speed(15.0, mode="laser", high_res=False)
        self.assertGreater(sp_low, sp_mid)
        self.assertGreater(sp_mid, sp_high)
        self.assertEqual(compute_adaptive_speed(0.5, mode="laser", high_res=True), 90.0)
        self.assertEqual(compute_adaptive_speed(60.0, mode="laser", high_res=False), 18.0)

        self.assertEqual(format_turn_speed_cmd(5.0), "+CT,TURNSPEED=18.0;")
        self.assertEqual(format_turn_speed_cmd(120.0), "+CT,TURNSPEED=90.0;")
        self.assertEqual(format_turn_angle_cmd(360.0), "+CT,TURNANGLE=360.0;")
        self.assertEqual(format_tilt_value_cmd(45.0), "+CR,TILTVALUE=30.0;")
        self.assertEqual(format_tilt_value_cmd(-45.0), "+CR,TILTVALUE=-30.0;")

        tt = RevopointTurntableClient()
        try:
            sent: list[str] = []
            tt.connected = True
            tt.send_command = MagicMock(side_effect=lambda cmd, wait_rx_s=0.0: (sent.append(cmd), "+OK;")[1])  # type: ignore[method-assign]
            tt.set_rotation_speed(42.0)
            tt.start_rotation(3600.0)
            tt.set_tilt(12.0)
            tt.stop_rotation()
            tt.home_tilt()
            self.assertEqual(
                sent,
                ["+CT,TURNSPEED=42.0;", "+CT,TURNANGLE=3600.0;", "+CR,TILTVALUE=12.0;", "+CT,STOP;", "+CR,TOZERO;"],
            )
        finally:
            tt.shutdown()

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_scanner_session_auto_turntable_tracking_and_fps(self) -> None:
        from unittest.mock import MagicMock
        from metrox_linux.web_ui import ScannerSession

        with tempfile.TemporaryDirectory() as tmp:
            sess = ScannerSession(out_dir=tmp)
            try:
                sess._turntable.connected = True
                sess._turntable.set_rotation_speed = MagicMock(return_value=True)  # type: ignore[method-assign]
                sess._turntable.start_rotation = MagicMock(return_value=True)  # type: ignore[method-assign]
                sess._turntable.stop_rotation = MagicMock(return_value=True)  # type: ignore[method-assign]
                sess._turntable.stop_tilt = MagicMock(return_value=True)  # type: ignore[method-assign]
                sess._turntable.set_tilt = MagicMock(return_value=True)  # type: ignore[method-assign]

                class DummyFuser:
                    tracking_state = "ok"
                    missed_streak = 0

                sess._fuser = DummyFuser()  # type: ignore[assignment]
                sess.tt_spinning = True
                sess.tt_speed = 36.0
                sess.tt_tilt = -10.0
                sess._tt_tilt_target = -10.0
                sess.fps = 2.0
                sess.mode = "laser"
                sess.high_res = True
                sess._tt_last_speed_ts = 0.0

                # 1. Low FPS slows turntable down (higher sec/rev)
                sess._turntable_auto_step()
                self.assertEqual(sess.tt_speed, 90.0)
                sess._turntable.set_rotation_speed.assert_called_with(90.0)

                # 2. Lost tracking pauses rotation & stops tilt
                DummyFuser.tracking_state = "lost"
                DummyFuser.missed_streak = 3
                sess._turntable_auto_step()
                self.assertFalse(sess.tt_spinning)
                self.assertTrue(sess.tt_paused_tracking)
                sess._turntable.stop_rotation.assert_called_once()
                sess._turntable.stop_tilt.assert_called_once()

                # 3. Continued lost tracking steps tilt back 1 deg at a time toward 0 (1s cadence)
                sess._tt_last_tilt_recover_ts -= 1.1
                sess._turntable_auto_step()
                self.assertEqual(sess.tt_tilt, -9.0)
                sess._turntable.set_tilt.assert_called_with(-9.0)

                sess._tt_last_tilt_recover_ts -= 1.1
                sess._turntable_auto_step()
                self.assertEqual(sess.tt_tilt, -8.0)
                sess._turntable.set_tilt.assert_called_with(-8.0)

                # 4. Tracking recovery stops tilting back and resumes rotation cleanly using scan_fps
                DummyFuser.tracking_state = "recovered"
                DummyFuser.missed_streak = 0
                sess.fps = 22.0
                sess.scan_fps = 16.0
                sess.high_res = False
                sess._turntable_auto_step()
                self.assertTrue(sess.tt_spinning)
                self.assertFalse(sess.tt_paused_tracking)
                self.assertEqual(sess.tt_tilt, -8.0)
                self.assertEqual(sess.tt_speed, 18.0)
                sess._turntable.start_rotation.assert_called_with(3600.0)

                # 5. Auto-tilt ramps gently 1 deg at a time toward target instead of jumping
                DummyFuser.tracking_state = "ok"
                sess._tt_tilt_target = 6.0
                sess.tt_tilt = 0.0
                sess._tt_last_tilt_ts -= 1.1
                sess._turntable_auto_step()
                self.assertEqual(sess.tt_tilt, 1.0)
                sess._turntable.set_tilt.assert_called_with(1.0)
            finally:
                sess._turntable.shutdown()

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_factory_rectify_bank_classification_and_dx_bias(self) -> None:
        import numpy as np
        from metrox_linux.calibration import load_factory_rectify_rotations
        from metrox_linux.scanner import _match_laser_curves, classify_laser_bank

        cal = parse_camparam_yaml(SAMPLE_YAML)
        with tempfile.TemporaryDirectory() as tmp:
            # Synthesize valid mapparamL/R.bin storing H_inv = R_gt^T @ P[:3,:3]^-1
            pl3 = np.array(cal.p_l, dtype=np.float64)[:, :3]
            pr3 = np.array(cal.p_r, dtype=np.float64)[:, :3]
            a = np.deg2rad(11.0)
            r1_gt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
            r2_gt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(-a), -np.sin(-a)], [0.0, np.sin(-a), np.cos(-a)]])
            for fname, r_gt, p3 in [("mapparamL.bin", r1_gt, pl3), ("mapparamR.bin", r2_gt, pr3)]:
                h_inv = r_gt.T @ np.linalg.inv(p3)
                buf = bytearray(148)
                struct.pack_into("<3I", buf, 0, 1200, 1600, 5)
                arr = np.zeros(34, dtype=np.float32)
                arr[25:34] = h_inv.astype(np.float32).ravel()
                buf[12 : 12 + 34 * 4] = arr.tobytes()
                Path(tmp, fname).write_bytes(bytes(buf))
            rot = load_factory_rectify_rotations(tmp, cal)
            self.assertIsNotNone(rot)
            r1_rec, r2_rec = rot
            self.assertTrue(np.allclose(r1_rec, r1_gt, atol=1e-4))
            self.assertTrue(np.allclose(r2_rec, r2_gt, atol=1e-4))

        # Test bank classification ('\\' vs '/')
        h, w = 600, 800
        for sign, expected in [(0.45, "\\"), (-0.45, "/")]:
            img = np.full((h, w), 10, dtype=np.uint8)
            for off in (150.0, 280.0):
                for x in range(150, 500):
                    yc = int(round(off + sign * (x - 300)))
                    if 3 <= yc < h - 3:
                        img[yc - 1 : yc + 2, x] = 220
            self.assertEqual(classify_laser_bank(img), expected)

        # Test <3 marker pairs early return in _match_markers_raw_with_dx
        from metrox_linux.scanner import _match_markers_raw_with_dx

        empty_pts, empty_dx = _match_markers_raw_with_dx([], [], cal, 800, 600)
        self.assertEqual(empty_pts.shape, (0, 3))
        self.assertEqual(empty_dx, 0.0)

        # Test dx_bias compensation removes crossing Z error between '\' and '/' stripes
        d_true = 20.0
        slope = 0.5
        cl_bs = {x: 300.0 + slope * (x - 400) for x in range(360, 441)}
        cr_bs = {x: 300.0 + slope * ((x + 1.0) - 400) - d_true for x in range(359, 441)}
        cl_sl = {x: 300.0 - slope * (x - 400) for x in range(360, 441)}
        cr_sl = {x: 300.0 - slope * ((x + 1.0) - 400) - d_true for x in range(359, 441)}
        xyz_bs = _match_laser_curves([cl_bs], [cr_bs], cal, 800, 600, dx_bias=1.0)
        xyz_sl = _match_laser_curves([cl_sl], [cr_sl], cal, 800, 600, dx_bias=1.0)
        p_bs = xyz_bs[np.argmin(np.abs(xyz_bs[:, 0] - 0.0))]
        p_sl = xyz_sl[np.argmin(np.abs(xyz_sl[:, 0] - 0.0))]
        self.assertAlmostEqual(float(p_bs[2]), float(p_sl[2]), delta=0.05)

    @unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "opencv-python (cv2) not installed")
    def test_scanner_session_hardware_buttons(self) -> None:
        import threading
        import time
        from unittest.mock import MagicMock
        from metrox_linux.web_ui import ScannerSession

        with tempfile.TemporaryDirectory() as tmp:
            sess = ScannerSession(out_dir=tmp)
            try:
                sess._dev = MagicMock()  # type: ignore[assignment]
                sess.mode = "laser"
                sess.manual = False
                sess.exposure = 1265
                sess.gain = 6

                # '+' switches to manual exposure and steps up monotonically on the 50us grid
                sess._handle_hardware_button("plus")
                self.assertTrue(sess.manual)
                self.assertEqual(sess.exposure, 1350)
                self.assertEqual(sess.hw_button_seq, 1)
                self.assertEqual(sess.last_hw_button, "plus")
                sess._dev.set_laser_enabled.assert_called_once_with(True)
                sess._dev.set_exposure_gain.assert_called_with(1350, 6)

                sess._handle_hardware_button("plus")
                self.assertEqual(sess.exposure, 1450)
                sess.exposure = 2950
                sess._handle_hardware_button("plus")
                self.assertEqual(sess.exposure, 3000)
                sess._handle_hardware_button("plus")
                self.assertEqual(sess.exposure, 3000)

                # '-' switches to / stays in manual mode and clamps at 100us
                sess._handle_hardware_button("minus")
                self.assertEqual(sess.exposure, 2900)
                sess.exposure = 150
                sess._handle_hardware_button("minus")
                self.assertEqual(sess.exposure, 100)
                sess._handle_hardware_button("minus")
                self.assertEqual(sess.exposure, 100)

                # 'M' toggles manual/auto exposure and laser preview emitter when idle
                sess._dev.set_laser_enabled.reset_mock()
                sess._handle_hardware_button("menu")
                self.assertFalse(sess.manual)
                self.assertEqual(sess.last_hw_button, "menu")
                sess._dev.set_laser_enabled.assert_called_once_with(False)

                sess._handle_hardware_button("menu")
                self.assertTrue(sess.manual)
                sess._dev.set_laser_enabled.assert_called_with(True)

                # Play button starts/stops scan on background thread with 0.5s debounce
                start_ev = threading.Event()
                stop_ev = threading.Event()
                sess.start_scan = MagicMock(side_effect=lambda *a, **kw: (start_ev.set(), True)[1])  # type: ignore[method-assign]
                sess.stop_scan_and_fuse = MagicMock(side_effect=lambda: stop_ev.set())  # type: ignore[method-assign]

                sess.scanning = False
                sess._handle_hardware_button("play")
                self.assertTrue(start_ev.wait(timeout=2.0))
                sess.start_scan.assert_called_once()
                for _ in range(50):
                    if not sess._play_toggle_busy:
                        break
                    time.sleep(0.01)
                self.assertFalse(sess._play_toggle_busy)

                # Immediate bounce press within 0.5s must be ignored
                prev_seq = sess.hw_button_seq
                sess._handle_hardware_button("play")
                self.assertEqual(sess.hw_button_seq, prev_seq)
                sess.start_scan.assert_called_once()

                # Play press while scanning stops scan
                sess._last_play_btn_ts -= 0.6
                sess.scanning = True
                sess._handle_hardware_button("play")
                self.assertTrue(stop_ev.wait(timeout=2.0))
                sess.stop_scan_and_fuse.assert_called_once()
                for _ in range(50):
                    if not sess._play_toggle_busy:
                        break
                    time.sleep(0.01)
                self.assertFalse(sess._play_toggle_busy)

                # Buttons are ignored while fusing
                sess.scanning = False
                sess.fusing = True
                sess._last_play_btn_ts -= 0.6
                prev_seq = sess.hw_button_seq
                prev_exp = sess.exposure
                sess._handle_hardware_button("play")
                sess._handle_hardware_button("plus")
                self.assertEqual(sess.hw_button_seq, prev_seq)
                self.assertEqual(sess.exposure, prev_exp)
            finally:
                sess._turntable.shutdown()


if __name__ == "__main__":
    unittest.main()
