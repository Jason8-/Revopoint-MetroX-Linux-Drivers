"""Offline unit tests for MetroX USB/HID protocol builders and calibration parsing."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
