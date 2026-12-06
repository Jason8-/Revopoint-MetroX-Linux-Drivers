"""Calibration file parser and stereo 3D reprojection helpers for Revopoint MetroX."""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CALIBRATION_FILES = (
    "/data/camparam/camparam.yaml",
    "/data/camparam/metroExtra.bin",
    "/data/camparam/LC_RT.bin",
    "/data/camparam/Distort.bin",
    "/data/camparam/Pl.bin",
    "/data/camparam/camparamLR/Q.bin",
    "/data/camparam/mapparamL.bin",
    "/data/camparam/mapparamR.bin",
    "/data/camparam/Prgb.bin",
)


@dataclass
class StereoCalibration:
    """Parsed MetroX factory stereo calibration from camparam.yaml."""

    device_id: str
    last_time: str
    width: int
    height: int
    camera_matrix_l: list[list[float]]
    dist_coeff_l: list[float]
    camera_matrix_r: list[list[float]]
    dist_coeff_r: list[float]
    stereo_rotation: list[list[float]]
    stereo_translation: list[float]
    p_l: list[list[float]]
    p_r: list[list[float]]
    q_matrix: list[list[float]]


def _reshape(flat: list[float], rows: int, cols: int) -> list[list[float]]:
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def parse_camparam_yaml(text: str) -> StereoCalibration:
    """Parse OpenCV FileStorage YAML (%YAML:1.0) without external YAML dependencies."""
    device_id = ""
    last_time = ""
    width = 1600
    height = 1200

    m = re.search(r'deviceID:\s*"([^"]+)"', text)
    if m:
        device_id = m.group(1)
    m = re.search(r'lastTime:\s*"([^"]+)"', text)
    if m:
        last_time = m.group(1)
    m = re.search(r'width:\s*"?(\d+)"?', text)
    if m:
        width = int(m.group(1))
    m = re.search(r'height:\s*"?(\d+)"?', text)
    if m:
        height = int(m.group(1))

    matrices: dict[str, tuple[int, int, list[float]]] = {}
    pattern = re.compile(
        r"(\w+):\s*!!opencv-matrix\s+rows:\s*(\d+)\s+cols:\s*(\d+)\s+dt:\s*\w+\s+data:\s*\[([^\]]+)\]",
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        name = match.group(1)
        rows = int(match.group(2))
        cols = int(match.group(3))
        vals = [float(x.strip()) for x in match.group(4).replace("\n", " ").split(",") if x.strip()]
        matrices[name] = (rows, cols, vals)

    def mat(name: str) -> list[list[float]]:
        r, c, v = matrices[name]
        return _reshape(v, r, c)

    def vec(name: str) -> list[float]:
        return matrices[name][2]

    return StereoCalibration(
        device_id=device_id,
        last_time=last_time,
        width=width,
        height=height,
        camera_matrix_l=mat("cameraMatrixL"),
        dist_coeff_l=vec("distCoeffL"),
        camera_matrix_r=mat("cameraMatrixR"),
        dist_coeff_r=vec("distCoeffR"),
        stereo_rotation=mat("steroRotation"),
        stereo_translation=vec("steroTranslation"),
        p_l=mat("pL"),
        p_r=mat("pR"),
        q_matrix=mat("Q"),
    )


def parse_float_bin(path: str | Path, endian: str = "<", fmt: str = "f") -> list[float]:
    """Read a raw binary float32/float64 array file (e.g. Q.bin, LC_RT.bin, Distort.bin)."""
    raw = Path(path).read_bytes()
    elem_size = struct.calcsize(fmt)
    count = len(raw) // elem_size
    return list(struct.unpack(f"{endian}{count}{fmt}", raw[: count * elem_size]))


def write_ply(path: str | Path, points_xyz: Any, colors_rgb: Any | None = None) -> int:
    """Write an Nx3 float array (and optional Nx3 uint8 RGB) to an ASCII PLY file."""
    import numpy as np

    pts = np.asarray(points_xyz, dtype=np.float32)
    mask = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0) & (pts[:, 2] < 5000)
    pts = pts[mask]

    has_color = colors_rgb is not None
    if has_color:
        cols = np.asarray(colors_rgb, dtype=np.uint8)[mask]

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if has_color:
            for (x, y, z), (r, g, b) in zip(pts, cols):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for x, y, z in pts:
                f.write(f"{x:.3f} {y:.3f} {z:.3f}\n")
    return len(pts)


def reconstruct_pointcloud(
    left: Any,
    right: Any,
    calib: StereoCalibration,
    out_ply: str | Path,
    min_disparity: int = -128,
    num_disparities: int = 256,
    block_size: int = 7,
) -> int:
    """Rectify a stereo pair using factory calibration, compute disparity, and save a PLY."""
    import cv2
    import numpy as np

    h, w = left.shape[:2]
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

    def to_u8(img):
        arr = np.asarray(img)
        if arr.dtype == np.uint8:
            return arr
        mx = max(float(arr.max()), 1.0)
        return (arr.astype(np.float32) * (255.0 / mx)).clip(0, 255).astype(np.uint8)

    rect_l = cv2.remap(to_u8(left), map_lx, map_ly, cv2.INTER_LINEAR)
    rect_r = cv2.remap(to_u8(right), map_rx, map_ry, cv2.INTER_LINEAR)

    matcher = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    # MetroX stereo cameras are mounted vertically (|Ty| > |Tx|), so stereoRectify
    # aligns epipolar lines vertically. Transpose for horizontal StereoSGBM matching.
    vertical_baseline = abs(float(t_vec[1, 0])) > abs(float(t_vec[0, 0]))
    if vertical_baseline:
        disp = matcher.compute(rect_l.T, rect_r.T).T.astype(np.float32) / 16.0
    else:
        disp = matcher.compute(rect_l, rect_r).astype(np.float32) / 16.0
    valid = np.abs(disp) > 1.0
    pts_3d = cv2.reprojectImageTo3D(disp, q_mat)
    return write_ply(out_ply, pts_3d[valid])


def extract_calib_from_pcapng(pcap_path: str | Path, out_dir: str | Path) -> dict[str, int]:
    """Extract all CMD_FILE_READ (0x0500) calibration files from a USBPcap .pcapng."""
    from .protocol import CMD_FILE_READ, CMD_FILE_READ_OK, HID_MAGIC

    data = Path(pcap_path).read_bytes()
    pos = 0
    pkts: list[tuple[int, bytes]] = []
    while pos + 12 <= len(data):
        btype, blen = struct.unpack_from("<II", data, pos)
        if blen < 12 or pos + blen > len(data):
            break
        if btype == 6:
            body = data[pos + 8 : pos + blen - 4]
            caplen = struct.unpack_from("<I", body, 12)[0]
            p = body[20 : 20 + caplen]
            if len(p) >= 27:
                hlen, _, _, _, info, _, _, ep, _, _ = struct.unpack_from("<HQIHBHHBBI", p, 0)
                if ep in (0x01, 0x85) and len(p) > hlen:
                    pkts.append((info, p[hlen:]))
        pos += blen

    os.makedirs(out_dir, exist_ok=True)
    extracted: dict[str, int] = {}
    i = 0
    while i < len(pkts):
        info, pl = pkts[i]
        if not (info & 1) and len(pl) >= 44:
            magic, cmd = struct.unpack_from("<IH", pl, 0)
            if magic == HID_MAGIC and cmd == CMD_FILE_READ:
                remote_path = pl[44:].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                if i + 1 < len(pkts) and (pkts[i + 1][0] & 1):
                    rpl = pkts[i + 1][1]
                    if len(rpl) >= 44 and struct.unpack_from("<IH", rpl, 0) == (HID_MAGIC, CMD_FILE_READ):
                        if rpl[6] == CMD_FILE_READ_OK:
                            flen = struct.unpack_from("<I", rpl, 40)[0]
                            buf = bytearray(rpl[44:])
                            j = i + 2
                            while len(buf) < flen and j < len(pkts) and (pkts[j][0] & 1):
                                buf.extend(pkts[j][1])
                                j += 1
                            out_name = os.path.basename(remote_path) or "file"
                            Path(out_dir, out_name).write_bytes(bytes(buf[:flen]))
                            extracted[remote_path] = flen
                            i = j
                            continue
        i += 1
    return extracted
