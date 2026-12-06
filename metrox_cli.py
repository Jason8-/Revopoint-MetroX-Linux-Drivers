#!/usr/bin/env python3
"""CLI for interacting with a Revopoint MetroX 3D scanner on Linux."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from metrox_linux.calibration import extract_calib_from_pcapng, parse_camparam_yaml, reconstruct_pointcloud
from metrox_linux.device import MetroXDevice, find_v4l2_devices, grab_stereo_y16


def cmd_info(_: argparse.Namespace) -> int:
    v4l = find_v4l2_devices()
    print("V4L2 devices:", v4l)
    with MetroXDevice() as dev:
        speed = dev.get_usb_speed()
        print("USB speed:", speed)
        imu = dev.imu_query("imu&get_IMUVersion")
        print("IMU raw reply:", imu[:64].hex())
    return 0


def cmd_dump_calib(args: argparse.Namespace) -> int:
    with MetroXDevice() as dev:
        res = dev.download_calibration(args.out)
    for remote, size in res.items():
        print(f"Downloaded {remote} -> {size} bytes")
    yaml_path = Path(args.out, "camparam.yaml")
    if yaml_path.exists():
        cal = parse_camparam_yaml(yaml_path.read_text(encoding="utf-8", errors="replace"))
        print(f"Device ID: {cal.device_id}, Calib Size: {cal.width}x{cal.height}, Date: {cal.last_time}")
    return 0


def cmd_reconstruct(args: argparse.Namespace) -> int:
    import numpy as np

    left = np.load(args.left)
    right = np.load(args.right)
    cal = parse_camparam_yaml(Path(args.calib).read_text(encoding="utf-8", errors="replace"))
    n = reconstruct_pointcloud(left, right, cal, args.out)
    print(f"Wrote {n} 3D points to {args.out}")
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    import numpy as np

    v4l = find_v4l2_devices()
    if not v4l["depth"]:
        raise SystemExit("No MetroX DepthCam /dev/video* node found. Is the scanner plugged into USB 3.0?")
    depth_dev = v4l["depth"][0]
    os.makedirs(args.out, exist_ok=True)

    with MetroXDevice() as dev:
        dev.send_uvc_xu_init()
        if args.mode == "full-field":
            dev.configure_full_field(width=args.width, height=args.height, exposure_us=args.exposure, gain=args.gain)
        else:
            dev.configure_laser(width=args.width, height=args.height, exposure_us=args.exposure, gain=args.gain)

        frames = grab_stereo_y16(depth_dev, width=args.width, height=args.height * 2, count=args.frames)
        for idx, (depth_u16, ir_left, ir_right) in enumerate(frames):
            np.save(Path(args.out, f"frame_{idx:03d}_depth.npy"), depth_u16)
            np.save(Path(args.out, f"frame_{idx:03d}_left.npy"), ir_left)
            np.save(Path(args.out, f"frame_{idx:03d}_right.npy"), ir_right)
            print(
                f"Saved frame {idx}: depth={depth_u16.shape} {depth_u16.dtype}, "
                f"left={ir_left.shape} {ir_left.dtype}, right={ir_right.shape} {ir_right.dtype}"
            )
    return 0


def cmd_pcap_calib(args: argparse.Namespace) -> int:
    res = extract_calib_from_pcapng(args.pcap, args.out)
    for remote, size in res.items():
        print(f"Extracted {remote} -> {size} bytes")
    yaml_path = Path(args.out, "camparam.yaml")
    if yaml_path.exists():
        cal = parse_camparam_yaml(yaml_path.read_text(encoding="utf-8", errors="replace"))
        print(f"Device ID: {cal.device_id}, Calib Size: {cal.width}x{cal.height}, Date: {cal.last_time}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Revopoint MetroX Linux userspace driver CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show V4L2 nodes, USB speed, and IMU status").set_defaults(func=cmd_info)

    dc = sub.add_parser("dump-calib", help="Download calibration files from the scanner")
    dc.add_argument("-o", "--out", default="calib", help="Output directory")
    dc.set_defaults(func=cmd_dump_calib)

    cap = sub.add_parser("capture", help="Configure scan mode and capture raw stereo Y16 frames")
    cap.add_argument("--mode", choices=["full-field", "laser"], default="full-field")
    cap.add_argument("--width", type=int, default=800)
    cap.add_argument("--height", type=int, default=600)
    cap.add_argument("--exposure", type=int, default=7000)
    cap.add_argument("--gain", type=int, default=3)
    cap.add_argument("--frames", type=int, default=3)
    cap.add_argument("-o", "--out", default="out_frames")
    cap.set_defaults(func=cmd_capture)

    pc = sub.add_parser("pcap-calib", help="Extract calibration files from a USBPcap .pcapng")
    pc.add_argument("pcap", help="Path to .pcapng file")
    pc.add_argument("-o", "--out", default="extracted_calib")
    pc.set_defaults(func=cmd_pcap_calib)

    rc = sub.add_parser("reconstruct", help="Reconstruct a .ply point cloud from stereo .npy frames")
    rc.add_argument("left", help="Path to left .npy frame")
    rc.add_argument("right", help="Path to right .npy frame")
    rc.add_argument("--calib", default="calib/camparam.yaml", help="Path to camparam.yaml")
    rc.add_argument("-o", "--out", default="cloud.ply", help="Output .ply path")
    rc.set_defaults(func=cmd_reconstruct)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
