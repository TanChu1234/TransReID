#!/usr/bin/env python3
"""
Realtime single-camera intrinsic/extrinsic tuner.

Examples:
  python tune_camera_calibration.py --use_db --camera 10.29.98.108
  python tune_camera_calibration.py --use_db --camera "Camera_12"
  python tune_camera_calibration.py --rtsp "rtsp://user:pass@ip:554/..." --camera_id 10.29.98.108

Keys:
  q / ESC  quit
  s        save current calibration
  r        reset sliders to values loaded from yaml
  p        pause/resume detection
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import yaml


ROOT_DIR = Path(__file__).resolve().parent
IMAGE2MAP_DIR = ROOT_DIR / "image2map"
if str(IMAGE2MAP_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE2MAP_DIR))

from camera_calibration import CameraCalibration  # noqa: E402
from map import Map  # noqa: E402
from mct.core.stream import ThreadedStream  # noqa: E402


CONTROL_WINDOW = "Calibration Controls"
CAMERA_WINDOW = "Camera Tracking"
MAP_WINDOW = "Live Map Projection"
VALUE_WINDOW = "Calibration Values"

DIST_NAMES = [
    "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6",
    "s1", "s2", "s3", "s4", "tauX", "tauY",
]


@dataclass
class CalibrationState:
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: List[float]
    rvec: np.ndarray
    tvec: np.ndarray
    origin_px: Tuple[int, int]
    z_world: float


@dataclass
class SliderSpec:
    key: str
    name: str
    center: int
    scale: float


@dataclass
class Track:
    track_id: int
    box: Tuple[int, int, int, int]
    conf: float
    miss_count: int = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.35, max_miss: int = 10):
        self.iou_threshold = iou_threshold
        self.max_miss = max_miss
        self.next_id = 1
        self.tracks: List[Track] = []

    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = area_a + area_b - inter
        return inter / denom if denom > 0 else 0.0

    def update(self, detections: List[Tuple[Tuple[int, int, int, int], float]]) -> List[Track]:
        matches: List[Tuple[float, int, int]] = []
        for ti, track in enumerate(self.tracks):
            for di, (box, _) in enumerate(detections):
                score = self._iou(track.box, box)
                if score >= self.iou_threshold:
                    matches.append((score, ti, di))

        matches.sort(reverse=True, key=lambda item: item[0])
        matched_tracks = set()
        matched_detections = set()

        for _, ti, di in matches:
            if ti in matched_tracks or di in matched_detections:
                continue
            box, conf = detections[di]
            self.tracks[ti].box = box
            self.tracks[ti].conf = conf
            self.tracks[ti].miss_count = 0
            matched_tracks.add(ti)
            matched_detections.add(di)

        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.miss_count += 1

        for di, (box, conf) in enumerate(detections):
            if di in matched_detections:
                continue
            self.tracks.append(Track(self.next_id, box, conf))
            self.next_id += 1

        self.tracks = [track for track in self.tracks if track.miss_count <= self.max_miss]
        return self.active_tracks

    @property
    def active_tracks(self) -> List[Track]:
        return [track for track in self.tracks if track.miss_count == 0]


def normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def flatten_dist_coeffs(value: object) -> List[float]:
    arr = np.array(value if value is not None else [], dtype=np.float64).reshape(-1)
    return [float(x) for x in arr.tolist()]


def load_intrinsic(path: Path) -> Tuple[Dict, CalibrationState]:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    data = raw.get("CameraInt")
    if not data:
        raise ValueError(f"{path} does not contain CameraInt")

    dist = flatten_dist_coeffs(data.get("dist_coeffs", []))
    return raw, CalibrationState(
        fx=float(data["fx"]),
        fy=float(data["fy"]),
        cx=float(data["cx"]),
        cy=float(data["cy"]),
        dist_coeffs=dist,
        rvec=np.zeros((3, 1), dtype=np.float32),
        tvec=np.zeros((3, 1), dtype=np.float32),
        origin_px=(0, 0),
        z_world=-850.0,
    )


def load_extrinsic(path: Path, state: CalibrationState) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    data = raw.get("CameraExt")
    if not data:
        raise ValueError(f"{path} does not contain CameraExt")

    state.rvec = np.array(data["rvec"], dtype=np.float32).reshape(3, 1)
    state.tvec = np.array(data["tvec"], dtype=np.float32).reshape(3, 1)
    origin = data.get("origin_px", [0, 0])
    state.origin_px = (int(round(float(origin[0]))), int(round(float(origin[1]))))
    return raw


def apply_calibration(mapper: Map, camera_id: str, state: CalibrationState) -> None:
    calib = mapper.cameras.get(camera_id)
    if calib is None:
        calib = CameraCalibration()
        mapper.cameras[camera_id] = calib

    calib.mtx = np.array([
        [state.fx, 0.0, state.cx],
        [0.0, state.fy, state.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    calib.dist = np.array(state.dist_coeffs, dtype=np.float32).reshape(1, -1)
    calib.rvec = state.rvec.astype(np.float32).reshape(3, 1)
    calib.tvec = state.tvec.astype(np.float32).reshape(3, 1)
    mapper.camera_origins[camera_id] = (
        int(round(state.origin_px[0])),
        int(round(state.origin_px[1])),
    )


def clone_state(state: CalibrationState) -> CalibrationState:
    return CalibrationState(
        fx=state.fx,
        fy=state.fy,
        cx=state.cx,
        cy=state.cy,
        dist_coeffs=list(state.dist_coeffs),
        rvec=state.rvec.copy(),
        tvec=state.tvec.copy(),
        origin_px=tuple(state.origin_px),
        z_world=state.z_world,
    )


def fmt_base(value: float, precision: int = 1) -> str:
    text = f"{float(value):.{precision}f}"
    return text.rstrip("0").rstrip(".")


def make_slider_specs(base: CalibrationState, dist_count: int) -> List[SliderSpec]:
    specs = [
        SliderSpec("fx", f"d_fx base {fmt_base(base.fx)}", 2000, 1.0),
        SliderSpec("fy", f"d_fy base {fmt_base(base.fy)}", 2000, 1.0),
        SliderSpec("cx", f"d_cx base {fmt_base(base.cx)}", 2000, 1.0),
        SliderSpec("cy", f"d_cy base {fmt_base(base.cy)}", 2000, 1.0),
    ]

    for idx, dist_name in enumerate(DIST_NAMES[:dist_count]):
        base_value = base.dist_coeffs[idx] if idx < len(base.dist_coeffs) else 0.0
        specs.append(
            SliderSpec(
                f"dist_{idx}",
                f"d_{dist_name} base {fmt_base(base_value, 4)}",
                3000,
                0.001,
            )
        )

    specs.extend([
        SliderSpec("rx", f"d_rx base {fmt_base(base.rvec[0, 0], 4)}", 3000, 0.001),
        SliderSpec("ry", f"d_ry base {fmt_base(base.rvec[1, 0], 4)}", 3000, 0.001),
        SliderSpec("rz", f"d_rz base {fmt_base(base.rvec[2, 0], 4)}", 3000, 0.001),
        SliderSpec("tx", f"d_tx base {fmt_base(base.tvec[0, 0])}", 5000, 1.0),
        SliderSpec("ty", f"d_ty base {fmt_base(base.tvec[1, 0])}", 5000, 1.0),
        SliderSpec("tz", f"d_tz base {fmt_base(base.tvec[2, 0])}", 5000, 1.0),
        SliderSpec("ox", f"d_origin_x base {base.origin_px[0]}", 3000, 1.0),
        SliderSpec("oy", f"d_origin_y base {base.origin_px[1]}", 3000, 1.0),
        SliderSpec("z", f"d_z_world base {fmt_base(base.z_world)}", 3000, 1.0),
    ])
    return specs


def create_control_window(specs: Iterable[SliderSpec]) -> None:
    cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROL_WINDOW, 420, 760)
    for spec in specs:
        cv2.createTrackbar(spec.name, CONTROL_WINDOW, spec.center, spec.center * 2, lambda _: None)


def reset_sliders(specs: Iterable[SliderSpec]) -> None:
    for spec in specs:
        cv2.setTrackbarPos(spec.name, CONTROL_WINDOW, spec.center)


def state_from_sliders(base: CalibrationState, specs: Iterable[SliderSpec]) -> CalibrationState:
    state = clone_state(base)
    dist = list(state.dist_coeffs)
    for spec in specs:
        delta = (cv2.getTrackbarPos(spec.name, CONTROL_WINDOW) - spec.center) * spec.scale

        if spec.key == "fx":
            state.fx = max(1.0, base.fx + delta)
        elif spec.key == "fy":
            state.fy = max(1.0, base.fy + delta)
        elif spec.key == "cx":
            state.cx = base.cx + delta
        elif spec.key == "cy":
            state.cy = base.cy + delta
        elif spec.key.startswith("dist_"):
            idx = int(spec.key.split("_", 1)[1])
            while len(dist) <= idx:
                dist.append(0.0)
            dist[idx] = base.dist_coeffs[idx] + delta if idx < len(base.dist_coeffs) else delta
        elif spec.key == "rx":
            state.rvec[0, 0] = float(base.rvec[0, 0] + delta)
        elif spec.key == "ry":
            state.rvec[1, 0] = float(base.rvec[1, 0] + delta)
        elif spec.key == "rz":
            state.rvec[2, 0] = float(base.rvec[2, 0] + delta)
        elif spec.key == "tx":
            state.tvec[0, 0] = float(base.tvec[0, 0] + delta)
        elif spec.key == "ty":
            state.tvec[1, 0] = float(base.tvec[1, 0] + delta)
        elif spec.key == "tz":
            state.tvec[2, 0] = float(base.tvec[2, 0] + delta)
        elif spec.key == "ox":
            state.origin_px = (int(round(base.origin_px[0] + delta)), state.origin_px[1])
        elif spec.key == "oy":
            state.origin_px = (state.origin_px[0], int(round(base.origin_px[1] + delta)))
        elif spec.key == "z":
            state.z_world = base.z_world + delta

    state.dist_coeffs = dist
    return state


def camera_point_from_box(box: Tuple[int, int, int, int], point_mode: str) -> Tuple[int, int]:
    x1, y1, x2, y2 = box
    if point_mode == "bottom":
        return (x1 + x2) // 2, y2
    return (x1 + x2) // 2, (y1 + y2) // 2


def resize_to_width(image: np.ndarray, target_w: int) -> np.ndarray:
    if target_w <= 0:
        return image
    h, w = image.shape[:2]
    if w == target_w:
        return image
    target_h = max(1, int(round(h * target_w / w)))
    interp = cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR
    return cv2.resize(image, (target_w, target_h), interpolation=interp)


def project_tracks(
    mapper: Map,
    camera_id: str,
    tracks: List[Track],
    point_mode: str,
    z_world: float,
) -> Tuple[List[Dict], Dict[int, Tuple[int, int]]]:
    points = []
    image_points: Dict[int, Tuple[int, int]] = {}
    for track in tracks:
        u, v = camera_point_from_box(track.box, point_mode)
        image_points[track.track_id] = (u, v)
        points.append({
            "id": track.track_id,
            "u": u,
            "v": v,
            "face_name": "Unknown",
        })

    mapper.projected = []
    if points:
        mapper.image_to_map({camera_id: points}, z_world=z_world)
    merged = mapper.merge_points(distance_mm=130, reference_camera=camera_id)
    map_points = {int(p["point_id"]): tuple(p["map_px"]) for p in merged}
    return merged, map_points


def draw_camera_frame(
    frame: np.ndarray,
    tracks: List[Track],
    map_points: Dict[int, Tuple[int, int]],
    point_mode: str,
    paused: bool,
) -> np.ndarray:
    out = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = track.box
        color = (0, 220, 120)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        u, v = camera_point_from_box(track.box, point_mode)
        cv2.circle(out, (u, v), 4, (0, 180, 255), -1, cv2.LINE_AA)

        suffix = ""
        if track.track_id in map_points:
            mu, mv = map_points[track.track_id]
            suffix = f" -> map({mu},{mv})"
        label = f"ID {track.track_id} {track.conf:.2f}{suffix}"
        cv2.putText(out, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    bar_h = 30
    cv2.rectangle(out, (0, 0), (out.shape[1], bar_h), (20, 20, 20), -1)
    status = "PAUSED" if paused else "LIVE"
    cv2.putText(out, f"{status} | point={point_mode} | tracks={len(tracks)}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_map(
    mapper: Map,
    merged_points: List[Dict],
    camera_id: str,
    state: CalibrationState,
    target_w: int,
) -> np.ndarray:
    mapper._load_map()
    orig = mapper.map_img_original.copy()
    roi_status = mapper.find_points_in_roi(merged_points)

    for roi in mapper.rois:
        occupied = roi_status.get(roi["id"], False)
        color = (0, 190, 0) if occupied else (50, 50, 210)
        cv2.polylines(orig, [roi["contour"]], True, color, 2, cv2.LINE_AA)

    ox, oy = state.origin_px
    cv2.drawMarker(orig, (ox, oy), (255, 0, 255), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
    cv2.putText(orig, camera_id, (ox + 10, oy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2, cv2.LINE_AA)

    for point in merged_points:
        u, v = point["map_px"]
        pid = point["point_id"]
        cv2.circle(orig, (u, v), 8, (0, 180, 255), -1, cv2.LINE_AA)
        cv2.circle(orig, (u, v), 10, (0, 70, 160), 2, cv2.LINE_AA)
        cv2.putText(orig, f"#{pid}", (u + 12, v + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2, cv2.LINE_AA)

    out = resize_to_width(orig, target_w)

    overlay_lines = [
        f"cam={camera_id} tracks={len(merged_points)} z={state.z_world:.0f} origin=({state.origin_px[0]},{state.origin_px[1]})",
        (
            f"fx={state.fx:.1f} fy={state.fy:.1f} cx={state.cx:.1f} cy={state.cy:.1f} | "
            f"r=({state.rvec[0,0]:.3f},{state.rvec[1,0]:.3f},{state.rvec[2,0]:.3f})"
        ),
        f"t=({state.tvec[0,0]:.0f},{state.tvec[1,0]:.0f},{state.tvec[2,0]:.0f})",
    ]
    line_h = 24
    cv2.rectangle(out, (0, 0), (out.shape[1], line_h * len(overlay_lines) + 8), (18, 18, 18), -1)
    for idx, text in enumerate(overlay_lines):
        cv2.putText(out, text, (8, 22 + idx * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def calibration_lines(state: CalibrationState, prefix: str = "") -> List[str]:
    lines = [
        f"{prefix}fx={state.fx:.6f}",
        f"{prefix}fy={state.fy:.6f}",
        f"{prefix}cx={state.cx:.6f}",
        f"{prefix}cy={state.cy:.6f}",
        (
            f"{prefix}rvec=["
            f"{state.rvec[0,0]:.9f}, {state.rvec[1,0]:.9f}, {state.rvec[2,0]:.9f}]"
        ),
        (
            f"{prefix}tvec=["
            f"{state.tvec[0,0]:.6f}, {state.tvec[1,0]:.6f}, {state.tvec[2,0]:.6f}]"
        ),
        f"{prefix}origin_px=[{state.origin_px[0]}, {state.origin_px[1]}]",
        f"{prefix}z_world={state.z_world:.3f}",
    ]
    for idx, value in enumerate(state.dist_coeffs):
        name = DIST_NAMES[idx] if idx < len(DIST_NAMES) else f"d{idx}"
        lines.append(f"{prefix}{name}={value:.9f}")
    return lines


def render_value_panel(
    base: CalibrationState,
    state: CalibrationState,
    camera_id: str,
    intrinsic_path: Path,
    extrinsic_path: Path,
) -> np.ndarray:
    width, height = 700, 680
    image = np.full((height, width, 3), (28, 28, 28), dtype=np.uint8)
    header_color = (240, 240, 240)
    base_color = (180, 210, 255)
    current_color = (120, 245, 170)
    hint_color = (170, 170, 170)

    y = 28
    cv2.putText(image, f"Camera: {camera_id}", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, header_color, 1, cv2.LINE_AA)
    y += 24
    cv2.putText(image, f"Intrinsic: {intrinsic_path}", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, hint_color, 1, cv2.LINE_AA)
    y += 20
    cv2.putText(image, f"Extrinsic: {extrinsic_path}", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, hint_color, 1, cv2.LINE_AA)
    y += 34

    cv2.putText(image, "YAML base", (12, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, base_color, 1, cv2.LINE_AA)
    cv2.putText(image, "Current used value", (350, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, current_color, 1, cv2.LINE_AA)
    y += 24

    base_lines = calibration_lines(base)
    current_lines = calibration_lines(state)
    for base_line, current_line in zip(base_lines, current_lines):
        if y > height - 38:
            break
        cv2.putText(image, base_line, (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, base_color, 1, cv2.LINE_AA)
        cv2.putText(image, current_line, (350, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, current_color, 1, cv2.LINE_AA)
        y += 21

    cv2.putText(image, "Slider values are deltas from YAML base. Press s to save, r to reset.",
                (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hint_color, 1, cv2.LINE_AA)
    return image


def load_db_cameras(args: argparse.Namespace) -> Tuple[List[Dict], Optional[Dict]]:
    if args.db_host:
        os.environ["DB_HOST"] = args.db_host
    if args.db_port:
        os.environ["DB_PORT"] = str(args.db_port)
    if args.db_name:
        os.environ["DB_NAME"] = args.db_name

    from database.db_config import generate_active_cameras_list, load_all_config

    config = load_all_config()
    return generate_active_cameras_list(config["cameras"]), config


def print_camera_list(cameras: List[Dict]) -> None:
    print("\nAvailable cameras")
    print("-" * 78)
    print(f"{'#':<4} {'name':<28} {'id/ip':<18} {'floor':<8} url")
    print("-" * 78)
    for idx, cam in enumerate(cameras, 1):
        print(f"{idx:<4} {cam.get('name',''):<28} {cam.get('id',''):<18} {cam.get('floor',''):<8} {cam.get('url','')}")
    print("-" * 78)


def select_camera(cameras: List[Dict], spec: Optional[str]) -> Dict:
    if not cameras:
        raise SystemExit("No cameras found.")
    if not spec:
        if len(cameras) == 1:
            return cameras[0]
        raise SystemExit("Multiple cameras found. Use --camera or --list_cameras.")

    needle = normalize_name(spec)
    exact = []
    partial = []
    for cam in cameras:
        fields = [cam.get("id"), cam.get("ip"), cam.get("name"), cam.get("camera_id")]
        normalized = [normalize_name(value) for value in fields if value]
        if needle in normalized:
            exact.append(cam)
        elif any(needle and (needle in value or value in needle) for value in normalized):
            partial.append(cam)

    matches = exact or partial
    if not matches:
        raise SystemExit(f"No camera matched --camera {spec!r}. Use --list_cameras.")
    if len(matches) > 1:
        print_camera_list(matches)
        raise SystemExit(f"--camera {spec!r} matched more than one camera. Use a more specific name/IP.")
    return matches[0]


def calibration_candidates(cam: Dict, explicit_calib_id: Optional[str]) -> List[str]:
    raw = [
        explicit_calib_id,
        cam.get("calib_id"),
        cam.get("map_id"),
        cam.get("id"),
        cam.get("ip"),
        cam.get("camera_id"),
        cam.get("name"),
    ]
    result = []
    seen = set()
    for value in raw:
        if not value:
            continue
        for candidate in (str(value), normalize_name(value)):
            if candidate and candidate.lower() not in seen:
                seen.add(candidate.lower())
                result.append(candidate)
    return result


def resolve_calibration_paths(args: argparse.Namespace, cam: Dict) -> Tuple[Path, Path, str]:
    if args.intrinsic and args.extrinsic:
        intrinsic = Path(args.intrinsic)
        extrinsic = Path(args.extrinsic)
        return intrinsic, extrinsic, intrinsic.parent.name

    calib_root = Path(args.calib_root or (Path(args.map_image).parent / "calib"))
    if not calib_root.is_absolute():
        calib_root = ROOT_DIR / calib_root

    if not calib_root.exists():
        raise SystemExit(f"Calibration root does not exist: {calib_root}")

    folders = [p for p in calib_root.iterdir() if p.is_dir()]
    exact = {p.name.lower(): p for p in folders}
    normalized = {normalize_name(p.name): p for p in folders}

    for candidate in calibration_candidates(cam, args.calib_id):
        folder = exact.get(candidate.lower()) or normalized.get(normalize_name(candidate))
        if folder:
            return folder / "intrinsic.yaml", folder / "extrinsic.yaml", folder.name

    fallback_name = args.calib_id or cam.get("id") or cam.get("ip") or cam.get("name")
    folder = calib_root / str(fallback_name)
    return folder / "intrinsic.yaml", folder / "extrinsic.yaml", folder.name


def load_rois(mapper: Map, args: argparse.Namespace, db_config: Optional[Dict]) -> None:
    if args.no_rois:
        return

    roi_yaml = Path(args.roi_yaml) if args.roi_yaml else Path(args.map_image).with_name("rois.yaml")
    if roi_yaml.exists():
        mapper.load_rois_from_yaml(str(roi_yaml))
        return

    if db_config is None:
        return

    rois = []
    for floor in db_config.get("floors", {}).values():
        rois.extend(getattr(floor, "rois", []) or [])

    if rois:
        mapper.load_rois_from_list(rois)


def prepare_save_paths(
    intrinsic_path: Path,
    extrinsic_path: Path,
    args: argparse.Namespace,
    calib_folder_name: str,
) -> Tuple[Path, Path]:
    if args.save_in_place:
        return intrinsic_path, extrinsic_path

    if args.save_dir:
        out_dir = Path(args.save_dir)
    else:
        out_dir = intrinsic_path.parent.parent / f"{calib_folder_name}_tuned"

    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    return out_dir / "intrinsic.yaml", out_dir / "extrinsic.yaml"


def save_calibration(
    state: CalibrationState,
    intrinsic_path: Path,
    extrinsic_path: Path,
    args: argparse.Namespace,
    calib_folder_name: str,
) -> None:
    out_intrinsic, out_extrinsic = prepare_save_paths(intrinsic_path, extrinsic_path, args, calib_folder_name)
    out_intrinsic.parent.mkdir(parents=True, exist_ok=True)

    if args.save_in_place:
        for path in (intrinsic_path, extrinsic_path):
            backup = path.with_suffix(path.suffix + ".bak")
            if path.exists() and not backup.exists():
                shutil.copy2(path, backup)

    intrinsic_data = {
        "CameraInt": {
            "fx": float(state.fx),
            "fy": float(state.fy),
            "cx": float(state.cx),
            "cy": float(state.cy),
            "dist_coeffs": [float(x) for x in state.dist_coeffs],
        }
    }
    extrinsic_data = {
        "CameraExt": {
            "rvec": [float(x) for x in state.rvec.reshape(-1).tolist()],
            "tvec": [float(x) for x in state.tvec.reshape(-1).tolist()],
            "origin_px": [int(state.origin_px[0]), int(state.origin_px[1])],
        }
    }

    with out_intrinsic.open("w", encoding="utf-8") as f:
        yaml.safe_dump(intrinsic_data, f, sort_keys=False, default_flow_style=False)
    with out_extrinsic.open("w", encoding="utf-8") as f:
        yaml.safe_dump(extrinsic_data, f, sort_keys=False, default_flow_style=False)

    print(f"Saved intrinsic: {out_intrinsic}")
    print(f"Saved extrinsic: {out_extrinsic}")


def load_yolo(weights: str, device: Optional[str]):
    from ultralytics import YOLO

    model = YOLO(weights)
    if device:
        model.to(device)
    else:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        model.to(device)
    return model, device


def run_yolo(model, frame: np.ndarray, args: argparse.Namespace, device: str) -> List[Tuple[Tuple[int, int, int, int], float]]:
    results = model.predict(
        frame,
        classes=[args.person_class],
        conf=args.conf,
        iou=args.yolo_iou,
        verbose=False,
        device=device,
    )[0]

    if results.boxes is None or len(results.boxes) == 0:
        return []

    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    detections = []
    h, w = frame.shape[:2]
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 > x1 and y2 > y1:
            detections.append(((x1, y1, x2, y2), float(conf)))
    return detections


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune one camera calibration in realtime with tracking and map projection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--use_db", action="store_true", help="Load RTSP URL from database.")
    parser.add_argument("--list_cameras", action="store_true", help="List DB cameras and exit.")
    parser.add_argument("--camera", type=str, default=None, help="Camera name/IP/id when using --use_db.")
    parser.add_argument("--rtsp", type=str, default=None, help="Direct RTSP/video source.")
    parser.add_argument("--camera_id", type=str, default=None, help="Camera id used for map projection in direct RTSP mode.")
    parser.add_argument("--calib_id", type=str, default=None, help="Calibration folder name under image2map/calib.")
    parser.add_argument("--intrinsic", type=str, default=None, help="Path to intrinsic.yaml.")
    parser.add_argument("--extrinsic", type=str, default=None, help="Path to extrinsic.yaml.")
    parser.add_argument("--calib_root", type=str, default=None, help="Calibration root. Default: image2map/calib.")

    parser.add_argument("--map_image", type=str, default="image2map/Layout.jpg")
    parser.add_argument("--roi_yaml", type=str, default=None)
    parser.add_argument("--no_rois", action="store_true")
    parser.add_argument("--mm_per_pixel_x", type=float, default=14.44)
    parser.add_argument("--mm_per_pixel_y", type=float, default=14.44)
    parser.add_argument("--camera_width", type=int, default=1280,
                        help="Displayed camera window width. Use 0 for original frame size.")
    parser.add_argument("--map_width", type=int, default=1600,
                        help="Displayed map window width. Use 0 for original map size.")

    parser.add_argument("--weights", type=str, default="yolo26s_person_train16_v3.pt")
    parser.add_argument("--person_class", type=int, default=3)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or leave empty for auto.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--yolo_iou", type=float, default=0.5)
    parser.add_argument("--process_fps", type=float, default=8.0)
    parser.add_argument("--track_iou", type=float, default=0.35)
    parser.add_argument("--max_miss", type=int, default=10)
    parser.add_argument("--point", choices=["center", "bottom"], default="center",
                        help="Image point projected to map. center matches current MCT logic.")
    parser.add_argument("--z_world", type=float, default=-850.0)
    parser.add_argument("--dist_count", type=int, choices=[0, 4, 5, 8, 12, 14], default=8,
                        help="Number of distortion coeffs exposed as sliders.")

    parser.add_argument("--save_dir", type=str, default=None, help="Output folder for tuned yaml files.")
    parser.add_argument("--save_in_place", action="store_true", help="Overwrite source yaml files when pressing s.")
    parser.add_argument("--db_host", type=str, default=None)
    parser.add_argument("--db_port", type=int, default=None)
    parser.add_argument("--db_name", type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    db_config = None
    if args.use_db or args.list_cameras:
        cameras, db_config = load_db_cameras(args)
        if args.list_cameras:
            print_camera_list(cameras)
            return
        cam = select_camera(cameras, args.camera)
    else:
        if not args.rtsp:
            raise SystemExit("Use --rtsp for direct mode, or --use_db --camera ...")
        cam_id = args.camera_id or args.calib_id or "camera"
        cam = {"id": cam_id, "ip": cam_id, "name": cam_id, "url": args.rtsp, "floor": 1}

    if args.rtsp:
        cam["url"] = args.rtsp

    camera_id = str(args.camera_id or cam.get("id") or cam.get("ip") or cam.get("name"))
    intrinsic_path, extrinsic_path, calib_folder_name = resolve_calibration_paths(args, cam)
    if not intrinsic_path.exists() or not extrinsic_path.exists():
        raise SystemExit(
            "Calibration files not found:\n"
            f"  intrinsic: {intrinsic_path}\n"
            f"  extrinsic: {extrinsic_path}\n"
            "Use --calib_id, --intrinsic/--extrinsic, or create the calibration folder."
        )

    print(f"Camera: {cam.get('name', camera_id)} ({camera_id})")
    print(f"Stream: {cam.get('url')}")
    print(f"Intrinsic: {intrinsic_path}")
    print(f"Extrinsic: {extrinsic_path}")

    _, base_state = load_intrinsic(intrinsic_path)
    load_extrinsic(extrinsic_path, base_state)
    base_state.z_world = args.z_world

    min_dist_len = max(len(base_state.dist_coeffs), args.dist_count)
    while len(base_state.dist_coeffs) < min_dist_len:
        base_state.dist_coeffs.append(0.0)

    print("\nLoaded calibration baseline from yaml:")
    for line in calibration_lines(base_state, prefix="  "):
        print(line)

    map_image = Path(args.map_image)
    if not map_image.is_absolute():
        map_image = ROOT_DIR / map_image
    mapper = Map(str(map_image), args.mm_per_pixel_x, args.mm_per_pixel_y)
    mapper._load_map()
    load_rois(mapper, args, db_config)
    apply_calibration(mapper, camera_id, base_state)

    model, device = load_yolo(args.weights, args.device)
    stream = ThreadedStream(cam["url"])
    tracker = IoUTracker(args.track_iou, args.max_miss)

    cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(MAP_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(VALUE_WINDOW, cv2.WINDOW_NORMAL)
    if args.camera_width > 0:
        cv2.resizeWindow(CAMERA_WINDOW, args.camera_width, int(args.camera_width * 9 / 16))
    if args.map_width > 0:
        mapper._load_map()
        mh, mw = mapper.map_img_original.shape[:2]
        cv2.resizeWindow(MAP_WINDOW, args.map_width, max(1, int(args.map_width * mh / mw)))
    cv2.resizeWindow(VALUE_WINDOW, 700, 680)
    specs = make_slider_specs(base_state, args.dist_count)
    create_control_window(specs)

    latest_tracks: List[Track] = []
    latest_frame: Optional[np.ndarray] = None
    next_process_time = 0.0
    paused = False

    print("\nRunning. Adjust sliders in 'Calibration Controls'. Press s to save, r reset, p pause, q quit.")
    try:
        while True:
            ok, frame = stream.read()
            if ok and frame is not None:
                latest_frame = frame.copy()

            state = state_from_sliders(base_state, specs)
            apply_calibration(mapper, camera_id, state)
            cv2.imshow(
                VALUE_WINDOW,
                render_value_panel(base_state, state, camera_id, intrinsic_path, extrinsic_path),
            )

            if latest_frame is None:
                placeholder = np.full((720, 1280, 3), 25, dtype=np.uint8)
                cv2.putText(placeholder, "Waiting for stream...", (135, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (210, 210, 210), 2, cv2.LINE_AA)
                placeholder = resize_to_width(placeholder, args.camera_width)
                cv2.imshow(CAMERA_WINDOW, placeholder)
                map_view = render_map(mapper, [], camera_id, state, args.map_width)
                cv2.imshow(MAP_WINDOW, map_view)
            else:
                now = time.time()
                if not paused and now >= next_process_time:
                    detections = run_yolo(model, latest_frame, args, device)
                    latest_tracks = tracker.update(detections)
                    interval = 1.0 / args.process_fps if args.process_fps > 0 else 0.0
                    next_process_time = now + interval

                merged_points, map_points = project_tracks(
                    mapper, camera_id, latest_tracks, args.point, state.z_world
                )
                cam_view = draw_camera_frame(latest_frame, latest_tracks, map_points, args.point, paused)
                cam_view = resize_to_width(cam_view, args.camera_width)
                map_view = render_map(mapper, merged_points, camera_id, state, args.map_width)
                cv2.resizeWindow(CAMERA_WINDOW, cam_view.shape[1], cam_view.shape[0])
                cv2.resizeWindow(MAP_WINDOW, map_view.shape[1], map_view.shape[0])
                cv2.imshow(CAMERA_WINDOW, cam_view)
                cv2.imshow(MAP_WINDOW, map_view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                save_calibration(state, intrinsic_path, extrinsic_path, args, calib_folder_name)
            elif key in (ord("r"), ord("R")):
                reset_sliders(specs)
                print("Sliders reset to yaml baseline.")
            elif key in (ord("p"), ord("P")):
                paused = not paused
                print("Paused." if paused else "Resumed.")

    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
