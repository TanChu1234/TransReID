#!/usr/bin/env python3
"""
MCT Visual Monitor

Chạy giống demo_mct.py nhưng không gửi tọa độ WebSocket/API.
Mỗi camera hiển thị trong một cửa sổ riêng (tỉ lệ gốc của RTSP).
Bản đồ mặt bằng hiển thị vị trí người theo thời gian thực.

Usage:
    # Xem danh sách camera trong DB rồi thoát:
    python view_mct.py --use_db --list_cameras

    # Chạy 4 camera cụ thể:
    python view_mct.py --use_db --cameras "Camera_12,Camera_13,Camera_15,Camera_17"

    # Toàn bộ camera:
    python view_mct.py --use_db
"""
import os
import sys
import time
import queue
import threading
import argparse

# expandable_segments không hỗ trợ trên Windows — dùng max_split_size thay thế
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

# ── Adaptive z_world: kết hợp diện tích AND aspect ratio ────────────────────
# Cần CẢ HAI thỏa mãn để phân loại cao hơn → tránh nhầm đầu gần / thân xa.
#
#  FULL  : area ≥ MCT_AREA_FULL  AND  aspect ≥ MCT_ASPECT_FULL   → toàn thân
#  UPPER : area ≥ MCT_AREA_UPPER AND  aspect ≥ MCT_ASPECT_UPPER  → nửa trên
#  HEAD  : còn lại                                                → chỉ thấy đầu
#
# Tag trên ảnh: [area|aspect/F|U|H]  vd: [28000|1.3/F]
# Tune: tăng AREA_FULL/ASPECT_FULL nếu HEAD bị nhận nhầm là FULL, và ngược lại.
_Z_FULL        = float(os.getenv("MCT_Z_FULL",         "-629"))
_Z_UPPER       = float(os.getenv("MCT_Z_UPPER",        "-866"))
_Z_MID         = float(os.getenv("MCT_Z_MID",          "-1002"))
_Z_HEAD        = float(os.getenv("MCT_Z_HEAD",        "-1042"))
# 3 area thresholds tạo 4 vùng: xs(≤T1) / sm(T1–T2) / md(T2–T3) / lg(>T3)
_AREA_T1    = float(os.getenv("MCT_AREA_T1",    "4800"))   # px²
_AREA_T2    = float(os.getenv("MCT_AREA_T2",   "10000"))   # px²
_AREA_T3    = float(os.getenv("MCT_AREA_T3",   "20000"))   # px²
# 2 aspect thresholds tạo 3 vùng: low(≤T1) / mid(T1–T2) / high(>T2)
_ASPECT_T1  = float(os.getenv("MCT_ASPECT_T1",   "1.0"))   # h/w
_ASPECT_T2  = float(os.getenv("MCT_ASPECT_T2",   "1.85"))  # h/w
#
# Lưới phân loại [area_tier 0-3][aspect_tier 0-2]:
#              asp≤T1    T1<asp≤T2   asp>T2
#  area≤T1     HEAD       MID        MID      (xs)
#  T1<area≤T2  MID        MID        UPPER    (sm)
#  T2<area≤T3  MID        UPPER      UPPER    (md)
#  area>T3     UPPER      UPPER      FULL     (lg)

import cv2
import numpy as np
import torch

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image2map'))
sys.path.append(os.path.join(os.getcwd(), 'API_Face'))


# ──────────────────────────────────────────────────────────────────────────────
# Startup tuning UI
# ──────────────────────────────────────────────────────────────────────────────

_TUNE_WIN = "Tune Thresholds  [drag to update live]"

_N_SLIDERS = 9   # 4 z + 3 area + 2 aspect

def create_tune_window(z_full, z_upper, z_head):
    """Tạo cửa sổ trackbar live — không blocking, cập nhật mỗi frame."""
    cv2.namedWindow(_TUNE_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_TUNE_WIN, 720, _N_SLIDERS * 28 * 2)

    # Z: -1500..0  → trackbar 0..1500
    cv2.createTrackbar("Z_FULL  (mm)",        _TUNE_WIN, int(-z_full),               1500, lambda _: None)
    cv2.createTrackbar("Z_UPPER (mm)",        _TUNE_WIN, int(-z_upper),              1500, lambda _: None)
    cv2.createTrackbar("Z_MID   (mm)",        _TUNE_WIN, int(-_Z_MID),               1500, lambda _: None)
    cv2.createTrackbar("Z_HEAD  (mm)",        _TUNE_WIN, int(-z_head),               1500, lambda _: None)
    # Area thresholds T1, T2, T3 (step 100)
    cv2.createTrackbar("AREA_T1 /100",        _TUNE_WIN, int(_AREA_T1   / 100),       600, lambda _: None)
    cv2.createTrackbar("AREA_T2 /100",        _TUNE_WIN, int(_AREA_T2   / 100),       600, lambda _: None)
    cv2.createTrackbar("AREA_T3 /100",        _TUNE_WIN, int(_AREA_T3   / 100),       600, lambda _: None)
    # Aspect thresholds T1, T2 (×100)
    cv2.createTrackbar("ASPECT_T1 x100",      _TUNE_WIN, int(_ASPECT_T1 * 100),       300, lambda _: None)
    cv2.createTrackbar("ASPECT_T2 x100",      _TUNE_WIN, int(_ASPECT_T2 * 100),       300, lambda _: None)



def refresh_tune_window():
    """Đọc trackbar, cập nhật globals, vẽ panel giá trị. Gọi mỗi vòng loop."""
    global _Z_FULL, _Z_UPPER, _Z_MID, _Z_HEAD
    global _AREA_T1, _AREA_T2, _AREA_T3, _ASPECT_T1, _ASPECT_T2
    _Z_FULL    = -cv2.getTrackbarPos("Z_FULL  (mm)",   _TUNE_WIN)
    _Z_UPPER   = -cv2.getTrackbarPos("Z_UPPER (mm)",   _TUNE_WIN)
    _Z_MID     = -cv2.getTrackbarPos("Z_MID   (mm)",   _TUNE_WIN)
    _Z_HEAD    = -cv2.getTrackbarPos("Z_HEAD  (mm)",   _TUNE_WIN)
    _AREA_T1   =  cv2.getTrackbarPos("AREA_T1 /100",   _TUNE_WIN) * 100
    _AREA_T2   =  cv2.getTrackbarPos("AREA_T2 /100",   _TUNE_WIN) * 100
    _AREA_T3   =  cv2.getTrackbarPos("AREA_T3 /100",   _TUNE_WIN) * 100
    _ASPECT_T1 =  cv2.getTrackbarPos("ASPECT_T1 x100", _TUNE_WIN) / 100
    _ASPECT_T2 =  cv2.getTrackbarPos("ASPECT_T2 x100", _TUNE_WIN) / 100

    ROW_H   = 28
    W       = 720
    FULL_C  = (100, 230, 100)
    UPPER_C = (100, 200, 255)
    MID_C   = ( 80, 200, 200)
    HEAD_C  = (180, 130, 255)
    DIM     = (110, 110, 110)

    rows = [
        ("Z_FULL  (mm)",   f"{_Z_FULL:.0f} mm",                FULL_C),
        ("Z_UPPER (mm)",   f"{_Z_UPPER:.0f} mm",               UPPER_C),
        ("Z_MID   (mm)",   f"{_Z_MID:.0f} mm",                 MID_C),
        ("Z_HEAD  (mm)",   f"{_Z_HEAD:.0f} mm",                HEAD_C),
        ("AREA_T1 /100",   f"{_AREA_T1:.0f} px²  (xs|sm)",    HEAD_C),
        ("AREA_T2 /100",   f"{_AREA_T2:.0f} px²  (sm|md)",    MID_C),
        ("AREA_T3 /100",   f"{_AREA_T3:.0f} px²  (md|lg)",    UPPER_C),
        ("ASPECT_T1 x100", f"{_ASPECT_T1:.2f} h/w  (low|mid)", UPPER_C),
        ("ASPECT_T2 x100", f"{_ASPECT_T2:.2f} h/w  (mid|high)", FULL_C),
    ]

    img  = np.full((ROW_H * _N_SLIDERS, W, 3), 28, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, (name, val, color) in enumerate(rows):
        y0, y1 = i * ROW_H, (i + 1) * ROW_H
        bg = (38, 38, 38) if i % 2 == 0 else (28, 28, 28)
        cv2.rectangle(img, (0, y0), (W, y1), bg, -1)
        cv2.putText(img, name, (8, y0 + 20), font, 0.45, DIM, 1, cv2.LINE_AA)
        tw = cv2.getTextSize(val, font, 0.65, 2)[0][0]
        cv2.putText(img, val, (W - tw - 12, y0 + 21), font, 0.65, color, 2, cv2.LINE_AA)

    cv2.imshow(_TUNE_WIN, img)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def filter_cameras(cameras: list, spec: str) -> list:
    """Lọc camera theo tên/IP, khớp substring không phân biệt hoa/thường."""
    tokens = [t.strip().lower() for t in spec.split(',') if t.strip()]
    result, seen = [], set()
    for token in tokens:
        for cam in cameras:
            cam_id   = str(cam.get('id',   '')).lower()
            cam_name = str(cam.get('name', '')).lower()
            cam_ip   = str(cam.get('ip',   '')).lower()
            if token in cam_id or token in cam_name or token in cam_ip \
                    or cam_id in token or cam_name in token:
                key = cam.get('id')
                if key not in seen:
                    seen.add(key)
                    result.append(cam)
    return result



_CLS_NAMES = [
    ["HEAD",  "UPPER",   "MID"  ],   # area ≤ T1  (xs)
    ["MID",   "UPPER",   "UPPER"],   # T1 < area ≤ T2  (sm)
    ["MID",   "UPPER", "UPPER"],   # T2 < area ≤ T3  (md)
    ["MID", "MID", "FULL" ],   # area > T3  (lg)
]

def classify_name(area: float, aspect: float) -> str:
    """Trả về tên class theo live globals (luôn hard, dùng để hiển thị label)."""
    a = 0 if area   <= _AREA_T1 else (1 if area   <= _AREA_T2 else (2 if area   <= _AREA_T3 else 3))
    r = 0 if aspect <= _ASPECT_T1 else (1 if aspect <= _ASPECT_T2 else 2)
    return _CLS_NAMES[a][r]


def classify_z(area: float, aspect: float) -> float:
    """Trả về z_world theo lưới 4×3 (area_tier × aspect_tier)."""
    grid = [
        [_Z_HEAD, _Z_UPPER, _Z_MID  ],   # area ≤ T1  (xs)
        [_Z_MID,  _Z_UPPER, _Z_UPPER],   # T1 < area ≤ T2  (sm)
        [_Z_MID,  _Z_UPPER, _Z_UPPER],   # T2 < area ≤ T3  (md)
        [_Z_MID,  _Z_MID,   _Z_FULL ],   # area > T3  (lg)
    ]
    a = 0 if area   <= _AREA_T1 else (1 if area   <= _AREA_T2 else (2 if area   <= _AREA_T3 else 3))
    r = 0 if aspect <= _ASPECT_T1 else (1 if aspect <= _ASPECT_T2 else 2)
    return grid[a][r]


def render_map(mapper, confirmed_tracks: dict, stream_to_cam_id: dict,
               cam_id_to_floor: dict, reid_index, floor_num: int,
               target_w: int = 1080) -> np.ndarray:
    """Project confirmed tracks lên bản đồ, trả về ảnh annotated."""
    # Gom điểm theo camera cho floor này
    camera_points: dict = {}
    for cam_idx, tracks in confirmed_tracks.items():
        cam_id = stream_to_cam_id.get(int(cam_idx))
        if not cam_id or cam_id_to_floor.get(cam_id) != floor_num:
            continue
        pts = []
        for track in tracks:
            if track.miss_count > 0:
                continue
            x1, y1, x2, y2 = track.box
            area   = (x2 - x1) * (y2 - y1)
            aspect = (y2 - y1) / max(x2 - x1, 1)

            z_w    = classify_z(area, aspect)
            proj_u = (x1 + x2) // 2
            proj_v = (y1 + y2) // 2

            pts.append({
                "id":        track.display_id,
                "u":         proj_u,
                "v":         proj_v,
                "z_world":   z_w,
                "face_name": reid_index.get_face_name(track.display_id) or "Unknown",
            })
        if pts:
            camera_points[cam_id] = pts

    # Project + merge
    mapper._load_map()
    orig_h, orig_w = mapper.map_img_original.shape[:2]
    mapper.projected = []
    mapper.image_to_map(camera_points)
    merged = mapper.merge_points(distance_mm=130)

    # Scale bản đồ về target_w trước khi vẽ → text/dot sắc nét
    scale    = target_w / orig_w
    target_h = int(orig_h * scale)
    interp   = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    map_img  = cv2.resize(mapper.map_img_original,
                          (target_w, target_h), interpolation=interp)

    # Vẽ ROI
    roi_status = mapper.find_points_in_roi(merged)
    for roi in mapper.rois:
        sc       = (roi["contour"].astype(float) * scale).astype(np.int32)
        occupied = roi_status.get(roi["id"], False)
        color    = (0, 200, 0) if occupied else (60, 60, 200)
        cv2.polylines(map_img, [sc], True, color, 1, cv2.LINE_AA)

    # Vẽ người
    RADIUS = 4
    for p in merged:
        u         = int(p["map_px"][0] * scale)
        v         = int(p["map_px"][1] * scale)
        pid       = p["point_id"]
        face_name = p.get("face_name", "Unknown")
        known     = face_name != "Unknown"

        dot_color  = (0, 220, 100) if known else (0, 180, 255)
        ring_color = (0, 80,  0)   if known else (0, 60,  140)

        cv2.circle(map_img, (u, v), RADIUS + 1, ring_color, -1, cv2.LINE_AA)
        cv2.circle(map_img, (u, v), RADIUS,     dot_color,  -1, cv2.LINE_AA)

        disp = face_name if known else f"#{pid}"
        cv2.putText(map_img, disp, (u + RADIUS + 3, v + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, dot_color, 1, cv2.LINE_AA)

    # Header
    cv2.rectangle(map_img, (0, 0), (target_w, 30), (20, 20, 20), -1)
    cv2.putText(map_img, f"Floor {floor_num}F  |  {len(merged)} person(s)",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                cv2.LINE_AA)

    return map_img


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    global _Z_FULL, _Z_UPPER, _Z_MID, _Z_HEAD
    global _AREA_T1, _AREA_T2, _AREA_T3, _ASPECT_T1, _ASPECT_T2
    parser = argparse.ArgumentParser(
        description="MCT Visual Monitor — cửa sổ riêng mỗi camera + bản đồ",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python view_mct.py --use_db
  python view_mct.py --use_db --list_cameras
  python view_mct.py --use_db --cameras "Camera_12,Camera_13"
  python view_mct.py --use_db --map_width 1200
""",
    )
    parser.add_argument("--config_file", default="configs/Market/vit_transreid_stride.yml")
    parser.add_argument("--weights",     default="weights/vit_transreid_market.pth")
    parser.add_argument("--use_db",      action="store_true",
                        help="Tải cấu hình camera từ database")
    parser.add_argument("--floors",      type=str, default=None,
                        help="Lọc floor, vd: '1F,3F'")
    parser.add_argument("--db_host",     type=str, default=None)
    parser.add_argument("--db_port",     type=int, default=None)
    parser.add_argument("--db_name",     type=str, default=None)
    parser.add_argument("--cameras",     type=str, default=None,
                        help="Camera hiển thị, phân cách dấu phẩy (tên hoặc IP)")
    parser.add_argument("--list_cameras", action="store_true",
                        help="In danh sách camera rồi thoát")
    parser.add_argument("--map_width",   type=int, default=1080,
                        help="Chiều rộng (px) cửa sổ bản đồ (mặc định: 1080)")
    parser.add_argument("--save_faces",  type=str, default=None, metavar="DIR",
                        help="Thư mục lưu ảnh so sánh khuôn mặt (camera vs tham chiếu). "
                             "Mặc định: tắt. Ví dụ: --save_faces face_captures/")
    # ── z_world / body-classification thresholds ─────────────────────────────
    parser.add_argument("--z_full",      type=float, default=_Z_FULL,
                        help=f"z_world cho toàn thân (mặc định: {_Z_FULL})")
    parser.add_argument("--z_upper",     type=float, default=_Z_UPPER,
                        help=f"z_world cho nửa trên (mặc định: {_Z_UPPER})")
    parser.add_argument("--z_head",      type=float, default=_Z_HEAD,
                        help=f"z_world cho chỉ đầu (mặc định: {_Z_HEAD})")
    parser.add_argument("--z_mid",          type=float, default=_Z_MID,
                        help=f"z_world cho giải mid (mặc định: {_Z_MID})")
    parser.add_argument("--area_t1",        type=float, default=_AREA_T1,
                        help=f"Area threshold xs/sm px² (mặc định: {_AREA_T1})")
    parser.add_argument("--area_t2",        type=float, default=_AREA_T2,
                        help=f"Area threshold sm/md px² (mặc định: {_AREA_T2})")
    parser.add_argument("--area_t3",        type=float, default=_AREA_T3,
                        help=f"Area threshold md/lg px² (mặc định: {_AREA_T3})")
    parser.add_argument("--aspect_t1",      type=float, default=_ASPECT_T1,
                        help=f"Aspect threshold low/mid h/w (mặc định: {_ASPECT_T1})")
    parser.add_argument("--aspect_t2",      type=float, default=_ASPECT_T2,
                        help=f"Aspect threshold mid/high h/w (mặc định: {_ASPECT_T2})")
    args = parser.parse_args()

    _Z_FULL, _Z_UPPER, _Z_MID, _Z_HEAD = args.z_full, args.z_upper, args.z_mid, args.z_head
    _AREA_T1, _AREA_T2, _AREA_T3       = args.area_t1,   args.area_t2,   args.area_t3
    _ASPECT_T1, _ASPECT_T2             = args.aspect_t1, args.aspect_t2
    if args.db_host: os.environ['DB_HOST'] = args.db_host
    if args.db_port: os.environ['DB_PORT'] = str(args.db_port)
    if args.db_name: os.environ['DB_NAME'] = args.db_name

    # ── Load camera list (nhẹ, không cần GPU) ────────────────────────────────
    from mct.core.camera_config import (
        initialize_maps, load_cameras_from_db,
        load_cameras_from_args, register_cameras_to_maps,
    )

    active_cameras = []
    if args.use_db:
        active_cameras = load_cameras_from_db(args)
    if not active_cameras:
        active_cameras = load_cameras_from_args(args)

    # ── --list_cameras ────────────────────────────────────────────────────────
    if args.list_cameras:
        print("\n" + "=" * 58)
        print(f"  {'#':<4} {'Tên camera':<25} {'ID / IP':<20} {'Floor'}")
        print("=" * 58)
        for i, cam in enumerate(active_cameras):
            print(f"  {i+1:<4} {cam.get('name',''):<25} "
                  f"{cam.get('id',''):<20} {cam.get('floor','')}")
        print("=" * 58)
        print(f"  Tổng: {len(active_cameras)} camera")
        if active_cameras:
            sample = ','.join(c.get('name') or c.get('id','') for c in active_cameras[:4])
            print(f"\n  Ví dụ: python view_mct.py --use_db --cameras \"{sample}\"")
        return

    # ── Lọc camera ────────────────────────────────────────────────────────────
    if args.cameras:
        filtered = filter_cameras(active_cameras, args.cameras)
        if not filtered:
            print(f"⚠️  Không tìm thấy camera khớp: {args.cameras!r}")
            print("   Dùng --list_cameras để xem danh sách.")
            return
        print(f"📷 Hiển thị {len(filtered)}/{len(active_cameras)} camera")
        active_cameras = filtered

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # ── Load models ───────────────────────────────────────────────────────────
    from mct.reid.model           import setup_transreid, get_transforms
    from mct.reid.reid_index      import ReIDIndex
    from mct.face.detector        import setup_face_api
    from mct.face.indexer         import rebuild_face_index
    from mct.utils.file_utils     import monitor_face_directory
    from mct.core.stream          import ThreadedStream
    from mct.core.frame_processor import FrameProcessor

    print("Loading TransReID...")
    reid_model     = setup_transreid(args.config_file, args.weights, device)
    reid_transform = get_transforms()

    print("Initializing Face API...")
    face_detector, face_recognizer, _, face_index, face_id_to_name = setup_face_api()

    faces_dir      = os.path.abspath("./API_Face/faces/")
    face_upd_queue = queue.Queue()
    face_lock      = threading.Lock()

    threading.Thread(
        target=monitor_face_directory,
        args=(faces_dir, face_upd_queue, 10),
        daemon=True,
    ).start()

    mappers         = initialize_maps("image2map")
    cam_id_to_floor = register_cameras_to_maps(active_cameras, mappers, "image2map")

    # ── Mở streams ───────────────────────────────────────────────────────────
    streams, stream_to_cam_id, stream_to_cam_info = [], {}, {}
    for idx, cam in enumerate(active_cameras):
        stream = ThreadedStream(cam['url'])
        status = "✅" if stream.status else "❌"
        print(f"  {status} {cam['id']}  ({cam.get('name','')}  Floor {cam['floor']})")
        streams.append(stream)
        stream_to_cam_id[idx]   = cam['id']
        stream_to_cam_info[idx] = cam

    # ── YOLO pool ─────────────────────────────────────────────────────────────
    from ultralytics import YOLO
    num_yolo  = int(os.getenv("MCT_YOLO_INSTANCES", "1"))
    _dummy    = np.zeros((640, 640, 3), dtype=np.uint8)
    yolo_pool = []
    for _ in range(num_yolo):
        y = YOLO('yolo26s_person_train16_v3.pt')
        y.to(device)
        y.predict(_dummy, classes=[3], verbose=False, device=device)
        yolo_pool.append(y)
    print("✅ YOLO ready")

    reid_index = ReIDIndex()
    processor  = FrameProcessor(
        yolo=yolo_pool,
        yolo_person_class=3,
        reid_model=reid_model,
        reid_transform=reid_transform,
        device=device,
        face_detector=face_detector,
        face_recognizer=face_recognizer,
        face_resources_lock=face_lock,
        reid_index=reid_index,
        cam_id_to_floor=cam_id_to_floor,
        stream_to_cam_id=stream_to_cam_id,
        stream_to_cam_info=stream_to_cam_info,
    )
    processor.set_face_resources(face_index, face_id_to_name)
    processor.classify_z_fn   = classify_z
    processor.classify_name_fn = classify_name

    if args.save_faces:
        processor.face_save_dir  = os.path.abspath(args.save_faces)
        processor.faces_ref_dir  = os.path.abspath("./API_Face/faces/")
        os.makedirs(processor.face_save_dir, exist_ok=True)
        print(f"📸 Lưu ảnh khuôn mặt vào: {processor.face_save_dir}")

    target_fps  = float(os.getenv("MCT_TARGET_FPS",  "9"))
    process_fps = float(os.getenv("MCT_PROCESS_FPS", str(target_fps)))

    # ── Tạo cửa sổ camera ────────────────────────────────────────────────────
    # cam_size[idx] = (w, h) — cập nhật từ frame thực của RTSP lần đầu tiên
    cam_windows: dict = {}
    cam_size:    dict = {}
    for idx, cam in enumerate(active_cameras):
        win_name         = cam.get('name') or cam.get('ip') or f"cam{idx + 1}"
        cam_windows[idx] = win_name
        cam_size[idx]    = (640, 480)      # kích thước tạm, resize khi có frame
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 640, 480)

    # ── Tạo cửa sổ bản đồ ────────────────────────────────────────────────────
    for floor_num, mapper in mappers.items():
        win_name = f"Floor {floor_num}F Map"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        mapper._load_map()
        mh, mw = mapper.map_img_original.shape[:2]
        cv2.resizeWindow(win_name, args.map_width, int(args.map_width * mh / mw))

    # ── Cửa sổ tune live ─────────────────────────────────────────────────────
    create_tune_window(_Z_FULL, _Z_UPPER, _Z_HEAD)

    latest_frames  = {idx: None for idx in range(len(streams))}
    next_proc_time = time.time()

    print("\n🚀 Visual monitor running. Press  Q / ESC  to quit.\n")

    try:
        while True:
            loop_t = time.time()

            # ── Đọc slider → cập nhật globals ngay ───────────────────────────
            refresh_tune_window()

            # ── Reload face index nếu thư mục thay đổi ───────────────────────
            if not face_upd_queue.empty():
                try:
                    if face_upd_queue.get_nowait() == 'reload_faces':
                        _, new_idx, new_names = rebuild_face_index(
                            face_detector, face_recognizer, faces_dir)
                        with face_lock:
                            face_index      = new_idx
                            face_id_to_name = new_names
                        processor.set_face_resources(new_idx, new_names)
                        print("✅ Face index reloaded.")
                except queue.Empty:
                    pass

            # ── Đọc frames ───────────────────────────────────────────────────
            raw_frames = []
            for stream in streams:
                ret, frame = stream.read()
                raw_frames.append(frame.copy() if (ret and frame is not None) else None)

            # ── Xử lý batch (YOLO + ReID + Face) ─────────────────────────────
            if time.time() >= next_proc_time:
                batch = [(idx, f) for idx, f in enumerate(raw_frames) if f is not None]
                if batch:
                    result = processor.process_camera_batch(batch, batch_id=0)
                    latest_frames.update(result)
                next_proc_time = time.time() + (1.0 / process_fps if process_fps > 0 else 0)

            # ── Hiển thị từng camera ──────────────────────────────────────────
            for idx, win_name in cam_windows.items():
                frame = latest_frames.get(idx)
                if frame is not None:
                    h0, w0 = frame.shape[:2]
                    if cam_size[idx] != (w0, h0):
                        cam_size[idx] = (w0, h0)
                        cv2.resizeWindow(win_name, w0, h0)

                    # Debug HUD — body/face counts
                    face_stats   = processor.get_face_stats(idx)
                    body_count   = face_stats.get('persons',     0)
                    face_count   = face_stats.get('faces',       0)
                    known_count  = face_stats.get('known_faces', 0)
                    filtered_out = face_stats.get('filtered_out', 0)
                    hud = (f"Body:{body_count}  "
                           f"Face:{face_count}"
                           + (f"(filter:{filtered_out})" if filtered_out else "") +
                           f"  Known:{known_count}")
                    hud_color = (0, 230, 100) if known_count > 0 else \
                                (0, 200, 255) if face_count > 0 else \
                                (180, 180, 180)
                    cv2.rectangle(frame, (0, h0 - 28), (w0, h0), (0, 0, 0), -1)
                    cv2.putText(frame, hud, (6, h0 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 1, cv2.LINE_AA)

                    cv2.imshow(win_name, frame)
                else:
                    w, h = cam_size[idx]
                    placeholder = np.full((h, w, 3), (20, 20, 20), dtype=np.uint8)
                    cx, cy = w // 2, h // 2
                    cv2.line(placeholder, (cx-30, cy-30), (cx+30, cy+30), (60, 60, 180), 3)
                    cv2.line(placeholder, (cx+30, cy-30), (cx-30, cy+30), (60, 60, 180), 3)
                    cv2.putText(placeholder, "NO SIGNAL", (cx - 65, cy + 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 200), 2)
                    cv2.putText(placeholder, win_name, (cx - 60, cy - 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
                    cv2.imshow(win_name, placeholder)

            # ── Hiển thị bản đồ ───────────────────────────────────────────────
            for floor_num, mapper in mappers.items():
                map_img = render_map(
                    mapper, processor.confirmed_tracks,
                    stream_to_cam_id, cam_id_to_floor,
                    reid_index, floor_num, args.map_width,
                )
                cv2.imshow(f"Floor {floor_num}F Map", map_img)

            # ── Phím tắt ──────────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break

            sleep_t = max(0.0, 1.0 / target_fps - (time.time() - loop_t))
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    finally:
        for stream in streams:
            stream.stop()
        cv2.destroyAllWindows()
        print("✅ Done.")


if __name__ == "__main__":
    main()
