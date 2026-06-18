#!/usr/bin/env python3
"""
Calibration Tuner cho MCT — chỉ chạy 1 camera tại 1 thời điểm.

Phím:
    Tab / N   : camera tiếp theo
    P         : camera trước
    S         : lưu calibration camera hiện tại về yaml
    I         : nhập số trực tiếp (popup dialog)
    Q / ESC   : thoát

Usage:
    python tune_calib.py --use_db
    python tune_calib.py --use_db --cameras "10.29.98.111,10.29.98.112"
"""
import os, sys, time, argparse, queue, threading

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

# ── Z-world (cố định, không tune ở đây) ───────────────────────────────────────
_Z_FULL    = float(os.getenv("MCT_Z_FULL",   "-629"))
_Z_UPPER   = float(os.getenv("MCT_Z_UPPER",  "-866"))
_Z_MID     = float(os.getenv("MCT_Z_MID",   "-1002"))
_Z_HEAD    = float(os.getenv("MCT_Z_HEAD",  "-1042"))
_AREA_T1   = float(os.getenv("MCT_AREA_T1",  "4800"))
_AREA_T2   = float(os.getenv("MCT_AREA_T2", "10000"))
_AREA_T3   = float(os.getenv("MCT_AREA_T3", "20000"))
_ASPECT_T1 = float(os.getenv("MCT_ASPECT_T1", "1.34"))
_ASPECT_T2 = float(os.getenv("MCT_ASPECT_T2", "1.85"))
_CLS_NAMES = [
    ["HEAD",  "UPPER", "MID"  ],
    ["MID",   "UPPER", "UPPER"],
    ["MID",   "UPPER", "UPPER"],
    ["MID",   "MID",   "FULL" ],
]

import cv2, numpy as np, yaml, torch

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image2map'))
sys.path.append(os.path.join(os.getcwd(), 'API_Face'))


# ──────────────────────────────────────────────────────────────────────────────
# Classify helpers
# ──────────────────────────────────────────────────────────────────────────────

def classify_name(area, aspect):
    a = 0 if area <= _AREA_T1 else (1 if area <= _AREA_T2 else (2 if area <= _AREA_T3 else 3))
    r = 0 if aspect <= _ASPECT_T1 else (1 if aspect <= _ASPECT_T2 else 2)
    return _CLS_NAMES[a][r]


def classify_z(area, aspect):
    grid = [
        [_Z_HEAD, _Z_UPPER, _Z_MID  ],
        [_Z_MID,  _Z_UPPER, _Z_UPPER],
        [_Z_MID,  _Z_UPPER, _Z_UPPER],
        [_Z_MID,  _Z_MID,   _Z_FULL ],
    ]
    a = 0 if area <= _AREA_T1 else (1 if area <= _AREA_T2 else (2 if area <= _AREA_T3 else 3))
    r = 0 if aspect <= _ASPECT_T1 else (1 if aspect <= _ASPECT_T2 else 2)
    return grid[a][r]


# ──────────────────────────────────────────────────────────────────────────────
# Calibration tune window
# ──────────────────────────────────────────────────────────────────────────────

_CALIB_WIN  = "Tune Calibration  [I=input  R=reset  S=save  Tab=next  P=prev  Q=quit]"
_RVEC_SCALE = 1000;  _RVEC_OFF = 3200   # rad ×1000, offset so trackbar ≥ 0
_TVEC_OFF   = 10000                     # mm, offset ±10000
_ORIG_MAX   = 8000                      # origin_px max
# Distortion: k1/k2/k3/k4/k5/k6 step=0.01 → ×100, offset ±50 (0-10000)
#             p1/p2               step=0.0001 → ×10000, offset ±0.02 (0-400)
_DIST_K_SCALE = 100;   _DIST_K_OFF = 5000
_DIST_P_SCALE = 10000; _DIST_P_OFF = 200


def _f2tb(v, scale, off): return max(0, int(round(v * scale + off)))
def _tb2f(tb, scale, off): return (tb - off) / scale


# Param-name → (trackbar-name, scale, offset, max_val)
_PARAM_TB = {
    "rvec_x":   ("rvec_x x1000",  _RVEC_SCALE,   _RVEC_OFF,   _RVEC_OFF   * 2),
    "rvec_y":   ("rvec_y x1000",  _RVEC_SCALE,   _RVEC_OFF,   _RVEC_OFF   * 2),
    "rvec_z":   ("rvec_z x1000",  _RVEC_SCALE,   _RVEC_OFF,   _RVEC_OFF   * 2),
    "tvec_x":   ("tvec_x (mm)",   1,             _TVEC_OFF,   _TVEC_OFF   * 2),
    "tvec_y":   ("tvec_y (mm)",   1,             _TVEC_OFF,   _TVEC_OFF   * 2),
    "tvec_z":   ("tvec_z (mm)",   1,             _TVEC_OFF,   _TVEC_OFF   * 2),
    "origin_x": ("origin_x (px)", 1,             0,           _ORIG_MAX      ),
    "origin_y": ("origin_y (px)", 1,             0,           _ORIG_MAX      ),
    "fx":       ("fx",             1,             0,           3000           ),
    "fy":       ("fy",             1,             0,           3000           ),
    "cx":       ("cx",             1,             0,           3000           ),
    "cy":       ("cy",             1,             0,           3000           ),
    "k1":       ("k1 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
    "k2":       ("k2 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
    "p1":       ("p1 x10k",       _DIST_P_SCALE, _DIST_P_OFF, _DIST_P_OFF * 2),
    "p2":       ("p2 x10k",       _DIST_P_SCALE, _DIST_P_OFF, _DIST_P_OFF * 2),
    "k3":       ("k3 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
    "k4":       ("k4 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
    "k5":       ("k5 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
    "k6":       ("k6 x100",       _DIST_K_SCALE, _DIST_K_OFF, _DIST_K_OFF * 2),
}


def _get_current_float(param_name):
    """Đọc vị trí trackbar hiện tại → float."""
    tb_name, scale, offset, _ = _PARAM_TB[param_name]
    pos = cv2.getTrackbarPos(tb_name, _CALIB_WIN)
    return (pos - offset) / scale


def set_calib_trackbar(param_name, value):
    """Đặt trackbar tương ứng với giá trị float, in log."""
    tb_name, scale, offset, max_val = _PARAM_TB[param_name]
    pos = max(0, min(max_val, int(round(value * scale + offset))))
    cv2.setTrackbarPos(tb_name, _CALIB_WIN, pos)
    print(f"   ✏  {param_name} = {value:.8g}")


def ask_value_dialog(orig_params=None):
    """Mở popup tkinter hiển thị tất cả tham số calibration để nhập số trực tiếp.

    Áp dụng ngay tất cả giá trị hợp lệ khi nhấn OK.
    orig_params: dict param_name → float, dùng cho nút Reset (None = không hiện nút).
    """
    try:
        import tkinter as tk
    except ImportError:
        print("⚠  tkinter không khả dụng.")
        return

    _SECTIONS = [
        ("EXTRINSIC",  ["rvec_x", "rvec_y", "rvec_z",
                        "tvec_x", "tvec_y", "tvec_z",
                        "origin_x", "origin_y"]),
        ("INTRINSIC",  ["fx", "fy", "cx", "cy"]),
        ("DISTORTION", ["k1", "k2", "p1", "p2",
                        "k3", "k4", "k5", "k6"]),
    ]

    root = tk.Tk()
    root.title("Nhập giá trị calibration")
    root.resizable(False, False)
    root.attributes('-topmost', True)

    fr = tk.Frame(root, padx=14, pady=8)
    fr.pack(fill='both', expand=True)

    entries = {}   # param_name → (StringVar, Entry)
    row_idx = 0

    for sec_name, params in _SECTIONS:
        tk.Label(fr, text=f"─── {sec_name} ───────────────────",
                 fg='#888888', font=('Consolas', 8), anchor='w'
                 ).grid(row=row_idx, column=0, columnspan=2,
                        sticky='w', pady=(10, 3))
        row_idx += 1

        for p in params:
            tk.Label(fr, text=p, width=11, anchor='w',
                     font=('Consolas', 9)
                     ).grid(row=row_idx, column=0, sticky='w', pady=2)
            try:
                init = f"{_get_current_float(p):.8g}"
            except Exception:
                init = "0"
            var = tk.StringVar(value=init)
            ent = tk.Entry(fr, textvariable=var, width=24,
                           font=('Consolas', 9))
            ent.grid(row=row_idx, column=1, sticky='w', padx=8, pady=2)
            entries[p] = (var, ent)
            row_idx += 1

    def ok(*_):
        bad = []
        for param, (var, ent) in entries.items():
            txt = var.get().replace(',', '.')
            try:
                set_calib_trackbar(param, float(txt))
                ent.config(bg='white')
            except ValueError:
                ent.config(bg='#ffaaaa')
                bad.append(param)
        if not bad:
            root.destroy()

    def do_reset():
        if not orig_params:
            return
        for param, (var, ent) in entries.items():
            if param in orig_params:
                var.set(f"{orig_params[param]:.8g}")
                ent.config(bg='white')

    btn_fr = tk.Frame(fr)
    btn_fr.grid(row=row_idx, column=0, columnspan=2, pady=10)
    tk.Button(btn_fr, text="OK",    width=10, command=ok).pack(side='left', padx=6)
    if orig_params:
        tk.Button(btn_fr, text="Reset", width=10,
                  command=do_reset).pack(side='left', padx=6)
    tk.Button(btn_fr, text="Hủy",  width=10,
              command=root.destroy).pack(side='left', padx=6)

    root.bind("<Return>", ok)
    root.bind("<Escape>", lambda *_: root.destroy())

    # Focus first entry
    first_entry = next(iter(entries.values()))[1]
    first_entry.focus_set()
    first_entry.select_range(0, 'end')

    root.mainloop()


def _calib_slider_names():
    return [
        "rvec_x x1000", "rvec_y x1000", "rvec_z x1000",
        "tvec_x (mm)",  "tvec_y (mm)",  "tvec_z (mm)",
        "origin_x (px)", "origin_y (px)",
        "fx", "fy", "cx", "cy",
        "k1 x100", "k2 x100", "p1 x10k", "p2 x10k",
        "k3 x100", "k4 x100", "k5 x100", "k6 x100",
    ]


def create_calib_window(mapper, cam_id, cam_label=""):
    """Tạo cửa sổ tune cho camera cam_id (phá cửa sổ cũ nếu tồn tại)."""
    try:
        cv2.destroyWindow(_CALIB_WIN)
    except Exception:
        pass

    n_sliders = len(_calib_slider_names())
    cv2.namedWindow(_CALIB_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(_CALIB_WIN, 800, n_sliders * 28 * 2 + 40)

    calib = mapper.cameras.get(cam_id)
    if calib is None:
        print(f"⚠️  Không có calibration cho {cam_id}")
        return

    ox, oy = mapper.camera_origins.get(cam_id, (0, 0))
    rv = calib.rvec.flatten()
    tv = calib.tvec.flatten()
    fx, fy = float(calib.mtx[0, 0]), float(calib.mtx[1, 1])
    cx, cy = float(calib.mtx[0, 2]), float(calib.mtx[1, 2])

    cv2.createTrackbar("rvec_x x1000",  _CALIB_WIN, _f2tb(rv[0], _RVEC_SCALE, _RVEC_OFF), _RVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("rvec_y x1000",  _CALIB_WIN, _f2tb(rv[1], _RVEC_SCALE, _RVEC_OFF), _RVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("rvec_z x1000",  _CALIB_WIN, _f2tb(rv[2], _RVEC_SCALE, _RVEC_OFF), _RVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("tvec_x (mm)",   _CALIB_WIN, _f2tb(tv[0], 1, _TVEC_OFF), _TVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("tvec_y (mm)",   _CALIB_WIN, _f2tb(tv[1], 1, _TVEC_OFF), _TVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("tvec_z (mm)",   _CALIB_WIN, _f2tb(tv[2], 1, _TVEC_OFF), _TVEC_OFF*2, lambda _:None)
    cv2.createTrackbar("origin_x (px)", _CALIB_WIN, int(ox), _ORIG_MAX, lambda _:None)
    cv2.createTrackbar("origin_y (px)", _CALIB_WIN, int(oy), _ORIG_MAX, lambda _:None)
    cv2.createTrackbar("fx",            _CALIB_WIN, int(fx),  3000, lambda _:None)
    cv2.createTrackbar("fy",            _CALIB_WIN, int(fy),  3000, lambda _:None)
    cv2.createTrackbar("cx",            _CALIB_WIN, int(cx),  3000, lambda _:None)
    cv2.createTrackbar("cy",            _CALIB_WIN, int(cy),  3000, lambda _:None)

    # Distortion coefficients (first 8 of dist array)
    d = calib.dist.flatten()
    d = np.concatenate([d, np.zeros(8)])[:8]   # pad nếu dist < 8 phần tử
    cv2.createTrackbar("k1 x100", _CALIB_WIN, _f2tb(d[0], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)
    cv2.createTrackbar("k2 x100", _CALIB_WIN, _f2tb(d[1], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)
    cv2.createTrackbar("p1 x10k", _CALIB_WIN, _f2tb(d[2], _DIST_P_SCALE, _DIST_P_OFF), _DIST_P_OFF*2, lambda _:None)
    cv2.createTrackbar("p2 x10k", _CALIB_WIN, _f2tb(d[3], _DIST_P_SCALE, _DIST_P_OFF), _DIST_P_OFF*2, lambda _:None)
    cv2.createTrackbar("k3 x100", _CALIB_WIN, _f2tb(d[4], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)
    cv2.createTrackbar("k4 x100", _CALIB_WIN, _f2tb(d[5], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)
    cv2.createTrackbar("k5 x100", _CALIB_WIN, _f2tb(d[6], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)
    cv2.createTrackbar("k6 x100", _CALIB_WIN, _f2tb(d[7], _DIST_K_SCALE, _DIST_K_OFF), _DIST_K_OFF*2, lambda _:None)

    if cam_label:
        print(f"   🎛  Tune window: {cam_label}")


def _capture_calib_values(mapper, cam_id):
    """Snapshot calib object → dict param_name: float (used for Reset)."""
    calib = mapper.cameras.get(cam_id)
    if calib is None:
        return {}
    ox, oy = mapper.camera_origins.get(cam_id, (0, 0))
    rv = calib.rvec.flatten()
    tv = calib.tvec.flatten()
    d  = np.concatenate([calib.dist.flatten(), np.zeros(8)])[:8]
    return {
        "rvec_x": float(rv[0]), "rvec_y": float(rv[1]), "rvec_z": float(rv[2]),
        "tvec_x": float(tv[0]), "tvec_y": float(tv[1]), "tvec_z": float(tv[2]),
        "origin_x": float(ox),  "origin_y": float(oy),
        "fx": float(calib.mtx[0, 0]), "fy": float(calib.mtx[1, 1]),
        "cx": float(calib.mtx[0, 2]), "cy": float(calib.mtx[1, 2]),
        "k1": float(d[0]), "k2": float(d[1]),
        "p1": float(d[2]), "p2": float(d[3]),
        "k3": float(d[4]), "k4": float(d[5]),
        "k5": float(d[6]), "k6": float(d[7]),
    }


def refresh_calib_window(mapper, cam_id, cam_label=""):
    """Đọc slider → cập nhật live calib objects, vẽ panel giá trị."""
    calib = mapper.cameras.get(cam_id)
    if calib is None:
        return

    rv_x = _tb2f(cv2.getTrackbarPos("rvec_x x1000",  _CALIB_WIN), _RVEC_SCALE, _RVEC_OFF)
    rv_y = _tb2f(cv2.getTrackbarPos("rvec_y x1000",  _CALIB_WIN), _RVEC_SCALE, _RVEC_OFF)
    rv_z = _tb2f(cv2.getTrackbarPos("rvec_z x1000",  _CALIB_WIN), _RVEC_SCALE, _RVEC_OFF)
    tv_x = _tb2f(cv2.getTrackbarPos("tvec_x (mm)",   _CALIB_WIN), 1, _TVEC_OFF)
    tv_y = _tb2f(cv2.getTrackbarPos("tvec_y (mm)",   _CALIB_WIN), 1, _TVEC_OFF)
    tv_z = _tb2f(cv2.getTrackbarPos("tvec_z (mm)",   _CALIB_WIN), 1, _TVEC_OFF)
    ox   = cv2.getTrackbarPos("origin_x (px)", _CALIB_WIN)
    oy   = cv2.getTrackbarPos("origin_y (px)", _CALIB_WIN)
    fx   = float(cv2.getTrackbarPos("fx", _CALIB_WIN))
    fy   = float(cv2.getTrackbarPos("fy", _CALIB_WIN))
    cx   = float(cv2.getTrackbarPos("cx", _CALIB_WIN))
    cy   = float(cv2.getTrackbarPos("cy", _CALIB_WIN))
    k1 = _tb2f(cv2.getTrackbarPos("k1 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)
    k2 = _tb2f(cv2.getTrackbarPos("k2 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)
    p1 = _tb2f(cv2.getTrackbarPos("p1 x10k", _CALIB_WIN), _DIST_P_SCALE, _DIST_P_OFF)
    p2 = _tb2f(cv2.getTrackbarPos("p2 x10k", _CALIB_WIN), _DIST_P_SCALE, _DIST_P_OFF)
    k3 = _tb2f(cv2.getTrackbarPos("k3 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)
    k4 = _tb2f(cv2.getTrackbarPos("k4 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)
    k5 = _tb2f(cv2.getTrackbarPos("k5 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)
    k6 = _tb2f(cv2.getTrackbarPos("k6 x100", _CALIB_WIN), _DIST_K_SCALE, _DIST_K_OFF)

    # Cập nhật live
    calib.rvec = np.array([[rv_x], [rv_y], [rv_z]], dtype=np.float32)
    calib.tvec = np.array([[tv_x], [tv_y], [tv_z]], dtype=np.float32)
    calib.mtx[0, 0] = fx;  calib.mtx[1, 1] = fy
    calib.mtx[0, 2] = cx;  calib.mtx[1, 2] = cy
    mapper.camera_origins[cam_id] = (ox, oy)
    # Ghi đè 8 hệ số đầu, giữ nguyên phần còn lại (s1-s4, taux, tauy)
    d = calib.dist.flatten().copy()
    d = np.concatenate([d, np.zeros(8)])  # đảm bảo đủ dài
    d[0], d[1], d[2], d[3] = k1, k2, p1, p2
    d[4], d[5], d[6], d[7] = k3, k4, k5, k6
    calib.dist = d[:calib.dist.size].reshape(calib.dist.shape)

    # Panel
    ROW_H  = 28;  W = 800
    EXT_C  = (100, 220, 120)
    ORIG_C = (100, 200, 255)
    INT_C  = (200, 160, 100)
    DST_C  = (160, 120, 220)
    HDR_C  = (200, 200, 200)
    DIM    = (110, 110, 110)

    rows = [
        ("── EXTRINSIC ─────────────────────────", cam_label,         HDR_C),
        ("rvec_x x1000",  f"{rv_x:+.4f} rad",                         EXT_C),
        ("rvec_y x1000",  f"{rv_y:+.4f} rad",                         EXT_C),
        ("rvec_z x1000",  f"{rv_z:+.4f} rad",                         EXT_C),
        ("tvec_x (mm)",   f"{tv_x:+.1f} mm",                          EXT_C),
        ("tvec_y (mm)",   f"{tv_y:+.1f} mm",                          EXT_C),
        ("tvec_z (mm)",   f"{tv_z:+.1f} mm",                          EXT_C),
        ("origin_x (px)", f"{ox} px",                                  ORIG_C),
        ("origin_y (px)", f"{oy} px",                                  ORIG_C),
        ("── INTRINSIC ─────────────────────────", "",                 HDR_C),
        ("fx",            f"{fx:.1f}",                                 INT_C),
        ("fy",            f"{fy:.1f}",                                 INT_C),
        ("cx",            f"{cx:.1f}",                                 INT_C),
        ("cy",            f"{cy:.1f}",                                 INT_C),
        ("── DISTORTION (step 0.01 / 0.0001) ──", "",                 HDR_C),
        ("k1 x100",       f"{k1:+.4f}",                                DST_C),
        ("k2 x100",       f"{k2:+.4f}",                                DST_C),
        ("p1 x10k",       f"{p1:+.6f}",                                DST_C),
        ("p2 x10k",       f"{p2:+.6f}",                                DST_C),
        ("k3 x100",       f"{k3:+.4f}",                                DST_C),
        ("k4 x100",       f"{k4:+.4f}",                                DST_C),
        ("k5 x100",       f"{k5:+.4f}",                                DST_C),
        ("k6 x100",       f"{k6:+.4f}",                                DST_C),
    ]

    img  = np.full((ROW_H * len(rows), W, 3), 28, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, (name, val, color) in enumerate(rows):
        y0, y1 = i * ROW_H, (i + 1) * ROW_H
        cv2.rectangle(img, (0, y0), (W, y1),
                      (42, 42, 42) if i % 2 == 0 else (28, 28, 28), -1)
        cv2.putText(img, name, (8, y0 + 20), font, 0.44, DIM, 1, cv2.LINE_AA)
        if val:
            tw = cv2.getTextSize(val, font, 0.65, 2)[0][0]
            cv2.putText(img, val, (W - tw - 12, y0 + 21), font, 0.65, color, 2, cv2.LINE_AA)
    cv2.imshow(_CALIB_WIN, img)


# ──────────────────────────────────────────────────────────────────────────────
# Save
# ──────────────────────────────────────────────────────────────────────────────

def save_calib(mapper, cam_id, ext_path, int_path):
    calib = mapper.cameras.get(cam_id)
    if calib is None:
        print(f"⚠️  No calib object for {cam_id}"); return

    ox, oy = mapper.camera_origins.get(cam_id, (0, 0))
    with open(ext_path, "w") as f:
        yaml.dump({
            "CameraExt": {
                "rvec":      calib.rvec.flatten().tolist(),
                "tvec":      calib.tvec.flatten().tolist(),
                "origin_px": [int(ox), int(oy)],
            }
        }, f, default_flow_style=False, sort_keys=False)
    print(f"✅ extrinsic → {ext_path}")

    with open(int_path, "w") as f:
        yaml.dump({
            "CameraInt": {
                "fx": float(calib.mtx[0, 0]),
                "fy": float(calib.mtx[1, 1]),
                "cx": float(calib.mtx[0, 2]),
                "cy": float(calib.mtx[1, 2]),
                "dist_coeffs": calib.dist.flatten().tolist(),
            }
        }, f, default_flow_style=False, sort_keys=False)
    print(f"✅ intrinsic → {int_path}")


# ──────────────────────────────────────────────────────────────────────────────
# render_map
# ──────────────────────────────────────────────────────────────────────────────

def render_map(mapper, confirmed_tracks, stream_to_cam_id,
               cam_id_to_floor, reid_index, floor_num, target_w=1080):
    camera_points = {}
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
            pts.append({
                "id":        track.display_id,
                "u":         (x1 + x2) // 2,
                "v":         (y1 + y2) // 2,
                "z_world":   classify_z(area, aspect),
                "face_name": reid_index.get_face_name(track.display_id) or "Unknown",
            })
        if pts:
            camera_points[cam_id] = pts

    mapper._load_map()
    orig_h, orig_w = mapper.map_img_original.shape[:2]
    mapper.projected = []
    mapper.image_to_map(camera_points)
    merged = mapper.merge_points(distance_mm=130)

    scale    = target_w / orig_w
    target_h = int(orig_h * scale)
    map_img  = cv2.resize(mapper.map_img_original, (target_w, target_h),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    for roi in mapper.rois:
        sc    = (roi["contour"].astype(float) * scale).astype(np.int32)
        color = (0, 200, 0) if mapper.find_points_in_roi(merged).get(roi["id"], False) else (60, 60, 200)
        cv2.polylines(map_img, [sc], True, color, 1, cv2.LINE_AA)

    for p in merged:
        u, v  = int(p["map_px"][0] * scale), int(p["map_px"][1] * scale)
        face  = p.get("face_name", "Unknown")
        known = face != "Unknown"
        dot_c = (0, 220, 100) if known else (0, 180, 255)
        cv2.circle(map_img, (u, v), 5, (0, 80, 0) if known else (0, 60, 140), -1, cv2.LINE_AA)
        cv2.circle(map_img, (u, v), 4, dot_c, -1, cv2.LINE_AA)
        cv2.putText(map_img, face if known else f"#{p['point_id']}",
                    (u + 6, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, dot_c, 1, cv2.LINE_AA)

    cv2.rectangle(map_img, (0, 0), (target_w, 30), (20, 20, 20), -1)
    cv2.putText(map_img, f"Floor {floor_num}F  |  {len(merged)} person(s)",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return map_img


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def filter_cameras(cameras, spec):
    tokens = [t.strip().lower() for t in spec.split(',') if t.strip()]
    result, seen = [], set()
    for tok in tokens:
        for cam in cameras:
            cid = str(cam.get('id', '')).lower()
            cnm = str(cam.get('name', '')).lower()
            if tok in cid or tok in cnm or cid in tok:
                key = cam.get('id')
                if key not in seen:
                    seen.add(key); result.append(cam)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Calibration Tuner — 1 camera tại 1 thời điểm",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Phím:
  Tab / N   camera tiếp theo
  P         camera trước
  S         lưu calibration camera hiện tại
  I         nhập số trực tiếp (popup dialog)
  R         reset về giá trị calibration gốc (lúc mở camera)
  Q / ESC   thoát
""",
    )
    parser.add_argument("--config_file", default="configs/Market/vit_transreid_stride.yml")
    parser.add_argument("--weights",     default="weights/vit_transreid_market.pth")
    parser.add_argument("--use_db",      action="store_true")
    parser.add_argument("--floors",      type=str, default=None)
    parser.add_argument("--db_host",     type=str, default=None)
    parser.add_argument("--db_port",     type=int, default=None)
    parser.add_argument("--db_name",     type=str, default=None)
    parser.add_argument("--cameras",     type=str, default=None,
                        help="Lọc danh sách camera cần tune (phân cách phẩy)")
    parser.add_argument("--list_cameras", action="store_true")
    parser.add_argument("--map_width",   type=int, default=1080)
    args = parser.parse_args()

    if args.db_host: os.environ['DB_HOST'] = args.db_host
    if args.db_port: os.environ['DB_PORT'] = str(args.db_port)
    if args.db_name: os.environ['DB_NAME'] = args.db_name

    from mct.core.camera_config import (
        initialize_maps, load_cameras_from_db, load_cameras_from_args,
        register_cameras_to_maps, FLAT_CALIB_DIR,
        _resolve_flat_calib_folder, _is_flat_office_layout,
    )

    # ── Load danh sách camera ─────────────────────────────────────────────────
    all_cameras = []
    if args.use_db:
        all_cameras = load_cameras_from_db(args)
    if not all_cameras:
        all_cameras = load_cameras_from_args(args)

    if args.cameras:
        all_cameras = filter_cameras(all_cameras, args.cameras)

    if args.list_cameras:
        print("\n" + "=" * 58)
        for i, cam in enumerate(all_cameras):
            print(f"  {i+1:<4} {cam.get('name',''):<25} {cam.get('id',''):<20} {cam.get('floor','')}")
        print("=" * 58)
        return

    if not all_cameras:
        print("❌ Không có camera nào. Dùng --use_db hoặc --cameras."); return

    # ── Build calib file paths per camera ─────────────────────────────────────
    flat = _is_flat_office_layout("image2map")
    cam_calib_paths = {}
    for idx, cam in enumerate(all_cameras):
        cam_id = cam['id']
        if flat:
            folder = _resolve_flat_calib_folder(cam, idx, "image2map")
            if folder:
                cam_calib_paths[cam_id] = (
                    os.path.join("image2map", FLAT_CALIB_DIR, folder, "extrinsic.yaml"),
                    os.path.join("image2map", FLAT_CALIB_DIR, folder, "intrinsic.yaml"),
                )
        else:
            fl = cam['floor']
            cam_calib_paths[cam_id] = (
                os.path.join("image2map", f"F{fl}", cam_id, "extrinsic.yaml"),
                os.path.join("image2map", f"F{fl}", cam_id, "intrinsic.yaml"),
            )

    # ── Load models (một lần) ─────────────────────────────────────────────────
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    from mct.reid.model           import setup_transreid, get_transforms
    from mct.reid.reid_index      import ReIDIndex
    from mct.face.detector        import setup_face_api
    from mct.face.indexer         import rebuild_face_index
    from mct.utils.file_utils     import monitor_face_directory
    from mct.core.stream          import ThreadedStream
    from mct.core.frame_processor import FrameProcessor
    from ultralytics import YOLO

    print("Loading TransReID...")
    reid_model     = setup_transreid(args.config_file, args.weights, device)
    reid_transform = get_transforms()

    print("Initializing Face API...")
    face_detector, face_recognizer, _, face_index, face_id_to_name = setup_face_api()

    faces_dir      = os.path.abspath("./API_Face/faces/")
    face_upd_queue = queue.Queue()
    face_lock      = threading.Lock()
    threading.Thread(target=monitor_face_directory,
                     args=(faces_dir, face_upd_queue, 10), daemon=True).start()

    _dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _yolo = YOLO('yolo26s_person_train16_v3.pt')
    _yolo.to(device)
    _yolo.predict(_dummy, classes=[3], verbose=False, device=device)
    yolo = [_yolo]   # FrameProcessor expects a list
    print("✅ YOLO ready")

    # ── Init maps (tất cả camera đều load calibration vào mapper) ────────────
    mappers         = initialize_maps("image2map")
    cam_id_to_floor = register_cameras_to_maps(all_cameras, mappers, "image2map")

    # Chỉ tune camera nào đã có calibration trong mapper
    tuneable = [cam for cam in all_cameras
                if any(cam['id'] in m.cameras for m in mappers.values())]
    if not tuneable:
        print("❌ Không có camera nào có calibration. Kiểm tra image2map/calib/")
        return

    print(f"\n📷 {len(tuneable)} camera có thể tune:")
    for i, cam in enumerate(tuneable):
        print(f"  {i+1}. {cam.get('name', cam['id'])}  ({cam['id']})")

    _orig_params: dict = {}   # cam_id → captured-at-open param dict

    # ── Map windows ───────────────────────────────────────────────────────────
    for floor_num, mapper in mappers.items():
        wn = f"Floor {floor_num}F Map"
        cv2.namedWindow(wn, cv2.WINDOW_NORMAL)
        mapper._load_map()
        mh, mw = mapper.map_img_original.shape[:2]
        cv2.resizeWindow(wn, args.map_width, int(args.map_width * mh / mw))

    CAM_WIN = "Camera Feed"
    cv2.namedWindow(CAM_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CAM_WIN, 640, 480)

    # ──────────────────────────────────────────────────────────────────────────
    # open_camera: đóng stream cũ, mở stream mới + tạo tune window + processor
    # ──────────────────────────────────────────────────────────────────────────
    state = {
        "stream":    None,
        "processor": None,
        "reid_idx":  ReIDIndex(),
        "cam_idx":   -1,       # index vào tuneable
        "cam_id":    None,
        "mapper":    None,
        "s2c":       {},       # stream_to_cam_id  {0: cam_id}
        "c2f":       {},       # cam_id_to_floor
        "latest":    None,
        "next_proc": 0.0,
    }

    def active_mapper(cam_id):
        for m in mappers.values():
            if cam_id in m.cameras:
                return m
        return None

    def open_camera(new_idx):
        # Đóng stream cũ
        if state["stream"] is not None:
            state["stream"].stop()
            state["stream"] = None

        cam         = tuneable[new_idx]
        cam_id      = cam['id']
        cam_name    = cam.get('name', cam_id)
        floor       = cam_id_to_floor.get(cam_id, 1)
        mapper      = active_mapper(cam_id)

        # Mở stream mới
        stream = ThreadedStream(cam['url'])
        status = "✅" if stream.status else "❌"
        print(f"\n{status} [{new_idx+1}/{len(tuneable)}] {cam_name}  ({cam_id})")

        s2c = {0: cam_id}
        c2f = {cam_id: floor}

        reid_idx = ReIDIndex()
        processor = FrameProcessor(
            yolo=yolo,
            yolo_person_class=3,
            reid_model=reid_model,
            reid_transform=reid_transform,
            device=device,
            face_detector=face_detector,
            face_recognizer=face_recognizer,
            face_resources_lock=face_lock,
            reid_index=reid_idx,
            cam_id_to_floor=c2f,
            stream_to_cam_id=s2c,
            stream_to_cam_info={0: cam},
        )
        processor.set_face_resources(face_index, face_id_to_name)
        processor.classify_z_fn    = classify_z
        processor.classify_name_fn = classify_name

        # Tune window
        label = f"{cam_name}  ({cam_id})  [{new_idx+1}/{len(tuneable)}]"
        create_calib_window(mapper, cam_id, label)
        if cam_id not in _orig_params:
            _orig_params[cam_id] = _capture_calib_values(mapper, cam_id)

        # Update state
        state.update({
            "stream":      stream,
            "processor":   processor,
            "reid_idx":    reid_idx,
            "cam_idx":     new_idx,
            "cam_id":      cam_id,
            "mapper":      mapper,
            "s2c":         s2c,
            "c2f":         c2f,
            "latest":      None,
            "next_proc":   time.time(),
            "orig_params": _orig_params[cam_id],
        })

    # Mở camera đầu tiên
    open_camera(0)

    target_fps  = float(os.getenv("MCT_TARGET_FPS",  "9"))
    process_fps = float(os.getenv("MCT_PROCESS_FPS", str(target_fps)))

    print("\n🔧 Calibration Tuner running.")
    print("   Tab/N=next  P=prev  S=save  I=nhập số  R=reset  Q=quit\n")

    try:
        while True:
            loop_t = time.time()

            cam_id    = state["cam_id"]
            mapper    = state["mapper"]
            processor = state["processor"]
            reid_idx  = state["reid_idx"]
            s2c       = state["s2c"]
            c2f       = state["c2f"]
            cam_idx   = state["cam_idx"]

            # ── Refresh tune window ───────────────────────────────────────────
            cam      = tuneable[cam_idx]
            cam_name = cam.get('name', cam_id)
            label    = f"{cam_name}  ({cam_id})  [{cam_idx+1}/{len(tuneable)}]"
            refresh_calib_window(mapper, cam_id, label)

            # ── Face index reload ─────────────────────────────────────────────
            if not face_upd_queue.empty():
                try:
                    if face_upd_queue.get_nowait() == 'reload_faces':
                        _, ni, nn = rebuild_face_index(face_detector, face_recognizer, faces_dir)
                        with face_lock:
                            face_index = ni; face_id_to_name = nn
                        processor.set_face_resources(ni, nn)
                except queue.Empty:
                    pass

            # ── Đọc frame ────────────────────────────────────────────────────
            ret, frame = state["stream"].read()
            raw = frame.copy() if (ret and frame is not None) else None

            # ── Xử lý ────────────────────────────────────────────────────────
            if raw is not None and time.time() >= state["next_proc"]:
                result = processor.process_camera_batch([(0, raw)], batch_id=0)
                state["latest"] = result.get(0)
                state["next_proc"] = time.time() + (1.0 / process_fps if process_fps > 0 else 0)

            # ── Hiển thị camera ───────────────────────────────────────────────
            disp = state["latest"]
            if disp is not None:
                h0, w0 = disp.shape[:2]
                cv2.resizeWindow(CAM_WIN, w0, h0)
                cv2.imshow(CAM_WIN, disp)
            else:
                ph = np.full((480, 640, 3), (20, 20, 20), dtype=np.uint8)
                cv2.putText(ph, f"NO SIGNAL — {cam_name}", (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 200), 2)
                cv2.imshow(CAM_WIN, ph)

            # ── Hiển thị map ──────────────────────────────────────────────────
            floor_num = c2f.get(cam_id, 1)
            if floor_num in mappers:
                map_img = render_map(mappers[floor_num], processor.confirmed_tracks,
                                     s2c, c2f, reid_idx, floor_num, args.map_width)
                cv2.imshow(f"Floor {floor_num}F Map", map_img)

            # ── Phím ─────────────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
                break

            elif key in (ord('\t'), ord('n'), ord('N')):   # Tab / N: next
                open_camera((cam_idx + 1) % len(tuneable))

            elif key in (ord('p'), ord('P')):              # P: prev
                open_camera((cam_idx - 1) % len(tuneable))

            elif key in (ord('s'), ord('S')):              # S: save
                if cam_id in cam_calib_paths:
                    save_calib(mapper, cam_id, *cam_calib_paths[cam_id])
                else:
                    print(f"⚠️  Không tìm thấy yaml path cho {cam_id}")

            elif key in (ord('r'), ord('R')):              # R: reset về giá trị gốc
                orig = state.get("orig_params", {})
                for p, v in orig.items():
                    set_calib_trackbar(p, v)
                print("↩  Reset về giá trị calibration gốc")

            elif key in (ord('i'), ord('I')):              # I: nhập số trực tiếp
                ask_value_dialog(state.get("orig_params"))

            sleep_t = max(0.0, 1.0 / target_fps - (time.time() - loop_t))
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    finally:
        if state["stream"]:
            state["stream"].stop()
        cv2.destroyAllWindows()
        print("✅ Done.")


if __name__ == "__main__":
    main()
