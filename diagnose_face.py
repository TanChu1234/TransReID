#!/usr/bin/env python3
"""
Chẩn đoán hệ thống nhận diện khuôn mặt.
Chạy: python diagnose_face.py [--image path/to/test.jpg | --rtsp <url>]
"""
import os, sys, argparse
import cv2, numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image2map'))
sys.path.append(os.path.join(os.getcwd(), 'API_Face'))

from API_Face.load_model import load_model
from API_Face.c.cConst import Const
from API_Face.service.processing import build_targets, _detect_with_retry

DET       = os.path.abspath("./API_Face/weights/det_10g.onnx")
REC       = os.path.abspath("./API_Face/weights/w600k_r50.onnx")
FACES_DIR = os.path.abspath("./API_Face/faces/")

Const.det_weight = DET
Const.rec_weight = REC
Const.faces_dir  = FACES_DIR


def upscale_face(frame, bbox, kps, target=112):
    """Crop + upscale khuôn mặt nhỏ để ArcFace nhận ảnh chất lượng cao hơn."""
    x1, y1, x2, y2 = bbox[:4].astype(int)
    face_w = max(x2 - x1, 1)
    face_h = max(y2 - y1, 1)
    if face_w >= target and face_h >= target:
        return frame, kps
    h, w  = frame.shape[:2]
    pad   = max(face_w, face_h) // 3
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop  = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return frame, kps
    scale    = target / max(face_w, face_h)
    new_w    = max(int((cx2 - cx1) * scale), 1)
    new_h    = max(int((cy2 - cy1) * scale), 1)
    face_img = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    kps_adj  = (kps - np.array([cx1, cy1], dtype=np.float32)) * scale
    return face_img, kps_adj


# ── 1. Load models ─────────────────────────────────────────────────────────────
print("Loading models...")
detector, recognizer = load_model(DET, REC, conf_thres=Const.confidence_thresh, use_gpu=True)
print("✅ Models loaded\n")


# ── 2. Kiểm tra ảnh tham chiếu — dùng retry threshold ─────────────────────────
print("=" * 60)
print("BƯỚC 1: Kiểm tra ảnh tham chiếu trong faces/")
print("=" * 60)

ok_count = skip_count = 0
for folder in sorted(os.listdir(FACES_DIR)):
    folder_path = os.path.join(FACES_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    for fname in sorted(os.listdir(folder_path)):
        fpath = os.path.join(folder_path, fname)
        img = cv2.imdecode(np.fromfile(fpath, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  ❌ Không đọc được: {fpath}")
            skip_count += 1
            continue
        _, kpss = _detect_with_retry(detector, img, max_num=1)
        if kpss is None or len(kpss) == 0:
            print(f"  ⚠️  Không detect khuôn mặt (đã thử 3 threshold): "
                  f"{folder}/{fname}  (size={img.shape[1]}x{img.shape[0]})")
            skip_count += 1
        else:
            ok_count += 1

print(f"\nKết quả: {ok_count} ảnh OK, {skip_count} ảnh bị bỏ qua")
if ok_count == 0:
    print("🚨 Không có ảnh nào build được embedding!")
    sys.exit(1)


# ── 3. Build FAISS index ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BƯỚC 2: Build FAISS index")
print("=" * 60)
import faiss

face_targets = build_targets(detector, recognizer, FACES_DIR)
print(f"Tổng embedding đã build: {len(face_targets)}")

embeddings   = np.vstack([e for e, _ in face_targets]).astype(np.float32)
face_id2name = {i: n for i, (_, n) in enumerate(face_targets)}
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)


# ── 4. Lấy ảnh test ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--image", default=None)
parser.add_argument("--rtsp",  default=None)
args = parser.parse_args()

test_frame = None
if args.image and os.path.exists(args.image):
    test_frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    print(f"\nDùng ảnh test: {args.image}")
elif args.rtsp:
    print(f"\nLấy frame từ RTSP: {args.rtsp}")
    cap = cv2.VideoCapture(args.rtsp, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(15):
        ret, test_frame = cap.read()
    cap.release()
    if not ret or test_frame is None:
        print("❌ Không lấy được frame từ RTSP")
        sys.exit(1)

if test_frame is None:
    print("\n⚠️  Không có ảnh test — dùng --image hoặc --rtsp")
    sys.exit(0)


# ── 5. Detect + recognize (có upscale) ────────────────────────────────────────
print("\n" + "=" * 60)
print("BƯỚC 3: Nhận diện trên ảnh test")
print("=" * 60)

print(f"Frame size: {test_frame.shape[1]}x{test_frame.shape[0]}")

# Thử detect với threshold giảm dần
bboxes, kpss = None, None
for thresh in (0.5, 0.35, 0.2, 0.1):
    orig = detector.conf_thres
    detector.conf_thres = thresh
    bboxes, kpss = detector.detect(test_frame, max_num=0)
    detector.conf_thres = orig
    n = len(bboxes) if bboxes is not None else 0
    if n > 0:
        print(f"Detect được {n} mặt tại threshold={thresh}")
        break
    print(f"  threshold={thresh}: 0 mặt")

n_faces = len(bboxes) if bboxes is not None else 0
if n_faces == 0:
    print("\n❌ Không detect được mặt dù đã thử đến threshold=0.1")
    print("   Có thể: không có người trong frame, ảnh quá tối, hoặc khuôn mặt quá nhỏ/bị che.")
    sys.exit(1)

os.makedirs("diagnose_faces", exist_ok=True)

for i, (bbox, kps) in enumerate(zip(bboxes, kpss)):
    face_w = int(bbox[2] - bbox[0])
    face_h = int(bbox[3] - bbox[1])

    # Crop + upscale khuôn mặt
    face_img, kps_adj = upscale_face(test_frame, bbox, kps, target=112)
    upscaled = face_img.shape[1] != test_frame.shape[1]

    # Lưu crop khuôn mặt
    face_path = os.path.abspath(f"diagnose_faces/face_{i+1}_{face_w}x{face_h}.jpg")
    cv2.imwrite(face_path, face_img)

    emb = recognizer(face_img, kps_adj).reshape(1, -1).astype(np.float32)
    faiss.normalize_L2(emb)
    D, I = index.search(emb, k=3)

    upscale_tag = f" → {face_img.shape[1]}×{face_img.shape[0]}" if upscaled else ""
    print(f"\n  Mặt #{i+1}  det_score={bbox[4]:.3f}  face={face_w}×{face_h}{upscale_tag}  → {face_path}")
    for rank, (sim, idx) in enumerate(zip(D[0], I[0])):
        name = face_id2name.get(int(idx), "?")
        flag = "✅ MATCH" if sim > Const.similarity_thresh else "❌ dưới ngưỡng"
        print(f"    Top-{rank+1}: {name:30s}  sim={sim:.4f}  {flag}")

    best_sim  = float(D[0][0])
    best_name = face_id2name.get(int(I[0][0]), "Unknown") if best_sim > Const.similarity_thresh else "Unknown"
    print(f"  → Kết quả: {best_name}  (ngưỡng = {Const.similarity_thresh})")

print()
print("Nếu sim đều < 0.15 : người trong frame không có trong database")
print("Nếu sim trong 0.15-0.3: góc camera vs ảnh thẻ quá khác → thêm ảnh chụp từ góc cao")
print("Nếu sim > 0.3 nhưng < 0.35: hạ similarity_thresh = 0.25 trong cConst.py")
