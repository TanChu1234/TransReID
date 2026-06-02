"""
Face detection and recognition using SCRFD + ArcFace + FAISS.
"""
import os
import cv2
import numpy as np


def setup_face_api():
    """
    Initialize Face API models and targets with FAISS index.
    Adjusts paths since we are running from project root.
    
    Returns:
        detector: SCRFD face detector
        recognizer: ArcFace recognizer
        face_targets: List of (embedding, name) tuples
        face_index: FAISS index for fast face matching
        face_id_to_name: Dict mapping FAISS ID to name
    """
    import faiss
    from API_Face.load_model import load_model
    from API_Face.c.cConst import Const
    from API_Face.service.processing import build_targets
    
    print("Setting up Face API...")
    
    det_weight_path = os.path.abspath("./API_Face/weights/det_10g.onnx")
    rec_weight_path = os.path.abspath("./API_Face/weights/w600k_r50.onnx")
    faces_dir_path = os.path.abspath("./API_Face/faces/")
    
    if not os.path.exists(det_weight_path):
        print(f"❌ Error: Face detection weights not found at {det_weight_path}")
        raise FileNotFoundError(f"Missing weights: {det_weight_path}")
    if not os.path.exists(rec_weight_path):
        print(f"❌ Error: Face recognition weights not found at {rec_weight_path}")
        raise FileNotFoundError(f"Missing weights: {rec_weight_path}")
    
    print(f"✅ Found Face weights at: {det_weight_path}")
    
    # Update Const class with correct paths
    Const.det_weight = det_weight_path
    Const.rec_weight = rec_weight_path
    Const.faces_dir = faces_dir_path

    # Load models (GPU with auto-fallback to CPU)
    detector, recognizer = load_model(
        det_weight=det_weight_path,
        rec_weight=rec_weight_path,
        conf_thres=Const.confidence_thresh,
        use_gpu=True
    )
    
    # Thử load từ cache trước, rebuild nếu cache cũ/không tồn tại
    from .cache import load as cache_load, save as cache_save
    cached = cache_load(faces_dir_path)
    if cached:
        embeddings_np, names = cached
        face_targets = list(zip(embeddings_np, names))
    else:
        print(f"Loading known faces from {faces_dir_path}...")
        face_targets = build_targets(detector, recognizer, faces_dir_path)
        print(f"✅ Loaded {len(face_targets)} known faces.")
        if not face_targets:
            print("⚠️ No faces loaded, skipping FAISS index creation")
            return detector, recognizer, [], None, {}
        embeddings_np = np.vstack([e for e, _ in face_targets]).astype(np.float32)
        names         = [n for _, n in face_targets]
        cache_save(faces_dir_path, embeddings_np, names)

    if len(face_targets) == 0:
        return detector, recognizer, [], None, {}

    face_id_to_name = {i: n for i, n in enumerate(names)}

    faiss.normalize_L2(embeddings_np)
    face_index = faiss.IndexFlatIP(embeddings_np.shape[1])
    face_index.add(embeddings_np)
    print(f"✅ FAISS face index ready: {len(face_id_to_name)} faces")

    return detector, recognizer, face_targets, face_index, face_id_to_name


def _upscale_face(frame: np.ndarray, box: np.ndarray,
                  kps: np.ndarray, target: int = 112) -> tuple:
    """Crop + pad + upscale — dùng chung logic với build_targets."""
    from API_Face.service.processing import _crop_and_upscale
    return _crop_and_upscale(frame, box, kps, target=target, pad_ratio=0.4)


def _save_face_capture(save_dir: str, cam_name: str, face_crop: np.ndarray,
                       box: np.ndarray, best_name: str, sim: float,
                       face_img_for_align: np.ndarray = None,
                       kps_adj: np.ndarray = None,
                       faces_ref_dir: str = None) -> None:
    """
    Lưu ảnh so sánh 3 cột:
      [Camera crop] | [ArcFace aligned 112x112] | [Ảnh tham chiếu]
    """
    import time, glob
    os.makedirs(save_dir, exist_ok=True)

    SIZE = 160

    # ── Cột 1: crop từ camera ────────────────────────────────────────────────
    cam_tile = cv2.resize(face_crop, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)

    # ── Cột 2: aligned 112×112 mà ArcFace thực sự xử lý ─────────────────────
    aligned_tile = np.full((SIZE, SIZE, 3), (30, 30, 30), dtype=np.uint8)
    src_for_align = face_img_for_align if face_img_for_align is not None else face_crop
    if kps_adj is not None:
        try:
            from API_Face.face_utils.helpers import norm_crop_image
            aligned = norm_crop_image(src_for_align, kps_adj)   # 112×112
            aligned_tile = cv2.resize(aligned, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        except Exception:
            pass

    # ── Cột 3: ảnh tham chiếu tốt nhất ──────────────────────────────────────
    ref_tile = np.full((SIZE, SIZE, 3), (40, 40, 40), dtype=np.uint8)
    if best_name != "Unknown" and faces_ref_dir:
        person_dir = os.path.join(faces_ref_dir, best_name)
        if os.path.isdir(person_dir):
            ref_files = sorted(
                f for f in os.listdir(person_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            )
            if ref_files:
                raw = cv2.imdecode(
                    np.fromfile(os.path.join(person_dir, ref_files[0]), dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )
                if raw is not None:
                    ref_tile = cv2.resize(raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    # ── Ghép 3 cột + header ──────────────────────────────────────────────────
    gap    = np.full((SIZE, 4, 3), (20, 20, 20), dtype=np.uint8)
    canvas = np.hstack([cam_tile, gap, aligned_tile, gap, ref_tile])
    W      = canvas.shape[1]
    H_BAR  = 28
    bar    = np.full((H_BAR, W, 3), (15, 15, 15), dtype=np.uint8)
    col_w  = SIZE + 4
    cv2.putText(bar, f"Camera {int(box[2]-box[0])}x{int(box[3]-box[1])}",
                (2, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
    cv2.putText(bar, "ArcFace input",
                (col_w + 2, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
    sim_color = (0, 200, 80) if sim >= 0.3 else (0, 130, 230) if sim >= 0.2 else (80, 80, 200)
    cv2.putText(bar, f"{best_name}  sim={sim:.3f}",
                (col_w * 2 + 2, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, sim_color, 1)
    out = np.vstack([bar, canvas])

    ts    = time.strftime("%H%M%S") + f"_{int(time.time()*100)%100:02d}"
    fname = f"{ts}_{cam_name}_{best_name}_sim{sim:.2f}_{int(box[2]-box[0])}x{int(box[3]-box[1])}.jpg"
    cv2.imwrite(os.path.join(save_dir, fname), out)

    # Giữ tối đa 500 ảnh — xóa ảnh cũ nhất
    files = sorted(glob.glob(os.path.join(save_dir, "*.jpg")))
    for old in files[:-500]:
        try:
            os.remove(old)
        except OSError:
            pass


def run_face_recognition(frame, detector, recognizer, face_index, face_id_to_name,
                         save_dir: str = None, cam_name: str = "",
                         faces_ref_dir: str = None):
    """
    Detect and recognize faces using FAISS for fast matching.
    
    Args:
        frame: Input frame (BGR numpy array)
        detector: SCRFD detector
        recognizer: ArcFace recognizer
        face_index: FAISS index for face embeddings
        face_id_to_name: Dict mapping FAISS ID to name
    
    Returns: 
        List of dicts {'box': [x1,y1,x2,y2], 'name': str, 'sim_score': float, 'det_score': float}
    """
    from API_Face.c.cConst import Const
    
    import faiss as _faiss

    results    = []
    MIN_FACE_PX = int(os.getenv("MCT_MIN_FACE_PX", "30"))

    # Retry threshold giảm dần (giống diagnose_face.py)
    bboxes, kpss = None, None
    for thresh in (Const.confidence_thresh, 0.35, 0.2):
        orig = detector.conf_thres
        detector.conf_thres = thresh
        bboxes, kpss = detector.detect(frame, max_num=Const.max_num)
        detector.conf_thres = orig
        if bboxes is not None and len(bboxes) > 0:
            break

    if bboxes is None or len(bboxes) == 0:
        return results

    for bbox, kps in zip(bboxes, kpss):
        box       = bbox[:4].astype(np.int32)
        det_score = float(bbox[4])
        face_w    = int(box[2] - box[0])
        face_h    = int(box[3] - box[1])

        # Bỏ qua khuôn mặt quá nhỏ (landmark không đáng tin)
        if face_w < MIN_FACE_PX or face_h < MIN_FACE_PX:
            results.append({'box': box, 'name': "Unknown",
                            'sim_score': 0.0, 'det_score': det_score})
            continue

        # Upscale nếu nhỏ hơn 112px (giống diagnose_face.py)
        face_img, kps_adj = _upscale_face(frame, box, kps, target=112)
        embedding = recognizer(face_img, kps_adj)

        max_similarity  = 0.0
        best_match_name = "Unknown"

        if face_index is not None and face_index.ntotal > 0:
            # FAISS search (giống diagnose_face.py)
            emb_norm = embedding.reshape(1, -1).astype(np.float32)
            _faiss.normalize_L2(emb_norm)
            D, I = face_index.search(emb_norm, k=1)
            max_similarity = float(D[0][0])
            if max_similarity > Const.similarity_thresh:
                best_match_name = face_id_to_name.get(int(I[0][0]), "Unknown")
                
        # Lưu ảnh so sánh nếu được bật
        # face_img + kps_adj: input thực của ArcFace (upscaled nếu face nhỏ)
        # crop gốc từ frame dùng cho cột "Camera"
        if save_dir and face_w >= MIN_FACE_PX:
            x1, y1, x2, y2 = box
            h0, w0 = frame.shape[:2]
            raw_crop = frame[max(0,y1):min(h0,y2), max(0,x1):min(w0,x2)]
            if raw_crop.size > 0:
                _save_face_capture(save_dir, cam_name, raw_crop, box,
                                   best_match_name, max_similarity,
                                   face_img_for_align=face_img,
                                   kps_adj=kps_adj,
                                   faces_ref_dir=faces_ref_dir)

        results.append({
            'box': box,
            'name': best_match_name,
            'sim_score': max_similarity,
            'det_score': det_score
        })

    return results
