import os
from typing import List, Tuple

import cv2
import numpy as np


def _detect_with_retry(detector, image, max_num: int = 1):
    """
    Thử detect khuôn mặt với threshold giảm dần.
    Trả về (bboxes, kpss) của lần detect đầu tiên thành công, hoặc (None, None).
    """
    for thresh in (0.5, 0.35, 0.2):
        orig = detector.conf_thres
        detector.conf_thres = thresh
        bboxes, kpss = detector.detect(image, max_num=max_num)
        detector.conf_thres = orig
        if kpss is not None and len(kpss) > 0:
            return bboxes, kpss
    return None, None


def _crop_and_upscale(image: np.ndarray, bbox, kps: np.ndarray,
                      target: int = 112, pad_ratio: float = 0.4):
    """
    Crop vùng mặt (có padding) rồi upscale về ≥ target px.
    Trả về (face_img, adjusted_kps).

    Áp dụng cho CẢ ảnh tham chiếu lẫn frame camera để đảm bảo
    embedding được extract theo cùng một cách.
    """
    x1, y1, x2, y2 = (int(v) for v in bbox[:4])
    face_w = max(x2 - x1, 1)
    face_h = max(y2 - y1, 1)

    h, w = image.shape[:2]
    pad  = int(max(face_w, face_h) * pad_ratio)
    cx1  = max(0, x1 - pad)
    cy1  = max(0, y1 - pad)
    cx2  = min(w, x2 + pad)
    cy2  = min(h, y2 + pad)

    crop = image[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return image, kps

    kps_adj = (kps - np.array([cx1, cy1], dtype=np.float32)).copy()

    # Upscale nếu crop nhỏ hơn target
    ch, cw = crop.shape[:2]
    if ch < target or cw < target:
        scale    = target / max(ch, cw)
        new_w    = max(int(cw * scale), 1)
        new_h    = max(int(ch * scale), 1)
        crop     = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        kps_adj  = kps_adj * scale

    return crop, kps_adj


def build_targets(detector, recognizer, faces_dir) -> List[Tuple[np.ndarray, str]]:
    """
    Build known-face embeddings from the faces directory.
    Mỗi ảnh được crop + pad + upscale giống cách xử lý frame camera
    để embedding tham chiếu nhất quán với embedding truy vấn.
    """
    targets = []

    if not os.path.isdir(faces_dir):
        return targets

    for foldername in sorted(os.listdir(faces_dir)):
        folder_path = os.path.join(faces_dir, foldername)
        if not os.path.isdir(folder_path):
            continue

        for filename in sorted(os.listdir(folder_path)):
            image_path = os.path.join(folder_path, filename)
            if not os.path.isfile(image_path):
                continue

            image = cv2.imdecode(
                np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                print(f"Failed to load image: {image_path}")
                continue

            bboxes, kpss = _detect_with_retry(detector, image, max_num=1)
            if kpss is None:
                print(f"  ⚠️  Không detect khuôn mặt (đã thử 3 threshold): "
                      f"{foldername}/{filename}  (size={image.shape[1]}x{image.shape[0]})")
                continue

            # Crop + pad + upscale — nhất quán với luồng camera
            face_img, kps_adj = _crop_and_upscale(image, bboxes[0], kpss[0])
            embedding = recognizer(face_img, kps_adj)
            targets.append((embedding, foldername))

    return targets
