import numpy as np

from typing import List, Tuple
from models import SCRFD, ArcFace
from face_utils.helpers import compute_similarity, draw_bbox_info
from datetime import datetime, timezone, timedelta
from face_utils.utils import remove_expired_names
from service.db_processor import log_to_mongo_if_not_in_json


def frame_processor(
    frame: np.ndarray,
    detector: SCRFD,
    recognizer: ArcFace,
    targets: List[Tuple[np.ndarray, str]],
    colors: dict,
    collection,
    var,
    name_camera,
    log_obj,
    path_logs,

) -> np.ndarray:
    remove_expired_names(path_logs)

    bboxes, kpss = detector.detect(frame, var.max_num)
    for bbox, kps in zip(bboxes, kpss):
        *bbox, _ = bbox.astype(np.int32)
        embedding = recognizer(frame, kps)

        max_similarity = 0
        best_match_name = "Unknown"
        for target, name in targets:
            similarity = compute_similarity(target, embedding)
            if similarity > max_similarity and similarity > var.similarity_thresh:
                max_similarity = similarity
                best_match_name = name

        vn_tz = timezone(timedelta(hours=7))
        current_datetime = datetime.now(vn_tz)
        if best_match_name != "Unknown":
            print(f"Nhận diện: {best_match_name} vào ngày {current_datetime}")
            log_obj.info(f"Nhận diện: {best_match_name} vào ngày {current_datetime}")
            color = colors[best_match_name]
            draw_bbox_info(frame, bbox, similarity=max_similarity, name=best_match_name, color=color)

            try:
                log_to_mongo_if_not_in_json(best_match_name, current_datetime, collection, name_camera, path_logs)
            except Exception as e:
                error_msg = f"Lỗi khi xử lý log_to_mongo_if_not_in_json: {str(e)}"
                print(error_msg)
        
    return frame

