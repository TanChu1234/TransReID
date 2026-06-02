"""
Face index rebuilding utility.
Called when faces directory changes at runtime.
Cập nhật cache sau khi rebuild.
"""
import numpy as np


def rebuild_face_index(detector, recognizer, faces_dir):
    """
    Rebuild face targets and FAISS index.
    Lưu cache mới sau khi rebuild xong.

    Returns:
        face_targets, face_index, face_id_to_name
    """
    import faiss
    from API_Face.service.processing import build_targets
    from .cache import save as cache_save

    print("🔄 Rebuilding face targets and FAISS index...")

    face_targets = build_targets(detector, recognizer, faces_dir)
    print(f"   ✅ Loaded {len(face_targets)} known faces")

    if not face_targets:
        print("   ⚠️ No faces loaded")
        return [], None, {}

    embeddings_np   = np.vstack([e for e, _ in face_targets]).astype(np.float32)
    names           = [n for _, n in face_targets]
    face_id_to_name = {i: n for i, n in enumerate(names)}

    # Lưu cache mới
    cache_save(faces_dir, embeddings_np, names)

    faiss.normalize_L2(embeddings_np)
    face_index = faiss.IndexFlatIP(embeddings_np.shape[1])
    face_index.add(embeddings_np)

    print(f"   ✅ FAISS index rebuilt: {len(face_id_to_name)} faces")
    return face_targets, face_index, face_id_to_name
