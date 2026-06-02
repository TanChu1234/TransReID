"""
Cache embedding khuôn mặt ra file .npz để tránh rebuild mỗi lần khởi động.

Cache bị vô hiệu hoá tự động khi thư mục faces/ thay đổi
(thêm/xoá/sửa ảnh).
"""
import os
import hashlib
import numpy as np


CACHE_FILE = os.path.abspath("./API_Face/.face_embeddings_cache.npz")


def _fingerprint(faces_dir: str) -> str:
    """
    Tạo fingerprint của thư mục faces/ dựa trên tên file + mtime + size.
    Thay đổi bất kỳ file nào → fingerprint thay đổi → cache miss.
    """
    entries = []
    for root, dirs, files in os.walk(faces_dir):
        dirs.sort()
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            try:
                st = os.stat(fpath)
                entries.append(f"{fpath}|{st.st_size}|{st.st_mtime:.3f}")
            except OSError:
                entries.append(fpath)
    return hashlib.md5("\n".join(entries).encode()).hexdigest()


def load(faces_dir: str, cache_path: str = CACHE_FILE):
    """
    Tải embeddings từ cache nếu còn hợp lệ.

    Returns:
        (embeddings_np, names_list) nếu cache hợp lệ
        None nếu cache không tồn tại hoặc đã cũ
    """
    if not os.path.exists(cache_path):
        return None

    try:
        data = np.load(cache_path, allow_pickle=True)
        if data["fingerprint"].item() != _fingerprint(faces_dir):
            print("🔄 Face cache outdated — rebuilding...")
            return None
        embeddings = data["embeddings"]   # shape (N, 512)
        names      = data["names"].tolist()
        print(f"✅ Loaded {len(names)} face embeddings from cache")
        return embeddings, names
    except Exception as e:
        print(f"⚠️  Cache load failed ({e}) — rebuilding...")
        return None


def save(faces_dir: str, embeddings: np.ndarray, names: list,
         cache_path: str = CACHE_FILE):
    """Lưu embeddings + fingerprint ra file cache."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings  = embeddings.astype(np.float32),
        names       = np.array(names, dtype=object),
        fingerprint = np.array(_fingerprint(faces_dir)),
    )
    print(f"💾 Face embeddings cached → {cache_path}")
