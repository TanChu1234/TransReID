class Const:
    """Runtime configuration shared by the standalone face app and MCT face module."""

    # Model resources
    det_weight = "./weights/det_10g.onnx"
    rec_weight = "./weights/w600k_r50.onnx"
    faces_dir = "./faces/"

    # Camera sources for standalone API_Face/app_run.py.
    # Add every RTSP URL you want to run here; app_run.py will spawn one process per entry.
    camera_sources = [
        "rtsp://developer:Inf2026T1@10.29.98.57:554/cam/realmonitor?channel=1&subtype=00",
        "rtsp://developer:Inf2026T1@10.29.98.58:554/cam/realmonitor?channel=1&subtype=00",
        "rtsp://developer:Inf2026T1@10.29.98.59:554/cam/realmonitor?channel=1&subtype=00",
        "rtsp://developer:Inf2026T1@10.29.98.60:554/cam/realmonitor?channel=1&subtype=00",

    ]
    # Legacy aliases kept for backward compatibility with older code.
    source = camera_sources[0]
    source1 = camera_sources[1]

    # Detection / recognition tuning
    # Lower detector confidence helps SCRFD keep smaller or partially visible faces.
    confidence_thresh = 0.4
    # Slightly lower similarity threshold improves recall, but still keeps some separation.
    similarity_thresh = 0.35
    # 0 means "no explicit cap" in SCRFD.detect().
    max_num = 0
    # Standalone app only: process every 2nd frame to improve recall without maxing the CPU.
    max_frame = 2

    # MongoDB for standalone API_Face logging
    connection_string = "mongodb://chamcong.opms.tech:27257"
    client = "AttOBD"
    db = "MccAttLog"
