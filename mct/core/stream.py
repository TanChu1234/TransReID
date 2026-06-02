"""
Threaded RTSP stream reader for MCT system.
"""
import cv2
import time
import threading


class ThreadedStream:
    """Thread-safe RTSP/video stream reader."""
    
    def __init__(self, src):
        self.src     = src
        self.capture = self._open()
        self.lock    = threading.Lock()
        self.frame   = None
        self.status  = False
        self.stopped = False

        if self.capture.isOpened():
            self.status = True
            try:
                self.status, self.frame = self.capture.read()
            except Exception:
                pass

        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
        # Chỉ giữ 1 frame trong buffer — giảm RAM, tránh OOM
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def update(self):
        """Continuously read frames in background thread."""
        while not self.stopped:
            if not self.capture.isOpened():
                time.sleep(1.0)
                continue
            try:
                status, frame = self.capture.read()
                with self.lock:
                    self.status = status
                    self.frame  = frame if status else self.frame
                if not status:
                    time.sleep(0.1)
            except (cv2.error, MemoryError, Exception):
                # OOM hoặc lỗi decode — bỏ qua frame này, không crash thread
                time.sleep(0.1)

    def read(self):
        """Return the latest frame (thread-safe)."""
        with self.lock:
            return self.status, self.frame if self.frame is not None else None

    def stop(self):
        """Stop the stream and release resources."""
        self.stopped = True
        self.thread.join()
        self.capture.release()
