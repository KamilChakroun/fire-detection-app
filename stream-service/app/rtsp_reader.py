import cv2
import queue
import threading

class RTSPReader:
    def __init__(self, url, maxsize=100):
        self.url = url
        self.cap = cv2.VideoCapture(url)
        self.q = queue.Queue(maxsize=maxsize)

    def start(self):
        t = threading.Thread(target=self._reader, daemon=True)
        t.start()
        return self.q

    def _reader(self):
        frame_id = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
            _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            self.q.put({"frame_id": frame_id, "image": buffer.tobytes()})
            frame_id += 1
