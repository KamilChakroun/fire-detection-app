from fastapi import FastAPI
from .rtsp_reader import RTSPReader
from .producer import FrameProducer
import threading, time

app = FastAPI(title="Stream Service")

RTSP_URL = "rtsp://your_camera_or_test_stream"
reader = RTSPReader(RTSP_URL)
producer = FrameProducer()

def stream_loop():
    q = reader.start()
    while True:
        frame_data = q.get()
        producer.send(frame_data)

@app.on_event("startup")
def startup_event():
    t = threading.Thread(target=stream_loop, daemon=True)
    t.start()

@app.get("/")
def root():
    return {"status": "streaming"}
