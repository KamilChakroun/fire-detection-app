from fastapi import FastAPI
from .consumer import FrameConsumer
from .producer import LabeledProducer
from .detector import detect_fire
import threading

app = FastAPI(title="CLIP Detection Service")

consumer = FrameConsumer()
producer = LabeledProducer()

def consume_and_detect():
    for msg in consumer.get_messages():
        label = "fire" if detect_fire(msg["image"]) else "no_fire"
        result = {
            "frame_id": msg["frame_id"],
            "label": label,
            "image": msg["image"]
        }
        producer.send(result)

@app.on_event("startup")
def startup_event():
    t = threading.Thread(target=consume_and_detect, daemon=True)
    t.start()

@app.get("/")
def root():
    return {"status": "clip detection running"}
