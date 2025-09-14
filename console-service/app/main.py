from fastapi import FastAPI
from .consumer import LabeledConsumer
import os, cv2, numpy as np, threading

app = FastAPI(title="Console Service")

os.makedirs("fire", exist_ok=True)
os.makedirs("no_fire", exist_ok=True)

consumer = LabeledConsumer()

def save_loop():
    for msg in consumer.get_messages():
        img_bytes = msg["image"]
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        filename = f"{msg['label']}/frame_{msg['frame_id']}.jpg"
        cv2.imwrite(filename, frame)

@app.on_event("startup")
def startup_event():
    t = threading.Thread(target=save_loop, daemon=True)
    t.start()

@app.get("/")
def root():
    return {"status": "console storing frames"}
