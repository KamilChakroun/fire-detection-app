from kafka import KafkaProducer
import msgpack

class FrameProducer:
    def __init__(self, bootstrap_servers="kafka:9092", topic="frames"):
        self.producer = KafkaProducer(bootstrap_servers=bootstrap_servers)
        self.topic = topic

    def send(self, frame_data: dict):
        self.producer.send(self.topic, msgpack.packb(frame_data))
