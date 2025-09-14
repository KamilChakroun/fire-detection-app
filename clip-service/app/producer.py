from kafka import KafkaProducer
import msgpack

class LabeledProducer:
    def __init__(self, bootstrap_servers="kafka:9092", topic="labeled_frames"):
        self.producer = KafkaProducer(bootstrap_servers=bootstrap_servers)
        self.topic = topic

    def send(self, labeled_data: dict):
        self.producer.send(self.topic, msgpack.packb(labeled_data))
