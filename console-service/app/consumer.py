from kafka import KafkaConsumer
import msgpack

class LabeledConsumer:
    def __init__(self, bootstrap_servers="kafka:9092", topic="labeled_frames"):
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset="earliest",
            enable_auto_commit=True
        )

    def get_messages(self):
        for msg in self.consumer:
            yield msgpack.unpackb(msg.value)
