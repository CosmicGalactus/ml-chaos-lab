"""The Kafka topic that carries transactions, shared by the replay and the worker."""

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

TOPIC = "transactions"

# Purchases on one card always share a partition, so they stay in order. Up to this many
# workers could split the cards between them.
PARTITIONS = 3


def create_topic(servers: str, topic: str = TOPIC) -> None:
    """Create the topic unless it already exists."""
    # Keep events forever: if Redis is ever lost, reading them again rebuilds the history.
    new = NewTopic(topic, PARTITIONS, replication_factor=1, config={"retention.ms": "-1"})
    admin = AdminClient({"bootstrap.servers": servers})  # must outlive the request below
    try:
        admin.create_topics([new])[topic].result(30)
    except KafkaException as error:
        if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise
