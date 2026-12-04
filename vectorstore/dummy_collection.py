
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance


client = QdrantClient("qdrant_db")

VECTOR_SIZE_TEXT = 384
VECTOR_SIZE_IMAGE = 512

collections = [
    "waste_reports",
    "waste_regulations",
    "waste_guides",
    "waste_research",
    "waste_images",
    "waste_videos",
]


for name in collections:
    client.create_collection(
        collection_name=name,
        vectors_config={
            "text": VectorParams(size=VECTOR_SIZE_TEXT, distance=Distance.COSINE),
            "image": VectorParams(size=VECTOR_SIZE_IMAGE, distance=Distance.COSINE),
        },
    )
    print(f"Created: {name}")

