from dataclasses import dataclass


@dataclass
class DocumentTask:
    """Input directory and target collection for one chunking job."""

    input_dir: str
    category: str
    collection_name: str
    file_type: str


class HierarchicalRecursiveProcessorConfig:
    """Runtime configuration for the Small-to-Big ingestion pipeline."""

    OUTPUT_DIR = "/home/coder/project/data_job/output"

    QDRANT_HOST = "localhost"
    QDRANT_PORT = 6333
    RECREATE_COLLECTION = True
    QDRANT_BATCH_SIZE = 64

    EMBEDDING_MODEL_NAME = "jhgan/ko-sbert-nli"

    PARENT_CHUNK_SIZES = [2048]
    LEAF_CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50
    SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]

    TEST_MODE = False
    MIN_ABS_CHUNK_SIZE = 100


class RetrieveParams:
    """Search parameters used by retrieval handlers."""

    def __init__(self, query: str, domain: str):
        self.query = query
        self.domain = domain
