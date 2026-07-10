from .types import DocumentTask, HierarchicalRecursiveProcessorConfig, RetrieveParams

__all__ = [
    "DocumentTask",
    "HierarchicalRecursiveParser",
    "HierarchicalRecursiveProcessor",
    "HierarchicalRecursiveProcessorConfig",
    "QdrantHybridQueryEngine",
    "RetrieveParams",
]


def __getattr__(name: str):
    if name in {"HierarchicalRecursiveParser", "HierarchicalRecursiveProcessor"}:
        from .ingestion import HierarchicalRecursiveParser, HierarchicalRecursiveProcessor

        return {
            "HierarchicalRecursiveParser": HierarchicalRecursiveParser,
            "HierarchicalRecursiveProcessor": HierarchicalRecursiveProcessor,
        }[name]
    if name == "QdrantHybridQueryEngine":
        from .retrieval import QdrantHybridQueryEngine

        return QdrantHybridQueryEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
