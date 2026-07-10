from .ingestion import HierarchicalRecursiveProcessor
from .types import HierarchicalRecursiveProcessorConfig


def main() -> None:
    config = HierarchicalRecursiveProcessorConfig()
    processor = HierarchicalRecursiveProcessor(config)
    processor.run()


if __name__ == "__main__":
    main()
