def test_public_api_exports_small_to_big_types():
    from small_to_big_rag_chunker.v2 import (
        DocumentTask,
        HierarchicalRecursiveProcessorConfig,
        RetrieveParams,
    )

    assert DocumentTask.__name__ == "DocumentTask"
    assert HierarchicalRecursiveProcessorConfig.__name__ == "HierarchicalRecursiveProcessorConfig"
    assert RetrieveParams.__name__ == "RetrieveParams"
