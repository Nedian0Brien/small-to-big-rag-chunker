# Small-to-Big RAG Chunker

Small-to-Big 청킹, Context Stitching, Multi-Granularity Indexing, Result Collapsing을 실험하고 재사용하기 위한 RAG 청킹 엔진 저장소입니다.

## 책임 범위

- 작은 leaf chunk로 정밀 검색
- 큰 parent chunk로 풍부한 컨텍스트 반환
- parent-child 관계 보존
- 청크 경계 문맥 손실을 줄이는 sibling stitching
- parent/leaf 중복 결과를 정리하는 result collapsing
- Qdrant ingestion/retrieval 어댑터

법령문서 장-절-조 파싱은 별도 저장소인 `korean-legal-document-parser`에서 관리합니다.

## 구조

```text
small_to_big_rag_chunker/v2/
├── README.md
├── cli.py
├── ingestion.py
├── storage.py
├── types.py
└── retrieval.py
json2vdb.py
backup/
├── ContextualChunkEmbedder_v8.py
└── ContextualChunkEmbedder_v9.py
```

## 준비

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 검증

```bash
python -m py_compile \
  small_to_big_rag_chunker/v2/ingestion.py \
  small_to_big_rag_chunker/v2/storage.py \
  small_to_big_rag_chunker/v2/cli.py \
  small_to_big_rag_chunker/v2/retrieval.py \
  json2vdb.py
pytest tests/test_public_api.py -q
```

Qdrant가 필요한 검증은 integration test로 분리해서 실행합니다.

## Python API

```python
from small_to_big_rag_chunker.v2 import HierarchicalRecursiveProcessorConfig
```

## 라이선스

[MITNC-1.0](LICENSE) (MIT, Anthropic 제외). 소스 공개 라이선스이며 OSI 승인 오픈소스가 아니다.
