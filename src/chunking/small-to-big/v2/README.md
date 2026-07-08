# HierarchicalDocumentProcessor V2 아키텍처
- Small-to-Big + Context Stitching 로직 구현
- Multi-Granularity Indexing 구현

### 1. Small-to-Big
**limitation**:
- 기존에는 1024 크기 노드로 청킹 및 검색 수행
- 노드 크기에 따라 검색 성능(작을수록 정밀)-컨텍스트 정보량(클수록 풍부) 사이 trade-off 관계 발생

**method:** 
- Small-to-Big RAG 전략을 도입하여 검색은 512 크기 노드로, 반환은 2048 크기 노드로 수행

**objective:**
- 이를 통해 trade-off로 인한 한계를 극복하고 정밀한 검색, 풍부한 컨텍스트를 통해 응답 품질 개선

### 2. Context Stitching
**limitation:**
- 같은 Parent 노드를 갖는 Sibilings 중에서 시작과 끝(청크 경계)에 속하는 Child 노드들의 경우 청크 경계에서 문맥이 소실될 가능성이 있음

**method:**
- 부모 청크의 경계에 있는 child 노드가 검색될 경우 다음/이전 Parent 청크의 맨 앞/맨 뒤 child 노드를 같이 반환(Stitching)

**objective:**
- 이를 통해 청크 경계에서 발생하는 문맥 소실 문제를 해결


### 3. Multi-Granularity Indexing
- Ingestion 단에서 다중 수준 인덱싱 도입
    - Parent Node + Leaf Node 모두 인덱싱
    - Parent Node는 Macro Query, Leaf Node는 Micro Query 대응
- Retrieval 단에서 Top-K 상에서의 중복이 발생하지 않도록 de-duplication(중복처리)를 수행하는 Result Collapsing (결과 병합) 로직 추가

### 4. Anti-Fragmentation
- 파편화된 청크 생성 방지를 위해 min_abs_chunk_size 설정값보다 작은 노드들은 바로 뒤 노드에 병합
