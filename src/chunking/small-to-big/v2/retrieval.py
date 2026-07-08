"""
모듈: Qdrant Hybrid Retrieval Engine (V2.2 Refactored)
설명:
    Qdrant의 계층적 관계를 활용하여 Small-to-Big 및 Context Stitching을 수행하는 엔진입니다.
    LlamaIndex 표준 데이터 포맷(V2.6+)을 준수하며 하이브리드 검색 결과를 동적으로 재구성합니다.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Set
import os

# LlamaIndex 및 Qdrant 관련 임포트
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import NodeWithScore, NodeRelationship
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.retrievers import BaseRetriever

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

logger = logging.getLogger(__name__)

# --- 의존성 Stub ---
class LLMModelHandler:
    """LLM 모델(임베딩, 리랭커) 관리 핸들러"""
    def __init__(self):
        self.embed = None 
        self.reranker = None 

class RagDomains:
    """도메인 상수 정의"""
    TOTAL = "TOTAL"
    AF = "AF"
    OPERATION = "OPERATION"
    HR = "HR"
    FINANCE = "FINANCE"
    INTEGERITY = "INTEGERITY"

class RetrieveParams:
    """검색 파라미터 DTO"""
    def __init__(self, query: str, domain: str):
        self.query = query
        self.domain = domain

class IDBHandler:
    """DB 핸들러 인터페이스"""
    def retrieve(self, params: RetrieveParams) -> Dict:
        raise NotImplementedError
# --- Stub 끝 ---

class QdrantHybridQueryEngine:
    """
    Qdrant의 계층적 관계를 활용하여 컨텍스트를 동적으로 재구성하는 엔진입니다.
    """
    def __init__(
        self,
        qdrant_db: QdrantClient,
        llm_handler: LLMModelHandler,
        collection: str,
        retrieval_k: int = 50,
        use_q_rerank: bool = False,
        final_k: int = 10,
        threshold: Optional[float] = None
    ):
        self.client = qdrant_db
        self.collection = collection
        self.retrieval_k = retrieval_k
        self.final_k = final_k
        self.use_q_rerank = use_q_rerank
        
        # 유사도 threshold 값 초기화
        if threshold is None:
            self.threshold = 0.05 if self.use_q_rerank else -3.5
        else:
            self.threshold = threshold


        # LlamaIndex 표준 리트리버 설정
        vector_store = QdrantVectorStore(client=qdrant_db, collection_name=collection)
        self.retriever: BaseRetriever = VectorStoreIndex.from_vector_store(vector_store).as_retriever(
            similarity_top_k=retrieval_k
        )

    def _fetch_nodes_from_qdrant(self, ids: List[str]) -> List[PointStruct]:
        """ID 목록을 사용하여 Qdrant에서 노드 데이터를 일괄 조회"""
        if not ids:
            return []
        try:
            return self.client.retrieve(
                collection_name=self.collection,
                ids=ids,
                with_payload=True,
                with_vectors=False
            )
        except Exception as e:
            logger.error(f"Qdrant fetch error: {e}")
            return []

    def _extract_text_from_payload(self, payload: Dict[str, Any]) -> str:
        """페이로드에서 텍스트 내용을 추출 (LlamaIndex 표준 및 일반 방식 지원)"""
        if not payload:
            return ""
        
        # 1. '_node_content' JSON 내부 확인 (LlamaIndex 표준 방식)
        node_content_str = payload.get("_node_content")
        if node_content_str:
            try:
                node_content = json.loads(node_content_str)
                return node_content.get("text", "")
            except (json.JSONDecodeError, TypeError):
                logger.debug("Failed to parse _node_content, falling back to direct reference")
                # 하위 호환성 방식으로 폴백
        
        # 2. 'text' 키 직접 참조 (일반 방식)
        return payload.get("text") or ""

    def _get_rel_id_from_payload(self, payload: Dict[str, Any], rel_type: NodeRelationship) -> Optional[str]:
        """페이로드에서 특정 관계(PARENT, PREV, NEXT)의 노드 ID를 추출"""
        if not payload:
            return None
            
        node_content_str = payload.get("_node_content")
        if node_content_str:
            try:
                node_content = json.loads(node_content_str)
                rels = node_content.get("relationships", {})
                # Enum 값 또는 이름으로 조회
                rel_info = rels.get(str(rel_type.value)) or rels.get(rel_type.name)
                if isinstance(rel_info, dict):
                    return rel_info.get("node_id")
                return rel_info
            except (json.JSONDecodeError, TypeError):
                pass
        
        # 하위 호환성을 위한 직접 참조 (예: rel_PARENT, rel_PREVIOUS 등)
        rels = payload.get("relationships", {})
        rel_key = f"rel_{rel_type.name}"
        rel_info = rels.get(str(rel_type.value)) or rels.get(rel_key)
        
        if isinstance(rel_info, list) and rel_info:
            return rel_info[0]
        if isinstance(rel_info, dict):
            return rel_info.get("node_id")
        return rel_info

    def _get_parent_id_from_node(self, node: NodeWithScore) -> Optional[str]:
        """NodeWithScore 객체에서 부모 노드 ID를 추출"""
        metadata = node.node.metadata
        chunk_type = metadata.get("chunk_type", "").lower()
        
        # 노드 자체가 부모인 경우
        if chunk_type.startswith("parent"):
            return node.node_id
        
        # 관계 정보에서 부모 ID 검색
        parent_rel = node.node.relationships.get(NodeRelationship.PARENT)
        if parent_rel:
            return parent_rel.node_id
            
        return None

    def _filter_nodes(self, nodes:List[NodeWithScore], threshold: float):
        # 점수(threshold) 기반 필터링 - threshold 이상인 노드만 남김
        filtered_nodes: List[NodeWithScore] = []
        for node in nodes:
            # node에 score 속성이 없을 경우 예외 처리
            node_score = getattr(node, "score", None)
            
            if node_score is None:
                #score가 없으면 포함하지 않음
                continue
            
            if node_score >= threshold:
                filtered_nodes.append(node)

        # 수집된 노드 개수와 필터링된 이후 노드 개수 출력
        logger.info(f"수집된 노드 개수: {len(nodes)}, 필터링 후 노드 개수: {len(filtered_nodes)}")

        return filtered_nodes

    def _get_first_line(self, text: str) -> str:
        """
        텍스트의 첫 줄을 반환 (빈 줄 제외)

        Args:
            text: 원본 텍스트

        Returns:
            첫 번째 비어있지 않은 줄
        """
        if not text:
            return ""

        lines = text.split('\n')
        for line in lines:
            stripped = line.strip()
            if stripped:
                return stripped

        return ""


    def retrieve(self, query: str) -> Dict[str, Any]:
        """
        Small-to-Big, Context Stitching이 적용된 검색 로직
        
        알고리즘:
        1. Hybrid Search: 모든 레벨의 노드 검색
        2. Collapsing: Parent ID 기준으로 그룹화하여 가장 점수가 높은 노드를 Trigger로 설정
        3. ID 수집: Trigger가 Leaf인 경우, PREV/NEXT 관계 ID를 수집
        4. 일괄 조회: 필요한 모든 ID(Parent + 인접 Leaf)
        5. 조건부 병합: 인접 Leaf의 부모가 현재 부모와 다를 경우에만 텍스트 스티칭(중복 방지)
        
        """
        # 1. 초기 벡터 검색
        retrieved_nodes = self.retriever.retrieve(query)
        if not retrieved_nodes:
            return {"text": [], "context": [], "metadata": []}

        # score 기반 노드 필터링
        filtered_nodes = self._filter_nodes(retrieved_nodes, self.threshold)

        # 2. 결과 그룹화 및 Collapsing (Parent ID 기준)
        parent_candidates: Dict[str, Dict[str, Any]] = {}
        for node in filtered_nodes:
            parent_id = self._get_parent_id_from_node(node)
            if not parent_id: 
                continue

            score = node.score or 0.0
            # 동일 부모 내에서 가장 점수가 높은 노드를 트리거로 선정
            if parent_id not in parent_candidates or score > parent_candidates[parent_id]["score"]:
                parent_candidates[parent_id] = {
                    "score": score,
                    "trigger_node": node,
                    "trigger_type": "parent" if node.node_id == parent_id else "leaf"
                }

        # 상위 K개 선정
        sorted_keys = sorted(
            parent_candidates.keys(), 
            key=lambda k: parent_candidates[k]["score"], 
            reverse=True
        )[:self.final_k]
        
        # 3. Stitching Plan 수립 및 대상 ID 수집
        target_ids: Set[str] = set(sorted_keys)
        stitching_plan: Dict[str, Dict[str, Any]] = {}

        for p_id in sorted_keys:
            cand = parent_candidates[p_id]
            trigger = cand["trigger_node"]
            plan = {"prev_id": None, "next_id": None, "parent_id": p_id, "trigger_id": None}

            # Leaf 노드가 검색 원인일 때만 주변 문맥 연결 (Small-to-Big 강화)
            if cand["trigger_type"] == "leaf":
                # Leaf trigger 노드 ID 저장 및 target_ids에 추가
                plan["trigger_id"] = trigger.node_id
                target_ids.add(trigger.node_id)

                prev_rel = trigger.node.relationships.get(NodeRelationship.PREVIOUS)
                next_rel = trigger.node.relationships.get(NodeRelationship.NEXT)

                if prev_rel:
                    plan["prev_id"] = prev_rel.node_id
                    target_ids.add(prev_rel.node_id)
                if next_rel:
                    plan["next_id"] = next_rel.node_id
                    target_ids.add(next_rel.node_id)

            stitching_plan[p_id] = plan

        # 4. 데이터 일괄 조회 및 맵핑
        all_points = self._fetch_nodes_from_qdrant(list(target_ids))
        node_map: Dict[str, Dict] = {str(p.id): p.payload for p in all_points}

        # 5. 최종 컨텍스트 구성
        final_contexts = []
        for p_id in sorted_keys:
            plan = stitching_plan[p_id]
            cand = parent_candidates[p_id]
            parent_payload = node_map.get(str(p_id), {})
            
            # 텍스트 추출
            core_text = self._extract_text_from_payload(parent_payload)
            prev_text, next_text = "", ""

            # 이전 노드가 다른 부모에 속할 때만 스티칭 (중복 방지)
            if plan["prev_id"]:
                prev_payload = node_map.get(str(plan["prev_id"]), {})
                if self._get_rel_id_from_payload(prev_payload, NodeRelationship.PARENT) != p_id:
                    prev_text = self._extract_text_from_payload(prev_payload)

            # 다음 노드가 다른 부모에 속할 때만 스티칭
            if plan["next_id"]:
                next_payload = node_map.get(str(plan["next_id"]), {})
                if self._get_rel_id_from_payload(next_payload, NodeRelationship.PARENT) != p_id:
                    next_text = self._extract_text_from_payload(next_payload)

            # 텍스트 병합 (구분자로 가독성 확보)
            combined_text = f"{prev_text}\n\n{core_text}\n\n{next_text}".strip()
            
            # 메타데이터 정제 (원본 유지 + 검색 정보 추가)
            clean_metadata = parent_payload.copy()
            clean_metadata.pop("_node_content", None) # 무거운 데이터 제거
            clean_metadata.pop("exclude_embed_metadata_keys", None)
            clean_metadata.pop("exclude_llm_metadata_keys", None)

            # 검색된 노드의 첫 줄을 source로 추가
            trigger_type = cand["trigger_type"]
            if trigger_type == "leaf":
                # Leaf 노드가 트리거인 경우: node_map에서 Leaf 노드의 첫 줄 추출
                trigger_id = plan.get("trigger_id")
                if trigger_id:
                    leaf_payload = node_map.get(str(trigger_id), {})
                    leaf_text = self._extract_text_from_payload(leaf_payload)
                    clean_metadata["source"] = self._get_first_line(leaf_text)
                else:
                    clean_metadata["source"] = ""
            else:
                # Parent 노드가 트리거인 경우: Parent 노드의 첫 줄
                parent_text = self._extract_text_from_payload(parent_payload)
                clean_metadata["source"] = self._get_first_line(parent_text)

            # 필드명 컨벤션 규칙에 맞게 처리 (file_name이 없을 때만 file_path에서 추출)
            if "file_name" not in clean_metadata and "file_path" in clean_metadata:
                clean_metadata["file_name"] = os.path.splitext(
                    os.path.basename(clean_metadata["file_path"])
                )[0]

            # 하위 호환성: 기존 컬렉션의 file_type을 filetype으로 변환
            if "file_type" in clean_metadata:
                clean_metadata["filetype"] = clean_metadata.pop("file_type")

            # 검색 원인 노드 score 및 반환된 부모 노드 ID 메타데이터 추가
            clean_metadata["score"] = cand["score"]
            clean_metadata["parent_node_id"] = p_id
            clean_metadata["trigger_type"] = cand["trigger_type"]
            
            final_contexts.append({
                "text": combined_text,
                "metadata": clean_metadata
            })

        return {
            "text": [c["text"] for c in final_contexts],
            "context": final_contexts,
            "metadata": [c["metadata"] for c in final_contexts]
        }


class VectorDBHybridHandler(IDBHandler):
    """
    도메인별 QdrantHybridQueryEngine 관리 핸들러
    """
    def __init__(self, settings_: Any, llm_handler_: LLMModelHandler):
        # 전역 설정 (필요 시)
        Settings.embed_model = llm_handler_.embed
        
        qdrant_host = "localhost"
        qdrant_port = 6333
        V2_COLLECTION_NAME = "document_collection_hybrid_v2_2"

        qdrant_db = QdrantClient(host=qdrant_host, port=qdrant_port)

        # 도메인별 엔진 초기화
        self._query_engine_mapper: Dict[str, QdrantHybridQueryEngine] = {
            RagDomains.TOTAL: QdrantHybridQueryEngine(
                qdrant_db, llm_handler_, collection=V2_COLLECTION_NAME, retrieval_k=50, final_k=10
            ),
            # 타 도메인도 동일한 방식으로 확장 가능
            RagDomains.AF: QdrantHybridQueryEngine(
                qdrant_db, llm_handler_, collection=V2_COLLECTION_NAME, retrieval_k=30, final_k=5
            ),
        }
    
    def retrieve(self, params: RetrieveParams) -> Dict:
        """요청 도메인에 맞는 엔진 호출"""
        domain = params.domain or RagDomains.TOTAL
        if domain not in self._query_engine_mapper:
            logging.warning(f"Domain {domain} not found, falling back to TOTAL")
            domain = RagDomains.TOTAL
            
        return self._query_engine_mapper[domain].retrieve(params.query)