"""
모듈: Hierarchical Recursive Processor (V2.6)
설명: 
    문서를 계층적(Hierarchical)으로 파싱하고, Qdrant 벡터 데이터베이스에 저장하는 파이프라인입니다.
    
    [변경 사항 V2.6]
    - 데이터 적재 방식을 'Manual Upsert'에서 'LlamaIndex Standard Ingestion'으로 변경했습니다.
    - 이제 VectorStoreIndex를 통해 저장하므로, _node_content 및 relationships 메타데이터가 
      자동으로 관리되어 Retrieval 시 호환성 문제가 발생하지 않습니다.

작성일: 2025-12-11
"""

import re
import json
import warnings
import mimetypes
from pathlib import Path
from typing import List, Dict, Any, Sequence
from dataclasses import dataclass

from bs4 import BeautifulSoup
from tqdm import tqdm
from pydantic import PrivateAttr

# 경고 메시지 제어
warnings.filterwarnings("ignore", category=UserWarning, message=".*validate_default.*")

# LlamaIndex Core
from llama_index.core import (
    Document, 
    Settings, 
    SimpleDirectoryReader, 
    StorageContext, 
    VectorStoreIndex
)
from llama_index.core.node_parser import get_leaf_nodes, NodeParser
from llama_index.core.schema import BaseNode, TextNode, NodeRelationship

# LlamaIndex Extensions
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Qdrant Client
import qdrant_client
from qdrant_client.models import VectorParams, Distance

# -----------------------------------------------------------------------------
# [설정 및 데이터 구조]
# -----------------------------------------------------------------------------

@dataclass
class DocumentTask:
    """처리할 각 문서 작업의 설정을 담는 데이터 클래스입니다."""
    input_dir: str       # 문서가 위치한 디렉토리 경로
    category: str        # 문서 카테고리 (메타데이터로 저장됨)
    collection_name: str # Qdrant 컬렉션 이름
    file_type: str       # 프론트엔드에서 출처로 보여줄 파일 타입 (예: "text/markdown", "application/pdf")

# [사용자 설정] 처리할 작업 목록 정의
PROCESSING_TASKS = [
    DocumentTask(
        input_dir="/home/coder/project/data_job/data/md",
        category="일반문서",
        collection_name="document_collection_hybrid_v2_6",  # 버전 업데이트에 따라 컬렉션명 변경 권장
        file_type="text/markdown"  # 마크다운 파일
    ),
]

class HierarchicalRecursiveProcessorConfig:
    """
    파이프라인 전체 동작을 제어하는 설정 클래스입니다.
    """
    OUTPUT_DIR = "/home/coder/project/data_job/output"
    
    # Qdrant 설정
    QDRANT_HOST = "localhost" 
    QDRANT_PORT = 6333
    RECREATE_COLLECTION = True  # True일 경우 기존 컬렉션을 삭제하고 새로 생성
    QDRANT_BATCH_SIZE = 64      # VectorStoreIndex 업로드 배치 크기
    
    # 임베딩 모델
    EMBEDDING_MODEL_NAME = "jhgan/ko-sbert-nli"
    
    # [청킹 전략 설정]
    # PARENT_CHUNK_SIZES: 부모 노드의 크기 계층. 
    PARENT_CHUNK_SIZES = [2048]
    
    # LEAF_CHUNK_SIZE: 실제 검색 대상이 될 가장 작은 단위의 자식 노드 크기.
    LEAF_CHUNK_SIZE = 512
    
    CHUNK_OVERLAP = 50 
    
    # 텍스트 분할 시 우선순위를 두는 구분자 목록
    SEPARATORS = ["\n# ","\n## ","\n### ","\n#### ", "\n\n", "\n", ". ", " ", ""]
    
    # 테스트 모드 (True일 경우 DB 적재 건너뜀)
    TEST_MODE = False
    
    # 최소 청크 크기 (병합 기준)
    MIN_ABS_CHUNK_SIZE = 100 

# -----------------------------------------------------------------------------
# [파서 클래스: 기존 로직 유지]
# -----------------------------------------------------------------------------

class HierarchicalRecursiveParser(NodeParser):
    """
    LangChain의 RecursiveCharacterTextSplitter를 활용하여
    문서를 부모(Parent) - 자식(Leaf) 계층 구조로 분할하는 파서입니다.
    """
    _parent_splitters: List[RecursiveCharacterTextSplitter] = PrivateAttr()
    _leaf_splitter: RecursiveCharacterTextSplitter = PrivateAttr()
    _min_abs_chunk_size: int = PrivateAttr()

    def __init__(
        self,
        parent_chunk_sizes: List[int],
        leaf_chunk_size: int,
        leaf_chunk_overlap: int,
        separators: List[str],
        min_abs_chunk_size: int = 100
    ):
        self._parent_splitters = [
            RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=leaf_chunk_overlap,
                separators=separators,
                keep_separator=False
            ) for size in parent_chunk_sizes
        ]
        
        self._leaf_splitter = RecursiveCharacterTextSplitter(
            chunk_size=leaf_chunk_size,
            chunk_overlap=leaf_chunk_overlap,
            separators=separators,
            keep_separator=False
        )
        
        self._min_abs_chunk_size = min_abs_chunk_size

    def get_nodes_from_documents(
        self,
        documents: Sequence[Document],
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[BaseNode]:
        return self._parse_nodes(documents, **kwargs)

    def _parse_nodes(self, documents: Sequence[Document], **kwargs: Any) -> List[BaseNode]:
        all_nodes = []
        doc_iterator = tqdm(documents, desc="문서 파싱 중") if kwargs.get('show_progress') else documents
        
        for doc in doc_iterator:
            doc_nodes = []
            category = kwargs.get("category", "general")
            
            try:
                # 1. 문서 전처리
                clean_text, page_map, index_map, metadata_base = self._preprocess_document(doc, category)
            except Exception as e:
                print(f"문서 전처리 오류 ({doc.metadata.get('file_path')}): {e}")
                continue
            
            # --- Level 0 (최상위 부모) 처리 ---
            l0_texts = self._parent_splitters[0].split_text(clean_text)
            l0_texts_with_indices = self._find_text_indices(l0_texts, clean_text)
            l0_merged_texts = self._merge_small_indexed_chunks(
                l0_texts_with_indices, clean_text, self._min_abs_chunk_size
            )
            
            current_parent_nodes = self._create_nodes_from_texts(l0_merged_texts, 0, metadata_base)
            self._establish_sibling_relationships(current_parent_nodes)
            doc_nodes.extend(current_parent_nodes)
            
            # --- Level 1+ (중간 부모) 처리 ---
            for level in range(1, len(self._parent_splitters)):
                next_level_nodes = []
                for parent_node in current_parent_nodes:
                    parent_content = parent_node.get_content()
                    child_texts = self._parent_splitters[level].split_text(parent_content)
                    child_texts_with_indices = self._find_text_indices(child_texts, parent_content, parent_node.start_char_idx or 0)
                    child_merged = self._merge_small_indexed_chunks(child_texts_with_indices, clean_text, self._min_abs_chunk_size)

                    child_nodes = self._create_nodes_from_texts(child_merged, level, metadata_base)
                    self._establish_sibling_relationships(child_nodes)
                    
                    # 부모-자식 관계 설정 (LlamaIndex Enum 사용)
                    for child_node in child_nodes:
                        child_node.relationships[NodeRelationship.PARENT] = parent_node.as_related_node_info()
                        parent_node.relationships.setdefault(NodeRelationship.CHILD, []).append(child_node.as_related_node_info())
                    
                    next_level_nodes.extend(child_nodes)
                
                doc_nodes.extend(next_level_nodes)
                current_parent_nodes = next_level_nodes

            # --- Leaf (최하위 자식) 처리 ---
            lowest_parent_nodes = current_parent_nodes
            leaf_nodes_for_doc = []
            
            for parent_node in lowest_parent_nodes:
                parent_content = parent_node.get_content()
                leaf_texts = self._leaf_splitter.split_text(parent_content)
                leaf_texts_with_indices = self._find_text_indices(leaf_texts, parent_content, parent_node.start_char_idx or 0)
                leaf_merged = self._merge_small_indexed_chunks(leaf_texts_with_indices, clean_text, self._min_abs_chunk_size)
                
                leaf_nodes_for_parent = []
                for leaf_text, start_in_clean, _ in leaf_merged:
                    # 페이지 번호 매핑
                    start_in_raw = index_map[start_in_clean] if start_in_clean < len(index_map) else 0
                    page_num = self._find_page_for_raw_index(start_in_raw, page_map)

                    leaf_node = TextNode(
                        text=leaf_text,
                        start_char_idx=start_in_clean,
                        metadata={
                            **metadata_base, 
                            "page": page_num,
                            "chunk_type": "leaf",
                            "chunk_size": len(leaf_text)
                        }
                    )
                    
                    # 부모 연결
                    leaf_node.relationships[NodeRelationship.PARENT] = parent_node.as_related_node_info()
                    parent_node.relationships.setdefault(NodeRelationship.CHILD, []).append(leaf_node.as_related_node_info())
                    
                    leaf_nodes_for_parent.append(leaf_node)
                    leaf_nodes_for_doc.append(leaf_node)

                self._establish_sibling_relationships(leaf_nodes_for_parent)
                doc_nodes.extend(leaf_nodes_for_parent)
            
            # Leaf 노드 전체 순서 관계 설정 (Stitching 용도)
            sorted_leaf_nodes = sorted(leaf_nodes_for_doc, key=lambda n: n.start_char_idx or 0)
            self._establish_sibling_relationships(sorted_leaf_nodes)
            
            all_nodes.extend(doc_nodes)
                    
        return all_nodes

    def _establish_sibling_relationships(self, sibling_nodes: List[BaseNode]):
        """형제 노드 간 PREV/NEXT 관계 설정"""
        for i, node in enumerate(sibling_nodes):
            if i > 0:
                node.relationships[NodeRelationship.PREVIOUS] = sibling_nodes[i - 1].as_related_node_info()
            if i < len(sibling_nodes) - 1:
                node.relationships[NodeRelationship.NEXT] = sibling_nodes[i + 1].as_related_node_info()

    def _find_text_indices(self, texts: List[str], source_text: str, base_offset: int = 0) -> List[tuple[str, int, int]]:
        results = []
        current_offset = 0
        for text in texts:
            try:
                stripped = text.strip()
                if not stripped: continue
                idx = source_text.index(stripped, current_offset)
                end_idx = idx + len(stripped)
                results.append((text, base_offset + idx, base_offset + end_idx))
                current_offset = end_idx
            except ValueError:
                continue
        return results

    def _merge_small_indexed_chunks(self, texts_with_indices, source_text, min_size):
        if not texts_with_indices: return []
        merged = []
        i = 0
        while i < len(texts_with_indices):
            curr_text, curr_start, curr_end = texts_with_indices[i]
            i += 1
            curr_len = curr_end - curr_start
            
            while curr_len < min_size and i < len(texts_with_indices):
                _, _, next_end = texts_with_indices[i]
                i += 1
                curr_text = source_text[curr_start : next_end] # 원본 텍스트 참조로 공백 복원
                curr_end = next_end
                curr_len = curr_end - curr_start
            
            merged.append((curr_text, curr_start, curr_end))
        return merged

    def _create_nodes_from_texts(self, texts_indices, level, metadata_base):
        nodes = []
        for text, start, _ in texts_indices:
            nodes.append(TextNode(
                text=text,
                start_char_idx=start,
                metadata={
                    **metadata_base,
                    "chunk_type": f"parent_L{level}",
                    "chunk_size": len(text)
                }
            ))
        return nodes

    def _preprocess_document(self, doc: Document, category: str):
        file_path = doc.metadata.get("file_path", "unknown")
        metadata = { "source": file_path, "category": category, **doc.metadata }
        file_type, _ = mimetypes.guess_type(file_path)
        metadata['file_type'] = metadata.get('file_type') or (file_type if file_type else "application/octet-stream")
        
        raw_text = doc.get_content()
        soup = BeautifulSoup(raw_text, "html.parser")
        text_no_html = soup.get_text()
        
        # 페이지 마커 처리 ({1}---)
        pattern = re.compile(r'\{(\d+)\}[-]+\n?')
        page_map = [{'page': int(m.group(1)), 'start_char': m.start()} for m in pattern.finditer(text_no_html)]
        if not page_map or page_map[0]['start_char'] > 0:
            page_map.insert(0, {'page': 0, 'start_char': 0})
            
        index_map = []
        clean_parts = []
        last_end = 0
        for m in pattern.finditer(text_no_html):
            start, end = m.span()
            clean_parts.append(text_no_html[last_end:start])
            index_map.extend(range(last_end, start))
            last_end = end
        clean_parts.append(text_no_html[last_end:])
        index_map.extend(range(last_end, len(text_no_html)))
        
        return "".join(clean_parts), page_map, index_map, metadata

    @staticmethod
    def _find_page_for_raw_index(raw_index, page_map):
        for pm in reversed(page_map):
            if raw_index >= pm['start_char']: return pm['page']
        return 0

# -----------------------------------------------------------------------------
# [프로세서 클래스: 저장 로직 개선]
# -----------------------------------------------------------------------------

class HierarchicalRecursiveProcessor:
    """
    전체 문서 처리 파이프라인을 실행하는 메인 클래스입니다.
    V2.6: QdrantVectorStore를 사용하여 데이터 정합성 문제를 해결했습니다.
    """
    def __init__(self, config: HierarchicalRecursiveProcessorConfig):
        self.config = config
        self.client = None
        Settings.embed_model = None
        
        if not self.config.TEST_MODE:
            try:
                print("🔵 [초기화] 임베딩 모델 및 Qdrant 클라이언트 연결 중...")
                Settings.embed_model = HuggingFaceEmbedding(model_name=config.EMBEDDING_MODEL_NAME)
                self.client = qdrant_client.QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
            except Exception as e:
                print(f"⚠️ 초기화 오류: {e}")
                self.config.TEST_MODE = True
        
        if self.config.TEST_MODE:
            print("🟡 [모드] TEST_MODE=True. 청킹 결과만 확인합니다.")
        
        self.parser = HierarchicalRecursiveParser(
            parent_chunk_sizes=config.PARENT_CHUNK_SIZES,
            leaf_chunk_size=config.LEAF_CHUNK_SIZE,
            leaf_chunk_overlap=config.CHUNK_OVERLAP,
            separators=config.SEPARATORS,
            min_abs_chunk_size=config.MIN_ABS_CHUNK_SIZE
        )

    def run(self):
        """파이프라인 실행 진입점"""
        if not self.config.TEST_MODE and self.config.RECREATE_COLLECTION:
             self._recreate_qdrant_collections()
        
        for task in PROCESSING_TASKS:
            input_dir, category, collection_name = task.input_dir, task.category, task.collection_name
            print(f"\n" + "="*60)
            print(f"📂 [작업 시작] 디렉토리: {input_dir}")
            print(f"🎯 [타겟] 컬렉션: {collection_name} | 카테고리: {category}")
            print("="*60)
            
            # 1. 문서 로드
            documents = SimpleDirectoryReader(input_dir).load_data(show_progress=True)
            
            # 2. 파싱 및 청킹
            print("⚡ 문서를 파싱하고 계층적 노드를 생성합니다...")
            nodes = self.parser.get_nodes_from_documents(documents, show_progress=True, category=category)
            
            # 3. 결과 요약 및 리포트 저장
            leaf_count = len(get_leaf_nodes(nodes))
            parent_count = len(nodes) - leaf_count
            print(f"📊 [생성 결과] 총 {len(nodes)}개 노드 (Parent: {parent_count}, Leaf: {leaf_count})")
            
            self._save_nodes_to_json(nodes, collection_name)
            self._save_nodes_to_markdown_report(nodes, collection_name)
            
            # 4. DB 업로드 (표준 방식 적용)
            if not self.config.TEST_MODE:
                self.index_nodes(nodes, collection_name)
            
        print("\n🎉 모든 작업이 완료되었습니다.")

    def _recreate_qdrant_collections(self):
        """Qdrant 컬렉션 초기화"""
        unique_collections = {task.collection_name for task in PROCESSING_TASKS}
        try: 
            # 더미 텍스트로 임베딩 차원 확인
            vector_size = len(Settings.embed_model.get_text_embedding("test"))
        except Exception as e: 
            print(f"❌ 임베딩 모델 확인 실패: {e}")
            return

        print("🔄 컬렉션 초기화 작업을 수행합니다...")
        for col_name in unique_collections:
            if self.client.collection_exists(col_name):
                self.client.delete_collection(col_name)
                print(f"   🗑️  기존 컬렉션 삭제됨: {col_name}")
            
            self.client.create_collection(
                collection_name=col_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            print(f"   ✅ 새 컬렉션 생성됨: {col_name}")

    def index_nodes(self, nodes: List[BaseNode], collection_name: str):
        """
        [핵심 수정] QdrantVectorStore의 표준 add 메서드를 사용하여 업로드합니다.
        이렇게 하면 _node_content와 relationships가 자동으로 LlamaIndex 호환 포맷으로 저장됩니다.
        """
        if not nodes: return
        print(f"\n🚀 '{collection_name}' 컬렉션에 노드 업로드 시작 (LlamaIndex Standard)...")
        
        try:
            # QdrantVectorStore 초기화
            vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=collection_name,
                enable_hybrid=False, # 필요 시 True로 변경 (Sparse Vector 등)
                batch_size=self.config.QDRANT_BATCH_SIZE
            )
            
            # StorageContext 생성
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            # VectorStoreIndex 생성 (자동으로 임베딩 및 업로드 수행)
            VectorStoreIndex(
                nodes, 
                storage_context=storage_context,
                show_progress=True
            )
            
            print(f"✅ 업로드 완료: {len(nodes)}개 노드가 저장되었습니다.")
            
        except Exception as e:
            print(f"\n❌ 업로드 실패: {e}")

    # --- 리포팅 헬퍼 함수들 (기존 로직 유지) ---
    def _save_nodes_to_json(self, nodes: List[BaseNode], collection_name: str):
        output_dir = Path(self.config.OUTPUT_DIR) / collection_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        unique_sources = {n.metadata.get("source") for n in nodes if n.metadata.get("source")}
        
        for src in unique_sources:
            src_nodes = [n for n in nodes if n.metadata.get("source") == src]
            if not src_nodes: continue
            
            stem = Path(src).stem
            # JSON 직렬화를 위한 간소화
            export_data = []
            for n in src_nodes:
                # Relationship 객체를 문자열로 변환 (리스트 처리 추가)
                rels = {}
                for k, v in n.relationships.items():
                    if isinstance(v, list):
                        rels[str(k)] = [item.node_id for item in v if item]
                    elif v:
                        rels[str(k)] = v.node_id
                    else:
                        rels[str(k)] = None

                export_data.append({
                    "id": n.node_id,
                    "text": n.get_content(),
                    "metadata": n.metadata,
                    "relationships": rels
                })
            
            with open(output_dir / f"{stem}_debug.json", "w", encoding="utf-8") as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)

    def _save_nodes_to_markdown_report(self, nodes: List[BaseNode], collection_name: str):
        """
        [V2.5] 구조화된 마크다운 리포트 생성.
        기능: 통계, 목차, ASCII 트리, 이상치 경고, HTML 인터랙티브 뷰
        """
        collection_output_dir = Path(self.config.OUTPUT_DIR) / collection_name
        collection_output_dir.mkdir(parents=True, exist_ok=True)
        if not nodes: return

        unique_sources = {node.metadata.get("source") for node in nodes if node.metadata.get("source")}
        
        max_parent_size = max(self.config.PARENT_CHUNK_SIZES)
        max_leaf_size = self.config.LEAF_CHUNK_SIZE

        for source_path_str in unique_sources:
            nodes_for_source = [node for node in nodes if node.metadata.get("source") == source_path_str]
            if not nodes_for_source: continue
            
            source_path = Path(source_path_str)
            filename = source_path.name

            # 1. 통계 계산
            chunk_sizes = [len(n.get_content()) for n in nodes_for_source]
            total_nodes = len(nodes_for_source)
            avg_size = sum(chunk_sizes) / total_nodes if total_nodes else 0

            # 이상치 판별 함수 (Config 절대값 기준)
            def is_outlier(node):
                size = node.metadata.get("chunk_size", 0)
                c_type = node.metadata.get("chunk_type", "unknown")
                
                if size < 50: 
                    return True, "Too Small (<50)"
                
                if c_type == "leaf":
                    if size > max_leaf_size:
                        return True, f"Too Large (>{max_leaf_size})"
                elif c_type.startswith("parent"):
                    if size > max_parent_size:
                        return True, f"Too Large (>{max_parent_size})"
                        
                return False, ""

            # 텍스트 스니펫 생성 함수
            def get_snippet(text: str, length: int = 40) -> str:
                clean_text = text.replace("\n", " ").strip()
                return (clean_text[:length] + "...") if len(clean_text) > length else clean_text

            # 트리 구조 재구성
            node_map = {node.node_id: node for node in nodes_for_source}
            parent_to_children_map = {node_id: [] for node_id in node_map}
            root_nodes = []

            for node in nodes_for_source:
                parent_info = node.relationships.get(NodeRelationship.PARENT)
                if parent_info:
                    parent_id = parent_info.node_id
                    if parent_id in parent_to_children_map:
                        parent_to_children_map[parent_id].append(node)
                elif node.metadata.get("chunk_type") == "parent_L0":
                    root_nodes.append(node)
            
            leaf_nodes = [n for n in nodes_for_source if n.metadata.get("chunk_type") == "leaf"]
            parent_nodes = [n for n in nodes_for_source if n.metadata.get("chunk_type", "").startswith("parent")]

            report_lines = []
            report_lines.append(f"# 📄 청킹 리포트 (V2.5): {filename}")
            report_lines.append(f"### 📊 통계 요약")
            report_lines.append(f"- **총 노드**: {total_nodes}개 (Parent: {len(parent_nodes)}, Leaf: {len(leaf_nodes)})")
            report_lines.append(f"- **평균 크기**: {avg_size:.1f}자")
            report_lines.append(f"- **설정값**: Parent > {max_parent_size}, Leaf > {max_leaf_size} (Outlier)")
            report_lines.append(f"- **소스**: `{source_path_str}`")
            report_lines.append("\n---\n")
            
            # [목차 추가]
            report_lines.append("### 📑 목차 (Top-Level Parents)")
            for root in sorted(root_nodes, key=lambda n: n.start_char_idx or 0):
                snippet = get_snippet(root.get_content())
                report_lines.append(f"- [{snippet} (ID: {root.node_id[:8]}...)](#{root.node_id})")
            report_lines.append("\n---\n")

            # [ASCII 트리 생성]
            report_lines.append("### 🌳 구조 다이어그램 (ASCII Tree)")
            report_lines.append("```text")
            
            def _generate_ascii_tree(node, prefix="", is_last=True):
                chunk_type = node.metadata.get("chunk_type", "unknown")
                size = node.metadata.get("chunk_size", 0)
                outlier, reason = is_outlier(node)
                snippet = get_snippet(node.get_content(), 30)
                
                marker = "└── " if is_last else "├── "
                
                info = f"{chunk_type} [Size: {size}] \"{snippet}\""
                if outlier:
                    info += f" ⚠️ {reason}"
                
                report_lines.append(f"{prefix}{marker}{info}")
                
                children = parent_to_children_map.get(node.node_id, [])
                sorted_children = sorted(children, key=lambda n: n.start_char_idx or 0)
                
                child_prefix = prefix + ("    " if is_last else "│   ")
                
                for i, child in enumerate(sorted_children):
                    _generate_ascii_tree(child, child_prefix, i == len(sorted_children) - 1)

            for i, root_node in enumerate(sorted(root_nodes, key=lambda n: n.start_char_idx or 0)):
                _generate_ascii_tree(root_node, "", i == len(root_nodes) - 1)
            
            report_lines.append("```")
            report_lines.append("\n---\n")
            report_lines.append("### 📝 상세 내용 (이상치 강조)")

            # [HTML 상세 내용 생성]
            def _traverse_and_write_html(node: BaseNode, level: int = 0):
                chunk_type = node.metadata.get("chunk_type", "unknown")
                chunk_size = node.metadata.get("chunk_size", 0)
                children = parent_to_children_map.get(node.node_id, [])
                snippet = get_snippet(node.get_content(), 50)
                
                outlier, reason = is_outlier(node)
                style_warning = "color: #d9534f; font-weight: bold;" if outlier else ""
                warning_badge = f" <span style='background: #ffeeba; color: #856404; padding: 0 4px; border-radius: 3px; font-size: 0.8em;'>⚠️ {reason}</span>" if outlier else ""

                if chunk_type.startswith("parent"):
                    level_num = int(chunk_type.split("_L")[-1])
                    icon = "🌳" if level_num == 0 else "🌿"
                    title_text = f"{icon} <span style='{style_warning}'>{chunk_type.upper()}</span> | Size: {chunk_size} | <i>\"{snippet}\"</i> {warning_badge}"
                    
                    open_attr = "open" if level == 0 else ""
                    border_color = "#ffcccc" if outlier else "#eee"
                    
                    # id 속성으로 목차 링크 연결
                    report_lines.append(f"<details id='{node.node_id}' {open_attr} style='margin-left: {level*20}px; border: 1px solid {border_color}; padding: 5px; margin-bottom: 5px;'>")
                    report_lines.append(f"<summary style='cursor: pointer;'>{title_text}</summary>")
                    
                    for child in sorted(children, key=lambda n: n.start_char_idx or 0):
                        _traverse_and_write_html(child, level + 1)
                        
                    report_lines.append("</details>")
                
                elif chunk_type == "leaf":
                    page = node.metadata.get("page", "N/A")
                    leaf_icon = "🍃"
                    title_text = f"{leaf_icon} <span style='{style_warning}'>LEAF</span> | Pg: {page} | Size: {chunk_size} | <i>\"{snippet}\"</i> {warning_badge}"
                    
                    bg_color = "#fff3cd" if outlier else "#f0f8ff"
                    border_color = "#ffeeba" if outlier else "#cceeff"

                    report_lines.append(f"<details style='margin-left: {level*20}px; background-color: {bg_color}; border: 1px solid {border_color}; margin-bottom: 5px;'>")
                    report_lines.append(f"<summary style='cursor: pointer;'>{title_text}</summary>")
                    report_lines.append("<div style='padding: 10px; white-space: pre-wrap; font-family: monospace; font-size: 0.9em;'>")
                    report_lines.append(node.get_content())
                    report_lines.append("</div>")
                    report_lines.append("</details>")

            for root_node in sorted(root_nodes, key=lambda n: n.start_char_idx or 0):
                _traverse_and_write_html(root_node)

            filename_stem = source_path.stem
            output_md_path = collection_output_dir / f"{filename_stem}_chunks_report.md"
            
            try:
                with open(output_md_path, 'w', encoding='utf-8') as f:
                    f.write("\n".join(report_lines))
                print(f"-> 시각화 리포트를 '{output_md_path}' 파일에 저장했습니다.")
            except Exception as e:
                print(f"오류: 마크다운 리포트 저장 중 문제가 발생했습니다 - {e}")

if __name__ == "__main__":
    config = HierarchicalRecursiveProcessorConfig() 
    processor = HierarchicalRecursiveProcessor(config)
    processor.run()