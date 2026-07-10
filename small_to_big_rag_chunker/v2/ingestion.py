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
import warnings
import mimetypes
from typing import List, Dict, Any, Sequence
from .types import DocumentTask, HierarchicalRecursiveProcessorConfig
from .storage import HierarchicalRecursiveStorage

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
)
from llama_index.core.node_parser import NodeParser
from llama_index.core.schema import BaseNode, TextNode, NodeRelationship

# LlamaIndex Extensions
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Qdrant Client
import qdrant_client

# -----------------------------------------------------------------------------
# [설정 및 데이터 구조]
# -----------------------------------------------------------------------------

# [사용자 설정] 처리할 작업 목록 정의
PROCESSING_TASKS = [
    DocumentTask(
        input_dir="/home/coder/project/data_job/data/md",
        category="일반문서",
        collection_name="document_collection_hybrid_v2_6",  # 버전 업데이트에 따라 컬렉션명 변경 권장
        file_type="text/markdown"  # 마크다운 파일
    ),
]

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
        self.storage = HierarchicalRecursiveStorage(config, self.client)

    def run(self):
        """파이프라인 실행 진입점"""
        if not self.config.TEST_MODE and self.config.RECREATE_COLLECTION:
             self.storage.recreate_qdrant_collections(PROCESSING_TASKS)
        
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
            parent_count, leaf_count = self.storage.summarize_nodes(nodes)
            print(f"📊 [생성 결과] 총 {len(nodes)}개 노드 (Parent: {parent_count}, Leaf: {leaf_count})")
            
            self.storage.save_nodes_to_json(nodes, collection_name)
            self.storage.save_nodes_to_markdown_report(nodes, collection_name)
            
            # 4. DB 업로드 (표준 방식 적용)
            if not self.config.TEST_MODE:
                self.storage.index_nodes(nodes, collection_name)
            
        print("\n🎉 모든 작업이 완료되었습니다.")

if __name__ == "__main__":
    from small_to_big_rag_chunker.v2.cli import main

    main()
