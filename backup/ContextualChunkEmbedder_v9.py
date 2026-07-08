import os
import re
import uuid
import json
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any
from tqdm import tqdm
from dataclasses import dataclass, field
import numpy as np

# --- 의존성 설치 안내 ---
# pip install langchain langchain-openai langchain-community sentence-transformers qdrant-client tqdm numpy

try:
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as rest
except ImportError:
    print("오류: 필요한 라이브러리가 설치되지 않았습니다.")
    print("터미널에서 'pip install langchain langchain-openai langchain-community sentence-transformers qdrant-client tqdm numpy'를 실행해주세요.")
    exit()

# --- 1. 설정 중앙 관리 클래스 ---
@dataclass
class Config:
    """파이프라인 전체 설정을 관리하는 데이터 클래스"""
    DATA_DIR: str = "./data/docs"
    OUTPUT_DIR: Optional[str] = "./output"
    TEST_MODE: bool = True
    
    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "advanced_rag_v10_final"
    
    EMBED_MODEL_TYPE: str = "huggingface" 
    EMBED_MODEL_NAME: str = "BAAI/bge-large-ko-v1.5"
    VECTOR_SIZE: int = 1024
    
    MIN_CHUNK_SIZE: int = 200
    MAX_CHUNK_SIZE: int = 1500
    TARGET_CHUNK_SIZE: int = 800
    MIN_ABS_CHUNK_SIZE: int = 50

# --- 2. 핵심 로직 클래스 ---
@dataclass
class HeaderPattern:
    pattern: re.Pattern
    type: str
    rank: int

class HierarchicalPatternDetector:
    def __init__(self):
        self.outline_patterns = self._initialize_outline_patterns()
        self.markdown_patterns = self._initialize_markdown_patterns()

    def _initialize_outline_patterns(self) -> List[HeaderPattern]:
        return [
            HeaderPattern(re.compile(r'^\s*제\s*\d+\s*(장|편)\b\s*(.*)'), 'chapter', 1),
            HeaderPattern(re.compile(r'^\s*제\s*\d+\s*(절|관)\b\s*(.*)'), 'section', 2),
            HeaderPattern(re.compile(r'^\s*제\s*\d+\s*조\b\s*(.*)'), 'article', 3),
            HeaderPattern(re.compile(r'^\s*(\d+)\.\s+(.+)'), 'outline_num', 3),
            HeaderPattern(re.compile(r'^\s*([가-하])\.\s+(.+)'), 'outline_kor', 4),
            HeaderPattern(re.compile(r'^\s*(\(\s*\d+\s*\))\s+(.+)'), 'outline_paren_num', 5),
            HeaderPattern(re.compile(r'^\s*(\(\s*[가-하]\s*\))\s+(.+)'), 'outline_paren_kor', 6),
            HeaderPattern(re.compile(r'^[-*•]\s+(.+)'), 'bullet', 7),
        ]

    def _initialize_markdown_patterns(self) -> List[HeaderPattern]:
        return [
            HeaderPattern(re.compile(r'^(#)\s+(.+)'), 'markdown_h1', 1),
            HeaderPattern(re.compile(r'^(##)\s+(.+)'), 'markdown_h2', 2),
            HeaderPattern(re.compile(r'^(###)\s+(.+)'), 'markdown_h3', 3),
            HeaderPattern(re.compile(r'^(####)\s+(.+)'), 'markdown_h4', 4),
            HeaderPattern(re.compile(r'^(#####)\s+(.+)'), 'markdown_h5', 5),
            HeaderPattern(re.compile(r'^(######)\s+(.+)'), 'markdown_h6', 6),
        ]

    # [FIXED] --- 누락되었던 is_list_type 헬퍼 메서드 추가 ---
    def is_list_type(self, type_name: str) -> bool:
        """주어진 타입이 연속성을 가지는 목록 형태인지 확인합니다."""
        return type_name in ['outline_num', 'outline_kor', 'outline_paren_num', 'outline_paren_kor', 'bullet']

    def get_searchable_prefix_patterns(self) -> List[HeaderPattern]:
        searchable_patterns = []
        patterns_to_search = [
            (r'\b\d+\.\s+', 'outline_num', 3),
            (r'\b[가-하]\.\s+', 'outline_kor', 4),
            (r'\(\s*\d+\s*\)\s+', 'outline_paren_num', 5),
            (r'\(\s*[가-하]\s*\)\s+', 'outline_paren_kor', 6),
            (r'제\s*\d+\s*조\b', 'article', 3),
            (r'제\s*\d+\s*(장|편)\b', 'chapter', 1),
            (r'제\s*\d+\s*(절|관)\b', 'section', 2),
            (r'[-*•]\s+', 'bullet', 7),
        ]
        for pat_str, type_str, rank_val in patterns_to_search:
            searchable_patterns.append(HeaderPattern(re.compile(pat_str), type_str, rank_val))
        return searchable_patterns

    def detect_header(self, line: str) -> Optional[Tuple[int, str, str, str]]:
        stripped = line.strip()
        if not stripped: return None
        md_match = re.match(r'^(#{1,6})\s*(.*)$', stripped)
        body = md_match.group(2).strip() if md_match else stripped
        cleaned_body = re.sub(r'^[ *_`]+|[ *_`]+$', '', body)

        for p in self.outline_patterns:
            match = p.pattern.match(cleaned_body)
            if match:
                groups = match.groups()
                prefix_content = ""
                if p.type == 'bullet':
                    prefix_content = cleaned_body[0]
                elif len(groups) == 2:
                    prefix_content = groups[0]
                else:
                    prefix_content = match.group(0).replace(groups[-1], '').strip()
                
                final_text = body
                if body.startswith(prefix_content):
                    final_text = body[len(prefix_content):].lstrip()
                elif cleaned_body.startswith(prefix_content):
                    offset = len(body) - len(cleaned_body)
                    text_start_in_body = cleaned_body.find(prefix_content) + len(prefix_content)
                    final_text = body[text_start_in_body + offset:].lstrip()
                return p.rank, final_text.strip(), prefix_content.strip(), p.type

        if md_match:
            original_md_prefix = md_match.group(1)
            for p in self.markdown_patterns:
                if p.pattern.match(stripped):
                    return p.rank, body, original_md_prefix, p.type
        return None

class Node:
    def __init__(self, text: str, level: int, rank: int, prefix: str = "", source_file: str = "", start_line: int = 0, detected_type: str = "unknown"):
        self.text, self.level, self.rank, self.prefix = text, level, rank, prefix
        self.type = detected_type
        self.children: List["Node"] = []
        self.source_file, self.start_line = source_file, start_line
        self.content_lines: List[str] = []
        self.parent: Optional["Node"] = None

    def formatted(self) -> str:
        return f"{self.prefix} {self.text}".strip()

    def get_full_content(self) -> str:
        header = self.formatted()
        content = "\n".join(self.content_lines)
        return f"{header}\n{content}".strip()

    def get_hierarchy_path(self) -> List[str]:
        path, current = [], self
        while current and current.parent:
            path.insert(0, current.formatted())
            current = current.parent
        return path

    def get_total_text_size(self) -> int:
        size = len(self.get_full_content())
        for child in self.children:
            size += child.get_total_text_size()
        return size
    
    def get_aggregated_content(self) -> str:
        content_parts = [self.get_full_content()]
        for child in self.children:
            child_content = child.get_aggregated_content()
            if child_content.strip():
                content_parts.append(child_content)
        return "\n\n".join(content_parts)

    def pretty_print(self, indent: str = ""):
        if self.text != "ROOT":
            content_info = f" (content lines: {len(self.content_lines)})" if self.content_lines else ""
            print(f"{indent}└─ (L{self.level}, R{self.rank})[{self.type}] {self.formatted()[:60]}...{content_info}")
        for child in self.children:
            child.pretty_print(indent + "  ")

    def get_pretty_print_str(self) -> str:
        lines = []
        def _traverse(n: "Node", indent: str = ""):
            if n.text != "ROOT":
                content_info = f" (content lines: {len(n.content_lines)})" if n.content_lines else ""
                lines.append(f"{indent}└─ (L{n.level}, R{n.rank})[{n.type}] {n.formatted()[:60]}...{content_info}")
            for child in n.children:
                _traverse(child, indent + "  ")
        _traverse(self)
        return "\n".join(lines)

class AdvancedStructuredDocumentParser:
    def __init__(self, pattern_detector: Optional[HierarchicalPatternDetector] = None):
        self.pattern_detector = pattern_detector or HierarchicalPatternDetector()

    def build_tree(self, lines: List[str], source_file: str = "") -> Node:
        root = Node("ROOT", level=0, rank=0, source_file=source_file, detected_type='root')
        stack = [root]
        for i, line in enumerate(lines):
            header_info = self.pattern_detector.detect_header(line)
            if header_info:
                rank, text, prefix, detected_type = header_info
                parent = self._find_parent_with_context(stack, rank, detected_type)
                level = parent.level + 1
                node = Node(text, level, rank, prefix, source_file, i, detected_type)
                node.parent = parent
                parent.children.append(node)
                new_stack = []
                curr = node
                while curr:
                    new_stack.insert(0, curr)
                    curr = curr.parent
                stack = new_stack
            elif line.strip():
                stack[-1].content_lines.append(line)
        return root

    def _find_parent_with_context(self, stack: List[Node], new_rank: int, new_type: str) -> Node:
        if self.pattern_detector.is_list_type(new_type):
            for i in range(len(stack) - 1, 0, -1):
                if stack[i].type == new_type:
                    return stack[i].parent
        for i in range(len(stack) - 1, -1, -1):
            if stack[i].rank < new_rank:
                return stack[i]
        return stack[0]

    def tree_to_chunks(self, node: Node, config: Config) -> List[Dict]:
        chunks = []
        if node.text == "ROOT" and node.content_lines:
            preamble_content = "\n".join(node.content_lines).strip()
            if preamble_content:
                for content_part in self._split_text_if_needed(preamble_content, config):
                    chunks.append(self._create_chunk_dict(
                        content=content_part, source_file=node.source_file,
                        chunk_type="preamble", level=0, rank=0,
                        hierarchy_path=["Preamble"], detected_type="preamble"
                    ))
        for child in node.children:
            chunks.extend(self._chunk_recursively(child, config))
        return chunks

    def _chunk_recursively(self, node: Node, config: Config) -> List[Dict]:
        total_size = node.get_total_text_size()
        if total_size > config.MIN_CHUNK_SIZE and total_size <= config.MAX_CHUNK_SIZE:
            return [self._create_node_chunk(node, "hierarchical")]

        chunks = []
        node_content = node.get_full_content()
        if len(node_content.strip()) > config.MIN_ABS_CHUNK_SIZE:
             for content_part in self._split_text_if_needed(node_content, config):
                chunks.append(self._create_chunk_dict(
                    content=content_part, source_file=node.source_file,
                    chunk_type="section_content", level=node.level, rank=node.rank,
                    hierarchy_path=node.get_hierarchy_path(), detected_type=node.type
                ))
        
        child_group, group_size = [], 0
        for child in node.children:
            child_size = child.get_total_text_size()
            if (group_size + child_size > config.MAX_CHUNK_SIZE and child_group) or (child_size > config.TARGET_CHUNK_SIZE):
                if child_group:
                    chunks.extend(self._process_child_group(child_group, node, config))
                    child_group, group_size = [], 0
                chunks.extend(self._chunk_recursively(child, config))
            else:
                child_group.append(child)
                group_size += child_size
        
        if child_group:
            chunks.extend(self._process_child_group(child_group, node, config))
        return chunks

    def _process_child_group(self, group: List[Node], parent: Node, config: Config) -> List[Dict]:
        if len(group) == 1:
            return self._chunk_recursively(group[0], config)
        else:
            return [self._create_grouped_chunk(group, parent)]

    def _split_text_if_needed(self, text: str, config: Config) -> List[str]:
        if len(text) <= config.MAX_CHUNK_SIZE:
            return [text]
        
        sentences = re.split(r'(?<=[.?!])\s+', text.replace('\n', ' '))
        parts, current_part = [], ""
        for sentence in sentences:
            if len(current_part) + len(sentence) + 1 > config.TARGET_CHUNK_SIZE and current_part:
                parts.append(current_part.strip())
                current_part = ""
            current_part += (sentence + " ")
        if current_part:
            parts.append(current_part.strip())
            
        final_parts = []
        for part in parts:
            if len(part) > config.MAX_CHUNK_SIZE:
                for i in range(0, len(part), config.TARGET_CHUNK_SIZE):
                    final_parts.append(part[i:i + config.TARGET_CHUNK_SIZE])
            else:
                final_parts.append(part)
        return final_parts

    def _create_grouped_chunk(self, nodes: List[Node], parent: Node) -> Dict:
        content = "\n\n".join([n.get_aggregated_content() for n in nodes])
        first_node = nodes[0]
        return self._create_chunk_dict(
            content=content, source_file=parent.source_file,
            chunk_type="grouped_siblings", level=first_node.level,
            rank=first_node.rank,
            hierarchy_path=parent.get_hierarchy_path() + [f"Grouped ({len(nodes)} items)"],
            detected_type="group"
        )

    def _create_node_chunk(self, node: Node, chunk_type: str) -> Dict:
        return self._create_chunk_dict(
            content=node.get_aggregated_content(), source_file=node.source_file,
            chunk_type=chunk_type, level=node.level, rank=node.rank,
            hierarchy_path=node.get_hierarchy_path(), detected_type=node.type
        )
    
    def _create_chunk_dict(self, **kwargs) -> Dict:
        chunk_data = kwargs.copy()
        chunk_data['size'] = len(chunk_data.get('content', ''))
        chunk_data['chunk_id'] = str(uuid.uuid4())
        return chunk_data

    def tree_to_structured_md(self, node: Node) -> str:
        pretty_print_str = node.get_pretty_print_str()
        md_lines = []
        def _traverse(n: Node, indent: str = ""):
            if n.text != "ROOT":
                content_info = f" (content lines: {len(n.content_lines)})" if n.content_lines else ""
                md_lines.append(f"{indent}* (L{n.level}, R{n.rank})[{n.type}] {n.formatted()}{content_info}")
            if n.content_lines:
                 for line in n.content_lines:
                     md_lines.append(f"{indent}  > {line}")
            for child in n.children:
                _traverse(child, indent + "  ")
        _traverse(node)
        structured_md_str = "\n".join(md_lines)
        return f"## Document Structure (Pretty Print)\n\n```\n{pretty_print_str}\n```\n\n---\n\n## Document Content (Structured)\n\n{structured_md_str}"

class ContextualChunkEmbedder:
    def __init__(self, embed_model: Any):
        self.embed_model = embed_model

    def embed_chunks(self, chunks: List[Dict]) -> List[np.ndarray]:
        texts_to_embed = [self._create_contextual_text(c) for c in chunks]
        if not texts_to_embed: return []
        return self.embed_model.embed_documents(texts_to_embed)

    def _create_contextual_text(self, chunk: Dict) -> str:
        hierarchy_path = chunk.get('hierarchy_path', [])
        hierarchy_prefix = f"[HIERARCHY: {' > '.join(hierarchy_path)}]" if hierarchy_path else ""
        content = chunk.get('content', '')
        return f"{hierarchy_prefix}\n\n{content}" if hierarchy_prefix else content

class RAGProcessor:
    def __init__(self, config: Config):
        self.config = config
        self.parser = AdvancedStructuredDocumentParser()
        self.total_chunks = 0
        self.embed_model, self.client, self.contextual_embedder = None, None, None

        if not self.config.TEST_MODE:
            try:
                if self.config.EMBED_MODEL_TYPE == 'huggingface':
                    print(f"🤗 HuggingFace 임베딩 모델을 초기화합니다: {self.config.EMBED_MODEL_NAME}")
                    self.embed_model = HuggingFaceEmbeddings(
                        model_name=self.config.EMBED_MODEL_NAME,
                        model_kwargs={'device': 'cuda'},
                        encode_kwargs={'normalize_embeddings': True}
                    )
                elif self.config.EMBED_MODEL_TYPE == 'openai':
                    print(f"🤖 OpenAI 임베딩 모델을 초기화합니다: {self.config.EMBED_MODEL_NAME}")
                    self.embed_model = OpenAIEmbeddings(model=self.config.EMBED_MODEL_NAME)
                else:
                    raise ValueError(f"지원하지 않는 임베딩 모델 타입입니다: {self.config.EMBED_MODEL_TYPE}")

                self.client = QdrantClient(url=self.config.QDRANT_URL, prefer_grpc=True)
                self.contextual_embedder = ContextualChunkEmbedder(self.embed_model)
                self.client.recreate_collection(
                    collection_name=self.config.COLLECTION_NAME,
                    vectors_config=rest.VectorParams(size=self.config.VECTOR_SIZE, distance=rest.Distance.COSINE),
                )
                print(f"✅ Qdrant 컬렉션 '{self.config.COLLECTION_NAME}' 초기화 완료 (벡터 크기: {self.config.VECTOR_SIZE})")
            except Exception as e:
                print(f"초기화 오류: {e}\nAPI 키, 서버 연결 또는 모델 설정을 확인하세요.")
                raise
        else:
            print("🧪 테스트 모드로 실행 중입니다. 임베딩 및 DB 저장을 건너뜁니다.")

    def run(self):
        if not os.path.isdir(self.config.DATA_DIR):
            print(f"오류: 데이터 디렉터리 '{self.config.DATA_DIR}'를 찾을 수 없습니다.")
            return
        if self.config.OUTPUT_DIR:
            os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
            print(f"📄 출력 파일들은 '{self.config.OUTPUT_DIR}'에 저장됩니다.")

        filenames = [f for f in os.listdir(self.config.DATA_DIR) if os.path.isfile(os.path.join(self.config.DATA_DIR, f))]
        if not filenames:
            print(f"'{self.config.DATA_DIR}' 디렉터리에 처리할 문서가 없습니다.")
            return

        for filename in tqdm(filenames, desc="전체 문서 처리"):
            self._process_file(filename)
        self._print_summary()

    def _split_agglomerated_headers(self, lines: List[str]) -> List[str]:
        processed_lines = []
        searchable_patterns = self.parser.pattern_detector.get_searchable_prefix_patterns()

        for line in lines:
            stripped_line = line.strip()
            if not stripped_line or not self.parser.pattern_detector.detect_header(stripped_line):
                processed_lines.append(line)
                continue

            split_candidates = []
            for p in searchable_patterns:
                for match in re.finditer(p.pattern, stripped_line):
                    if match.start() > 0:
                        split_candidates.append(match.start())
            
            if not split_candidates:
                processed_lines.append(line)
                continue

            confirmed_positions = []
            for pos in sorted(list(set(split_candidates))):
                if self.parser.pattern_detector.detect_header(stripped_line[pos:]):
                    confirmed_positions.append(pos)
            
            if not confirmed_positions:
                processed_lines.append(line)
                continue

            last_cut = 0
            for pos in confirmed_positions:
                part = line[last_cut:pos].strip()
                if part: processed_lines.append(part)
                last_cut = pos
            
            last_part = line[last_cut:].strip()
            if last_part: processed_lines.append(last_part)

        return processed_lines

    def _process_file(self, filename: str):
        filepath = os.path.join(self.config.DATA_DIR, filename)
        print(f"\n--- 처리 중: {filename} ---")
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = [re.sub(re.compile('<.*?>'), '', line.rstrip('\n')) for line in f]

            lines = self._split_agglomerated_headers(lines)

            print("  📊 계층 구조 분석 중...")
            tree = self.parser.build_tree(lines, source_file=filename)
            tree.pretty_print()

            print("  🔄 '적응형 재귀 청킹' 적용 중...")
            chunks = self.parser.tree_to_chunks(tree, self.config)
            
            original_chunk_count = len(chunks)
            chunks = [chunk for chunk in chunks if chunk['size'] > self.config.MIN_ABS_CHUNK_SIZE]
            if len(chunks) < original_chunk_count:
                print(f"  🗑️  후처리: 너무 작은 청크 {original_chunk_count - len(chunks)}개를 제거했습니다.")

            self.total_chunks += len(chunks)
            self._print_chunk_analysis(chunks)

            if self.config.OUTPUT_DIR:
                self._save_outputs(tree, chunks, filename)
            if not self.config.TEST_MODE:
                self._embed_and_store(chunks, filepath)
            else:
                print(f"  ✅ 적응적 청킹 완료: {len(chunks)}개 청크 생성 (저장 안 함)")
        except Exception as e:
            print(f"  ❌ 파일 처리 중 오류 발생: {filename}, 오류: {e}")
            import traceback
            traceback.print_exc()

    def _print_chunk_analysis(self, chunks: List[Dict]):
        if not chunks: return
        sizes = [chunk.get('size', 0) for chunk in chunks]
        types = [chunk.get('chunk_type', 'unknown') for chunk in chunks]
        print(f"  📈 청크 분석:")
        print(f"    - 총 청크 수: {len(chunks)}")
        if sizes:
            print(f"    - 평균 크기: {np.mean(sizes):.0f} 문자")
            print(f"    - 최소/최대 크기: {min(sizes)}/{max(sizes)} 문자")
            print(f"    - 청크 유형별 개수: {dict(zip(*np.unique(types, return_counts=True)))}")

    def _save_outputs(self, tree: Node, chunks: List[Dict], filename: str):
        base_filename = os.path.splitext(filename)[0]
        md_content = self.parser.tree_to_structured_md(tree)
        md_output_path = os.path.join(self.config.OUTPUT_DIR, f"{base_filename}_structure.md")
        with open(md_output_path, "w", encoding="utf-8") as f: f.write(md_content)
        print(f"  📝 마크다운 구조 파일 저장 완료: {md_output_path}")

        json_output_path = os.path.join(self.config.OUTPUT_DIR, f"{base_filename}_chunks.json")
        with open(json_output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=4)
        print(f"  📝 JSON 청크 파일 저장 완료: {json_output_path}")

    def _embed_and_store(self, chunks: List[Dict], filepath: str):
        print(f"  🔄 컨텍스트 보강 임베딩 및 저장 중... ({len(chunks)}개 청크)")
        if not chunks: return
        
        embeddings = self.contextual_embedder.embed_chunks(chunks)
        points = []
        file_metadata = self._get_file_metadata(filepath)
        for chunk, embedding in zip(chunks, embeddings):
            payload = {
                "text": chunk.get('content'), "source": chunk.get('source_file'),
                "chunk_type": chunk.get('chunk_type'), "level": chunk.get('level'),
                "rank": chunk.get('rank'), "hierarchy": chunk.get('hierarchy_path'),
                "detected_type": chunk.get('detected_type'), "size": chunk.get('size'),
                **file_metadata
            }
            points.append(rest.PointStruct(
                id=chunk.get('chunk_id'), vector=embedding.tolist(), payload=payload
            ))
        
        if points:
            self.client.upsert(collection_name=self.config.COLLECTION_NAME, points=points, wait=True)
        print(f"  ✅ 완료: {len(chunks)}개 청크 생성 및 저장")

    def _print_summary(self):
        print(f"\n🎉 전체 처리 완료!")
        if not self.config.TEST_MODE:
            try:
                collection_info = self.client.get_collection(collection_name=self.config.COLLECTION_NAME)
                print(f"  - 총 저장된 벡터 수: {collection_info.points_count}")
            except Exception as e:
                print(f"  - 컬렉션 정보 조회 실패: {e}")
        print(f"  - 생성/확인된 총 청크 수: {self.total_chunks}개")

    @staticmethod
    def _get_file_metadata(file_path: str) -> Dict[str, Any]:
        stat = os.stat(file_path)
        return {
            "file_path": file_path, "file_name": os.path.basename(file_path),
            "file_type": os.path.splitext(file_path)[1], "file_size": stat.st_size,
            "creation_date": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "last_modified_date": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }

if __name__ == "__main__":
    config = Config(
        DATA_DIR="/home/coder/project/data_job/data/md",
        OUTPUT_DIR="/home/coder/project/data_job/output",
        TEST_MODE=True,
        EMBED_MODEL_TYPE="huggingface",
        EMBED_MODEL_NAME="BAAI/bge-large-ko-v1.5",
        VECTOR_SIZE=1024,
        MIN_CHUNK_SIZE=150,
        MAX_CHUNK_SIZE=1200,
        TARGET_CHUNK_SIZE=600,
        MIN_ABS_CHUNK_SIZE=50
    )
    processor = RAGProcessor(config)
    processor.run()
