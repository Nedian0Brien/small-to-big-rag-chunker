import json
from pathlib import Path
from typing import List

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import get_leaf_nodes
from llama_index.core.schema import BaseNode, NodeRelationship
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.models import Distance, VectorParams

from .types import DocumentTask, HierarchicalRecursiveProcessorConfig


class HierarchicalRecursiveStorage:
    """Qdrant indexing and local debug report output for Small-to-Big nodes."""

    def __init__(self, config: HierarchicalRecursiveProcessorConfig, client):
        self.config = config
        self.client = client

    def recreate_qdrant_collections(self, tasks: List[DocumentTask]) -> None:
        unique_collections = {task.collection_name for task in tasks}
        try:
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
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            print(f"   ✅ 새 컬렉션 생성됨: {col_name}")

    def index_nodes(self, nodes: List[BaseNode], collection_name: str) -> None:
        if not nodes:
            return
        print(f"\n🚀 '{collection_name}' 컬렉션에 노드 업로드 시작 (LlamaIndex Standard)...")

        try:
            vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=collection_name,
                enable_hybrid=False,
                batch_size=self.config.QDRANT_BATCH_SIZE,
            )

            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            VectorStoreIndex(
                nodes,
                storage_context=storage_context,
                show_progress=True,
            )

            print(f"✅ 업로드 완료: {len(nodes)}개 노드가 저장되었습니다.")

        except Exception as e:
            print(f"\n❌ 업로드 실패: {e}")

    def save_nodes_to_json(self, nodes: List[BaseNode], collection_name: str) -> None:
        output_dir = Path(self.config.OUTPUT_DIR) / collection_name
        output_dir.mkdir(parents=True, exist_ok=True)

        unique_sources = {n.metadata.get("source") for n in nodes if n.metadata.get("source")}

        for src in unique_sources:
            src_nodes = [n for n in nodes if n.metadata.get("source") == src]
            if not src_nodes:
                continue

            stem = Path(src).stem
            export_data = []
            for node in src_nodes:
                rels = {}
                for key, value in node.relationships.items():
                    if isinstance(value, list):
                        rels[str(key)] = [item.node_id for item in value if item]
                    elif value:
                        rels[str(key)] = value.node_id
                    else:
                        rels[str(key)] = None

                export_data.append({
                    "id": node.node_id,
                    "text": node.get_content(),
                    "metadata": node.metadata,
                    "relationships": rels,
                })

            with open(output_dir / f"{stem}_debug.json", "w", encoding="utf-8") as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)

    def save_nodes_to_markdown_report(self, nodes: List[BaseNode], collection_name: str) -> None:
        collection_output_dir = Path(self.config.OUTPUT_DIR) / collection_name
        collection_output_dir.mkdir(parents=True, exist_ok=True)
        if not nodes:
            return

        unique_sources = {node.metadata.get("source") for node in nodes if node.metadata.get("source")}

        max_parent_size = max(self.config.PARENT_CHUNK_SIZES)
        max_leaf_size = self.config.LEAF_CHUNK_SIZE

        for source_path_str in unique_sources:
            nodes_for_source = [node for node in nodes if node.metadata.get("source") == source_path_str]
            if not nodes_for_source:
                continue

            source_path = Path(source_path_str)
            filename = source_path.name
            chunk_sizes = [len(n.get_content()) for n in nodes_for_source]
            total_nodes = len(nodes_for_source)
            avg_size = sum(chunk_sizes) / total_nodes if total_nodes else 0

            def is_outlier(node):
                size = node.metadata.get("chunk_size", 0)
                chunk_type = node.metadata.get("chunk_type", "unknown")

                if size < 50:
                    return True, "Too Small (<50)"

                if chunk_type == "leaf":
                    if size > max_leaf_size:
                        return True, f"Too Large (>{max_leaf_size})"
                elif chunk_type.startswith("parent"):
                    if size > max_parent_size:
                        return True, f"Too Large (>{max_parent_size})"

                return False, ""

            def get_snippet(text: str, length: int = 40) -> str:
                clean_text = text.replace("\n", " ").strip()
                return (clean_text[:length] + "...") if len(clean_text) > length else clean_text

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
            report_lines.append("### 📊 통계 요약")
            report_lines.append(f"- **총 노드**: {total_nodes}개 (Parent: {len(parent_nodes)}, Leaf: {len(leaf_nodes)})")
            report_lines.append(f"- **평균 크기**: {avg_size:.1f}자")
            report_lines.append(f"- **설정값**: Parent > {max_parent_size}, Leaf > {max_leaf_size} (Outlier)")
            report_lines.append(f"- **소스**: `{source_path_str}`")
            report_lines.append("\n---\n")

            report_lines.append("### 📑 목차 (Top-Level Parents)")
            for root in sorted(root_nodes, key=lambda n: n.start_char_idx or 0):
                snippet = get_snippet(root.get_content())
                report_lines.append(f"- [{snippet} (ID: {root.node_id[:8]}...)](#{root.node_id})")
            report_lines.append("\n---\n")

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
                with open(output_md_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(report_lines))
                print(f"-> 시각화 리포트를 '{output_md_path}' 파일에 저장했습니다.")
            except Exception as e:
                print(f"오류: 마크다운 리포트 저장 중 문제가 발생했습니다 - {e}")

    @staticmethod
    def summarize_nodes(nodes: List[BaseNode]) -> tuple[int, int]:
        leaf_count = len(get_leaf_nodes(nodes))
        parent_count = len(nodes) - leaf_count
        return parent_count, leaf_count
