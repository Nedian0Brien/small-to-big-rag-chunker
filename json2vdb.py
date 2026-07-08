# 필요한 라이브러리를 설치합니다.
# pip install qdrant-client "llama-index>=0.10.0" llama-index-embeddings-huggingface tqdm torch transformers

import json
import os
import uuid
from typing import List, Optional
from tqdm import tqdm
from qdrant_client import QdrantClient, models
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- 설정 ---
# Qdrant 클라이언트 설정
# 로컬에서 Docker로 Qdrant를 실행하는 경우:
# docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

# 생성할 Qdrant 컬렉션 이름
COLLECTION_NAME = "my_json_collection"

# True로 설정하면 스크립트 실행 시 기존 컬렉션을 삭제하고 새로 만듭니다.
RECREATE_COLLECTION = False

# 읽어올 JSON 파일이 있는 디렉토리 경로
INPUT_DIR = "data"

# 사용할 HuggingFace 임베딩 모델 설정
EMBED_MODEL_NAME = '내부모델주소'  # 여기에 내부 모델 경로 또는 HuggingFace Hub 모델 이름을 입력하세요.
EMBED_MAX_LENGTH = 8192

# 임베딩 생성에 사용할 JSON 필드 지정 (None 또는 빈 리스트일 경우 모든 필드 사용)
# 예: ["title", "description"]
EMBEDDING_FIELDS: Optional[List[str]] = ["title", "category"]

# Qdrant에 업로드할 때 사용할 배치 크기 (메모리나 네트워크 상황에 따라 조절)
QDRANT_UPLOAD_BATCH_SIZE = 100


# --- 스크립트 본문 ---

def setup_qdrant_collection(client: QdrantClient, collection_name: str, vector_size: int, recreate: bool = False):
    """Qdrant 컬렉션을 설정합니다. recreate=True이면 기존 컬렉션을 삭제하고 새로 생성합니다."""
    collection_exists = False
    try:
        client.get_collection(collection_name=collection_name)
        collection_exists = True
    except Exception: # 컬렉션이 존재하지 않거나 연결에 실패하면 예외 발생
         pass # 컬렉션이 존재하지 않음

    if collection_exists:
        if recreate:
            print(f"'{collection_name}' 컬렉션이 이미 존재하여 삭제 후 재생성합니다.")
            client.delete_collection(collection_name=collection_name)
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE
                ),
            )
            print("컬렉션 재생성 완료.")
        else:
            print(f"'{collection_name}' 컬렉션이 이미 존재합니다. 기존 컬렉션을 사용합니다.")
    else:
        print(f"'{collection_name}' 컬렉션이 존재하지 않아 새로 생성합니다.")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE
            ),
        )
        print("컬렉션 생성 완료.")

def load_json_from_directory(dir_path: str) -> List[dict]:
    """지정된 디렉토리에서 모든 JSON 파일을 읽어 하나의 리스트로 합칩니다."""
    all_data = []
    if not os.path.exists(dir_path):
        print(f"오류: '{dir_path}' 디렉토리를 찾을 수 없습니다.")
        return []

    json_files = [f for f in os.listdir(dir_path) if f.endswith('.json')]

    if not json_files:
        print(f"경고: '{dir_path}' 디렉토리에 JSON 파일이 없습니다.")
        return []

    print(f"'{dir_path}' 디렉토리에서 다음 JSON 파일들을 읽습니다: {json_files}")
    for file_name in json_files:
        file_path = os.path.join(dir_path, file_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_data.extend(data)
                else:
                    print(f"경고: '{file_name}' 파일의 최상위 요소가 리스트가 아닙니다. 건너뜁니다.")
        except json.JSONDecodeError:
            print(f"오류: '{file_name}' 파일이 올바른 JSON 형식이 아닙니다. 건너뜁니다.")
        except Exception as e:
            print(f"'{file_name}' 파일을 읽는 중 오류 발생: {e}")

    return all_data

def process_json_to_points(json_data: list, embedding_fields: Optional[List[str]] = None) -> List[models.PointStruct]:
    """JSON 데이터를 Qdrant에 업로드할 PointStruct 객체 리스트로 변환합니다."""
    points = []
    
    print("JSON 데이터 처리 및 벡터 생성을 시작합니다...")
    # tqdm을 사용하여 진행 상황을 시각적으로 표시
    for item in tqdm(json_data, desc="Processing items"):
        if not isinstance(item, dict):
            print(f"경고: 리스트의 요소가 딕셔너리가 아닙니다. 건너뜁니다: {item}")
            continue

        # 1. 텍스트 콘텐츠 생성
        if embedding_fields:
            selected_values = [f"{field}: {item.get(field, '')}" for field in embedding_fields if field in item]
            content_text = " ".join(selected_values)
        else:
            content_text = " ".join(str(value) for value in item.values())

        # 2. 벡터 생성 (LlamaIndex Settings.embed_model 사용)
        vector = Settings.embed_model.get_text_embedding(content_text)

        # 3. 메타데이터(payload) 설정
        # RAG 시스템이 인식할 수 있도록 'text' 필드를 명시적으로 추가합니다.
        payload = item.copy()  # 원본 데이터의 모든 정보를 유지하기 위해 복사
        payload["text"] = content_text # 'text' 키에 임베딩에 사용된 텍스트를 저장

        # Qdrant에 업로드할 PointStruct 생성
        point = models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload=payload
        )
        points.append(point)

    print("데이터 처리 완료.")
    return points

def upload_points_to_qdrant(client: QdrantClient, collection_name: str, points: List[models.PointStruct], batch_size: int):
    """생성된 Point들을 배치 단위로 나누어 Qdrant에 업로드합니다."""
    if not points:
        print("업로드할 데이터가 없습니다.")
        return
        
    print(f"총 {len(points)}개의 데이터를 Qdrant에 업로드를 시작합니다...")
    # tqdm을 사용하여 업로드 진행 상황을 표시합니다.
    for i in tqdm(range(0, len(points), batch_size), desc="Uploading batches"):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=True
        )
    print(f"총 {len(points)}개의 데이터를 '{collection_name}' 컬렉션에 성공적으로 업로드했습니다.")


def main():
    """메인 실행 함수"""
    # 1. 임베딩 모델 로드 및 LlamaIndex 전역 설정
    print(f"임베딩 모델 '{EMBED_MODEL_NAME}'을 로드합니다...")
    # HuggingFaceEmbedding 모델을 초기화하고 전역 설정에 할당합니다.
    # 이렇게 하면 스크립트의 다른 부분에서 Settings.embed_model로 접근할 수 있습니다.
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL_NAME, 
        max_length=EMBED_MAX_LENGTH
    )
    
    # 모델의 벡터 차원 수를 확인하기 위해 테스트 임베딩을 생성합니다.
    try:
        dummy_vector = Settings.embed_model.get_text_embedding("test")
        vector_size = len(dummy_vector)
        print(f"모델 로드 완료. 벡터 차원 수: {vector_size}")
    except Exception as e:
        print(f"임베딩 모델 로드 또는 테스트 중 오류 발생: {e}")
        print("모델 이름이나 경로가 올바른지, 필요한 라이브러리가 모두 설치되었는지 확인해주세요.")
        return

    # 2. Qdrant 클라이언트 초기화
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    print("Qdrant 클라이언트에 연결되었습니다.")

    # 3. Qdrant 컬렉션 설정
    setup_qdrant_collection(client, COLLECTION_NAME, vector_size, recreate=RECREATE_COLLECTION)

    # 4. 지정된 디렉토리에서 모든 JSON 데이터 로드
    all_data = load_json_from_directory(INPUT_DIR)
    if not all_data:
        print("업로드할 데이터가 없습니다. 스크립트를 종료합니다.")
        return
    
    print(f"총 {len(all_data)}개의 데이터를 모든 JSON 파일에서 읽었습니다.")

    # 5. 데이터 처리 및 업로드 실행
    points_to_upload = process_json_to_points(all_data, embedding_fields=EMBEDDING_FIELDS)
    upload_points_to_qdrant(client, COLLECTION_NAME, points_to_upload, batch_size=QDRANT_UPLOAD_BATCH_SIZE)


if __name__ == "__main__":
    main()
