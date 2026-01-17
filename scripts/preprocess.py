import os
import datetime
import pandas as pd
import requests
from elasticsearch import Elasticsearch
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 초기 설정 (환경 변수 적용)
# Docker 내부망에서는 'elasticsearch', 외부(로컬)에서는 'localhost'를 바라봅니다.
ES_HOST = os.getenv("ES_URL", "http://localhost:9200")
# Docker 내부망에서는 'model-api', 외부(로컬)에서는 'localhost'를 바라봅니다.
MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:8001")

es = Elasticsearch(ES_HOST)

def get_vector_from_server(text):
    """GPU 서버의 Model-API에 텍스트를 보내 벡터를 받아옵니다."""
    try:
        # /embed 엔드포인트 경로를 명시적으로 추가
        target_url = f"{MODEL_SERVER_URL}/embed" if not MODEL_SERVER_URL.endswith("/embed") else MODEL_SERVER_URL
        response = requests.post(target_url, json={"text": text})
        response.raise_for_status()
        return response.json()["vector"]
    except Exception as e:
        print(f"❌ 벡터 생성 중 오류 발생 (URL: {MODEL_SERVER_URL}): {e}")
        return None

def preprocess_and_index_from_csv(file_path):
    # 2. CSV 파일 불러오기
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig') 
    except Exception as e:
        print(f"❌ 파일을 읽는 중 오류 발생: {e}")
        return

    # 3. Chunking 설정
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    print(f"🚀 {len(df)}개의 데이터 인덱싱을 시작합니다...")

    success_count = 0
    for _, row in df.iterrows():
        menu_name = str(row['menu_name'])
        description = str(row['description'])
        url = str(row['url'])
        category = str(row.get('category', '일반'))

        chunks = text_splitter.split_text(description)
        
        for i, chunk in enumerate(chunks):
            doc_id = f"{menu_name}_{i}"
            
            # [변경 포인트] 로컬 모델 대신 서버 호출
            vector = get_vector_from_server(chunk)
            
            if vector is None: 
                print(f"⚠️ {doc_id} 벡터 생성 실패로 스킵합니다.")
                continue

            doc = {
                "menu_name": menu_name,
                "description": chunk,
                "full_description": description,
                "url": url,
                "category": category,
                "created_at": datetime.datetime.now().isoformat(),
                "menu_vector": vector
            }
            
            try:
                es.index(index="lms_menu_vector", id=doc_id, document=doc)
                success_count += 1
            except Exception as e:
                print(f"❌ ES 인덱싱 오류 ({doc_id}): {e}")
    
    print(f"✅ 인덱싱 완료! 총 {success_count}개의 청크가 저장되었습니다.")

if __name__ == "__main__":
    # 데이터 파일 경로 확인 (상대 경로 주의)
    csv_file_path = "data/dataset.csv" 
    if os.path.exists(csv_file_path):
        preprocess_and_index_from_csv(csv_file_path)
    else:
        print(f"❌ 파일을 찾을 수 없습니다: {csv_file_path}")