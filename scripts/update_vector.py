import os
import requests
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

# 1. 초기 설정: 환경 변수 우선, 개발 시에는 localhost 기본값
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:8001")
INDEX_NAME = "lms_menu_vector"

# Elasticsearch 연결
try:
    es = Elasticsearch(ES_URL)
except Exception as e:
    print(f"❌ ES 연결 실패: {e}")

def get_vector_from_server(text):
    """GPU 서버의 Model-API를 통해 벡터를 생성합니다."""
    try:
        # /embed 엔드포인트 호출
        response = requests.post(f"{MODEL_SERVER_URL}/embed", json={"text": text})
        response.raise_for_status()
        return response.json()["vector"]
    except Exception as e:
        print(f"❌ 벡터 생성 실패: {e}")
        return None

def update_all_vectors():
    print(f"1. {ES_URL}에서 데이터를 가져오는 중...")
    
    # 전체 문서 검색
    try:
        res = es.search(index=INDEX_NAME, query={"match_all": {}}, size=1000)
        hits = res['hits']['hits']
    except Exception as e:
        print(f"❌ 데이터 조회 실패: {e}")
        return
    
    if not hits:
        print("업데이트할 데이터가 없습니다.")
        return

    print(f"2. 총 {len(hits)}개의 문서에 대해 서버({MODEL_SERVER_URL}) 벡터 생성을 시작합니다.")
    
    actions = []
    for hit in hits:
        doc_id = hit['_id']
        source = hit['_source']
        
        # 메뉴명과 설명을 합쳐서 문맥 생성
        combined_text = f"{source.get('menu_name', '')} {source.get('description', '')}"
        
        # [변경 포인트] 로컬 모델 로드 대신 서버 API 호출
        vector = get_vector_from_server(combined_text)
        
        if vector is None: continue
        
        # Bulk 업데이트 구성
        action = {
            "_op_type": "update",
            "_index": INDEX_NAME,
            "_id": doc_id,
            "doc": {
                "menu_vector": vector
            }
        }
        actions.append(action)

    # 3. Bulk API 실행
    if actions:
        print("3. 엘라스틱서치에 벡터 대량 저장 중...")
        success, _ = bulk(es, actions)
        print(f"✅ 완료! {success}개의 문서 벡터가 최신화되었습니다.")
    else:
        print("업데이트할 액션이 없습니다.")

if __name__ == "__main__":
    update_all_vectors()