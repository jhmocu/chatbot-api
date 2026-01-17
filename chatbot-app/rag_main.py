import os
import requests
from elasticsearch import Elasticsearch

# 1. API 주소 설정 (환경 변수 우선, 없으면 도커 서비스 이름 기반 기본값 사용)
# 로컬 테스트 시에는 localhost로 자동 전환되도록 기본값을 조정했습니다.
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:8001")
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
MODEL_NAME = os.getenv("MODEL_NAME", "anpigon/eeve-korean-10.8b")

try:
    # Elasticsearch 연결
    es = Elasticsearch(ES_URL)
except Exception as e:
    print(f"Elasticsearch 연결 오류: {e}")

def get_rag_response(user_query, category_filter=None):
    """
    모든 모델 연산을 API 서버로 요청하는 통합 RAG 로직
    """
    # --- STEP 1: 임베딩 생성 (model-api 호출) ---
    try:
        embed_res = requests.post(f"{MODEL_SERVER_URL}/embed", json={"text": user_query})
        embed_res.raise_for_status()
        query_vector = embed_res.json()["vector"]
    except Exception as e:
        return f"임베딩 서버 연결 실패 ({MODEL_SERVER_URL}): {e}"

    # --- STEP 2: 메타데이터 필터 구성 ---
    filter_condition = []
    if category_filter:
        filter_condition.append({"term": {"category": category_filter}})

    # --- STEP 3: Hybrid Retrieval (kNN + BM25) ---
    knn_body = {
        "field": "menu_vector",
        "query_vector": query_vector,
        "k": 15,
        "num_candidates": 50
    }
    if filter_condition: knn_body["filter"] = filter_condition
    
    try:
        knn_res = es.search(index="lms_menu_vector", knn=knn_body, source=["menu_name", "description", "url", "category"])
        
        bm25_query = {
            "bool": {
                "must": [{"multi_match": {"query": user_query, "fields": ["menu_name", "description"]}}]
            }
        }
        if filter_condition: bm25_query["bool"]["filter"] = filter_condition
        
        bm25_res = es.search(index="lms_menu_vector", query=bm25_query, size=15)
    except Exception as e:
        return f"검색 엔진(Elasticsearch) 쿼리 오류: {e}"

    # 결과 통합 및 중복 제거
    combined_hits = {}
    for hit in knn_res['hits']['hits'] + bm25_res['hits']['hits']:
        doc_id = hit['_id']
        if doc_id not in combined_hits:
            combined_hits[doc_id] = hit
    
    candidates = list(combined_hits.values())

    # --- STEP 4: Re-ranking (model-api 호출) ---
    if not candidates:
        return "죄송합니다. 관련 메뉴 정보를 시스템 내에서 찾을 수 없습니다."

    sentence_pairs = [[user_query, hit['_source']['description']] for hit in candidates]
    
    try:
        rerank_res = requests.post(f"{MODEL_SERVER_URL}/rerank", json={"pairs": sentence_pairs})
        rerank_res.raise_for_status()
        rerank_scores = rerank_res.json()["scores"]
    except Exception as e:
        return f"리랭킹 서버 연결 실패 ({MODEL_SERVER_URL}): {e}"

    for i, hit in enumerate(candidates):
        hit['rerank_score'] = rerank_scores[i]

    sorted_hits = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)

    # [가드레일] 최상위 점수 검사
    SCORE_THRESHOLD = 0.3 
    if sorted_hits[0]['rerank_score'] < SCORE_THRESHOLD:
        return "질문하신 내용과 일치하는 공식 메뉴 정보를 찾을 수 없습니다. 정확한 메뉴명을 입력해 주세요."

    final_hits = sorted_hits[:3]

    # --- STEP 5: 컨텍스트 생성 ---
    context_parts = []
    citations = []
    for i, hit in enumerate(final_hits):
        src = hit['_source']
        context_parts.append(f"[{i+1}] 메뉴명: {src['menu_name']}, 내용: {src['description']}")
        citations.append(f"[{i+1}] {src['menu_name']} (바로가기: {src['url']})")

    context_str = "\n".join(context_parts)

    # --- STEP 6: LLM 프롬프트 & API 호출 (Ollama) ---
    prompt = f"""당신은 LMS 전용 비서입니다. [지식]에 근거하여 답변하세요. 
참고한 번호를 [1] 형태로 표시하고, 없는 내용은 지어내지 마세요.

[지식]
{context_str}

사용자 질문: {user_query}
답변:"""

    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False}

    try:
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()
        ai_response = response.json().get('response', "답변 생성 실패")
        return f"{ai_response}\n\n---\n**📍 참고 출처:**\n" + "\n".join(citations)
    except Exception as e:
        return f"LLM 서버(Ollama) 연결 오류: {e}"

# --- 테스트 루프 ---
if __name__ == "__main__":
    print(f"🚀 LMS 챗봇 시스템 가동 (ES: {ES_URL}, Model-API: {MODEL_SERVER_URL})")
    while True:
        user_input = input("\n질문을 입력하세요 (종료 'q'): ")
        if user_input.lower() == 'q': break
        
        result = get_rag_response(user_input)
        print("\n" + "="*60 + "\n" + result + "\n" + "="*60)