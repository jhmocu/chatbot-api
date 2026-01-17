import torch
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder

app = FastAPI()

# 1. 하드웨어 가속 설정 (M4의 MPS 또는 서버의 CUDA 자동 선택)
if torch.backends.mps.is_available():
    device = "mps"  # 맥북 M4 가속
elif torch.cuda.is_available():
    device = "cuda" # GPU 서버 가속
else:
    device = "cpu"

print(f"🚀 모델이 {device} 장치에서 로드됩니다.")

# 2. 모델 로드 (장치 명시)
embed_model = SentenceTransformer('jhgan/ko-sroberta-multitask', device=device)
rerank_model = CrossEncoder('BAAI/bge-reranker-v2-m3', device=device)

# 데이터 규격 정의
class EmbedRequest(BaseModel):
    text: str

class RerankRequest(BaseModel):
    pairs: List[List[str]]

@app.get("/health")
async def health_check():
    return {"status": "ok", "device": device}

@app.post("/embed")
async def embed(data: EmbedRequest):
    # 단일 텍스트 임베딩
    vector = embed_model.encode(data.text).tolist()
    return {"vector": vector}

@app.post("/rerank")
async def rerank(data: RerankRequest):
    # 문장 쌍 리랭킹
    scores = rerank_model.predict(data.pairs)
    return {"scores": scores.tolist()}

if __name__ == "__main__":
    import uvicorn
    # 도커 내부에서는 0.0.0.0으로 띄워야 외부 통신이 가능함
    uvicorn.run(app, host="0.0.0.0", port=8001)