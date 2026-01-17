from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
# 기존 rag_main.py의 함수를 가져옵니다.
from rag_main import get_rag_response 

app = FastAPI()

# LMS 웹사이트에서 API에 접근할 수 있도록 CORS 설정 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # 실제 운영 시에는 LMS 도메인만 허용하도록 수정
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    # 기존에 만든 RAG 로직 호출
    answer = get_rag_response(request.query)
    
    # 결과 리턴 (JSON 형식)
    return {
        "status": "success",
        "response": answer
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)