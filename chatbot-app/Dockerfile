# 1. 베이스 이미지 설정 (가벼운 slim 버전 사용)
FROM python:3.9-slim

# 2. 작업 디렉토리 설정
WORKDIR /app

# 3. 필수 시스템 패키지 설치 (필요시)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. 의존성 파일 복사 및 설치
# (requirements.txt가 있다면 그것을 사용하고, 없다면 직접 pip 설치)
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    elasticsearch \
    requests \
    pandas \
    langchain-text-splitters

# 5. 소스 코드 전체 복사
COPY . .

# 6. 포트 노출
EXPOSE 8000

# 7. 실행 명령 (FastAPI 서버 가동)
CMD ["uvicorn", "api_server.py:app", "--host", "0.0.0.0", "--port", "8000"]