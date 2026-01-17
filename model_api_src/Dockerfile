# GPU 서버용이므로 NVIDIA CUDA 이미지를 베이스로 사용하거나 가벼운 python 이미지를 사용
FROM python:3.9-slim

WORKDIR /app

# 필수 패키지 및 PyTorch 설치 (CUDA 지원 버전)
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    sentence-transformers \
    torch \
    pydantic

# 소스 복사
COPY . .

# 실행
CMD ["python", "main.py"]