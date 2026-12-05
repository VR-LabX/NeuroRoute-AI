FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/app \
    PORT=8000 \
    EMBEDDING_PROVIDER=onnx \
    NEUROROUTE_DATA_DIR=/tmp/neuroroute_data \
    NEUROROUTE_EVAL_DIR=/tmp/neuroroute_data/evals \
    VECTOR_DB_DIR=/tmp/neuroroute_data/chroma_db

WORKDIR /app

COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt

# Pre-cache lightweight 384-d ONNX MiniLM embedder (~80MB, zero PyTorch; fits Render 512MB Free Tier)
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ONNXMiniLM_L6_V2()(['neuroroute warmup'])"

COPY api/ ./api/
COPY packages/ ./packages/
COPY evals/datasets/ ./evals/datasets/
COPY evals/reports/phase6_controlled_live_v2_20261205/ ./evals/reports/phase6_controlled_live_v2_20261205/

RUN mkdir -p /tmp/neuroroute_data/evals/reports /tmp/neuroroute_data/evals/policies /tmp/neuroroute_data/chroma_db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

# Single uvicorn worker required for in-memory SSE EventBus + SQLite WAL persistence
CMD ["sh", "-c", "mkdir -p /tmp/neuroroute_data/evals/reports /tmp/neuroroute_data/evals/policies /tmp/neuroroute_data/chroma_db && uvicorn api.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
