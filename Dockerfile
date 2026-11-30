FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres]"

COPY data/sample_docs ./data/sample_docs
COPY data/eval ./data/eval

RUN useradd --create-home --uid 10001 eip && mkdir -p /app/data && chown -R eip /app
USER eip

# Pre-download embedding + reranker models into the image
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

EXPOSE 8000 8001
CMD ["uvicorn", "eip.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
