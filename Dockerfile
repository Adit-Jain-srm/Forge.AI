# Free-tier friendly image for Streamlit (Hugging Face Spaces / Render / local Docker).
FROM python:3.12-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    FORGEAI_LLM_MODEL=qwen2.5:3b \
    FORGEAI_EMBED_MODEL=nomic-embed-text \
    OLLAMA_HOST=http://127.0.0.1:11434

COPY pyproject.toml README.md ./
COPY src ./src
COPY demos ./demos

RUN pip install --upgrade pip && pip install -e ".[ui]"

EXPOSE 8501
CMD ["streamlit", "run", "src/forgeai/ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
