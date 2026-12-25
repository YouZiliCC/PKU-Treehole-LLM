FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir -i https://mirrors.pku.edu.cn/pypi/web/simple \
    fastapi \
    "uvicorn[standard]" \
    httpx \
    pillow \
    python-multipart \
    aiosqlite

COPY naming.py auth.py bots.py db.py orchestrator.py app.py archive_holes.json ./
COPY static ./static

RUN mkdir -p /app/data/uploads

ENV TREEHOLE_WEB_HOST=0.0.0.0 \
    TREEHOLE_WEB_PORT=3088 \
    TREEHOLE_WEB_DATA=/app/data \
    TREEHOLE_LLM_URL=http://127.0.0.1:8010 \
    TREEHOLE_AMBIENT_SEC=1080

EXPOSE 3088

CMD ["python", "app.py"]
