FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 7860

# Défaut : API FastAPI. Pour Gradio :
#   docker run -p 7860:7860 <img> python -m app.gradio_app
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
