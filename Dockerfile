
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/__init__.py src/train.py src/modeling.py src/features.py ./src/
COPY data/ ./data/

RUN python -m src.train

COPY src/api.py ./src/

ENV PORT=8000
EXPOSE ${PORT}

CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port $PORT"]
