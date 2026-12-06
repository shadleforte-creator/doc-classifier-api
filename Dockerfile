FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY classifier.py extractor.py logstore.py drift.py service.py ./
COPY models ./models

ENV DOC_API_DB=/data/requests.db
VOLUME /data
EXPOSE 8000

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
