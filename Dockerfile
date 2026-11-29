FROM python:3.12-slim

WORKDIR /app

# Copy requirements and install before copying the code for efficient caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files, model, configuration, and source
COPY app/ app/
COPY models/ models/
COPY params.yaml .
COPY src/ src/

ENV PYTHONPATH=/app/src:/app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
