FROM python:3.11-slim

WORKDIR /app

# Optional: uncomment only if importing XGBoost fails inside the container
# RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy and install requirements first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy application code, models, prompts, guardrails, and mlops packages
COPY app/ ./app/
COPY src/ ./src/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY prompts/ ./prompts/
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]