# CPU-only classroom build. Internet required when building for the first time.
FROM python:3.11-slim

WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
# CPU-only wheel avoids downloading large GPU/CUDA dependencies.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
 && python -m pip install --no-cache-dir -r requirements.txt

COPY app.py model_def.py digit_model_config.json digit_model_weights.pt ./ 
COPY Model/ ./Model/
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /service
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
