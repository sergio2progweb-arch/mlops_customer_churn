
FROM python:3.14-slim

WORKDIR /app

# Dependencias del proyecto
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Código fuente
COPY src/ ./src/

# Puerto de FastAPI
EXPOSE 8000

# Arranque de la API
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
