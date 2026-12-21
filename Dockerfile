FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir --no-deps .

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "--factory", "chaoslab.serving.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
