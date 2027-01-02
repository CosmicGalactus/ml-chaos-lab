FROM python:3.13-slim
WORKDIR /build
COPY collector/requirements.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.txt
COPY contracts/pyproject.toml contracts/
COPY contracts/src contracts/src
COPY collector/pyproject.toml collector/
COPY collector/src collector/src
RUN pip install --no-cache-dir --no-deps ./contracts ./collector && pip check
USER 10001:10001
WORKDIR /tmp
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
EXPOSE 8080
CMD ["uvicorn", "chaoslab_collector.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
