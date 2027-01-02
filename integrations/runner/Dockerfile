FROM python:3.13-slim
WORKDIR /app
COPY runner/requirements.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.txt
COPY runner/pyproject.toml .
COPY runner/src src
RUN pip install --no-cache-dir --no-deps . && pip check
USER 10001:10001
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python","-m","chaoslab_runner"]
