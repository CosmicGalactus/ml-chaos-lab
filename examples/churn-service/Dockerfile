FROM python:3.13-slim AS base
WORKDIR /app
COPY examples/churn-service/requirements.txt .
RUN pip install --no-cache-dir --no-deps -r requirements.txt && pip check
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 8100
CMD ["uvicorn", "service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8100", "--no-access-log"]

FROM base AS standalone
COPY examples/churn-service/service.py .
USER 10001:10001

FROM base AS observed
COPY examples/churn-service/telemetry.txt .
RUN pip install --no-cache-dir --no-deps -r telemetry.txt
COPY integrations/contracts ./contracts
COPY integrations/sdk-python ./sdk
RUN pip install --no-cache-dir --no-deps ./contracts ./sdk && pip check
COPY examples/churn-service/service.py .
USER 10001:10001
