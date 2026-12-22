import os

# MLflow would tell its makers what it is used for. It looks at this when it is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
