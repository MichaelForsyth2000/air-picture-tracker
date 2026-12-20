# Air picture tracking service (step 11).
# Build after running scripts/export_service_bundle.py:
#   docker build -t air-picture --build-arg SKLEARN_VERSION=$(python3 -c "import sklearn; print(sklearn.__version__)") .
#   docker run --rm -p 8000:8000 air-picture
FROM python:3.14-slim

# The model bundle is pickled: load it with the same scikit-learn that saved it.
ARG SKLEARN_VERSION
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" "scikit-learn==${SKLEARN_VERSION}"
COPY models/service_bundle.joblib ./models/service_bundle.joblib

ENV BUNDLE_PATH=/app/models/service_bundle.joblib
RUN useradd --create-home runner
USER runner
EXPOSE 8000
CMD ["uvicorn", "air_picture.service:app", "--host", "0.0.0.0", "--port", "8000"]
