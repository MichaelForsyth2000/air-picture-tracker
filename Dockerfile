# Air picture tracking service (step 11) and edge node (step 12).
# Build after running scripts/export_service_bundle.py and scripts/export_onnx.py:
#   docker build -t air-picture --build-arg SKLEARN_VERSION=$(python3 -c "import sklearn; print(sklearn.__version__)") .
#   docker run --rm -p 8000:8000 air-picture                     (cloud: scikit-learn models)
#   docker run --rm --cpus 0.5 --memory 512m -e EDGE_MODEL_DIR=/app/models/edge -p 8003:8000 air-picture
#                                                                   (edge: half a CPU, 512 MB, ONNX models)
FROM python:3.14-slim

# The model bundle is pickled: load it with the same scikit-learn that saved it.
ARG SKLEARN_VERSION
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api,edge]" "scikit-learn==${SKLEARN_VERSION}"
COPY models/service_bundle.joblib ./models/service_bundle.joblib
COPY models/edge ./models/edge

ENV BUNDLE_PATH=/app/models/service_bundle.joblib
RUN useradd --create-home runner
USER runner
EXPOSE 8000
CMD ["uvicorn", "air_picture.service:app", "--host", "0.0.0.0", "--port", "8000"]
