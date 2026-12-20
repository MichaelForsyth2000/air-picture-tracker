# Air picture tracking service (steps 11-13).
# The image ships the ONNX models (models/edge, committed to the repo), so it can be
# built anywhere, including by GitHub Actions, with no pickled scikit-learn files.
#   docker build -t air-picture .
#   docker run --rm -p 8000:8000 air-picture
#   docker run --rm --cpus 0.5 --memory 512m -p 8003:8000 air-picture     (edge-sized box)
# To run with the scikit-learn bundle instead, mount it and unset EDGE_MODEL_DIR:
#   docker run --rm -p 8000:8000 -e EDGE_MODEL_DIR= -v "$PWD/models:/app/models" air-picture
FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api,edge]"
COPY models/edge ./models/edge

ENV EDGE_MODEL_DIR=/app/models/edge
ENV BUNDLE_PATH=/app/models/service_bundle.joblib
RUN useradd --create-home runner
USER runner
EXPOSE 8000
CMD ["uvicorn", "air_picture.service:app", "--host", "0.0.0.0", "--port", "8000"]
