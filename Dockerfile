FROM python:3.12-slim AS build
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check
COPY src/ src/
COPY scripts/ scripts/
COPY data/sample/ data/sample/
RUN python scripts/generate_dataset.py && python scripts/train_model.py && python scripts/build_index.py && python scripts/evaluate.py
COPY api/ api/
COPY ui/ ui/
COPY tests/ tests/
COPY pytest.ini .
RUN ruff check src scripts api tests && python -m pytest -q

FROM python:3.12-slim AS api
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY --from=build /usr/local/ /usr/local/
COPY --from=build /app/src/ src/
COPY --from=build /app/api/ api/
COPY --from=build /app/ui/ ui/
COPY --from=build /app/data/sample/ data/sample/
COPY --from=build /app/data/generated/ data/generated/
COPY --from=build /app/artifacts/ artifacts/
RUN chmod -R a+rX /app
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","api.main:app","--host","0.0.0.0","--port","8000"]

FROM nginx:stable-alpine AS web
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY ui/ /usr/share/nginx/html/
