# Reproducible environment for the Addendum-10 runs. NOT built or tested on the development host (no Docker there):
# build it and run `make test` before relying on it.
FROM python:3.11.13-slim
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
WORKDIR /work
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN pip install --no-cache-dir -e .
CMD ["python3", "-I", "-m", "pytest", "-q", "tests"]
