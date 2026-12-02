# The Prism image: the service (prism-serve), the worker (prism-worker), migrations
# (prism-migrate) and the pipeline commands. Models and data are mounted, never baked in;
# settings come from PRISM__ variables and secrets from mounted files.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN useradd --create-home --uid 10001 prism

# PyTorch from its CPU index first (the default wheel carries the GPU runtime), then the rest.
COPY requirements-base.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0" \
 && pip install -r requirements-base.txt

# Editable installs: the code finds config.yaml and the generator its spec beside the source.
# The generator with its own requirements: the Indian track checks every request against its
# contract, which imports them.
COPY generator ./generator
RUN pip install -e ./generator
COPY pyproject.toml config.yaml README.md LICENSE ./
COPY src ./src
COPY simulator ./simulator
RUN pip install --no-deps -e . \
 && mkdir -p models data reports \
 && chown -R prism:prism /app

USER prism
ENV PRISM__API__HOST=0.0.0.0
EXPOSE 8000
CMD ["prism-serve"]
