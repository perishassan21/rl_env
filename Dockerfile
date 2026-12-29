# Isolated runtime for rl_env: untrusted policies execute model-generated code
# (run_python) inside this container, not on the host.
#
# Build:            docker build -t rl-env .
# Run tests:        docker run --rm --network none rl-env
# Run an eval:      docker run --rm --network none rl-env \
#                     rl-env-eval --family motif_scan --policy oracle --seeds 20
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Unprivileged user; the workspace is created per episode under /tmp.
RUN useradd --create-home --uid 10001 runner

WORKDIR /app
COPY pyproject.toml README.md ./
COPY rl_env ./rl_env
RUN pip install . && rm -rf /app/rl_env /app/build /app/*.egg-info

COPY tests ./tests
COPY examples ./examples

USER runner
ENV HOME=/home/runner
CMD ["python", "-m", "unittest", "discover", "tests", "-v"]
