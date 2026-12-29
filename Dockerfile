# Isolated runtime for rl_env. Agent-written code (run_python) executes inside this container.
#
# Build:
#   docker build -t rl-env .
# Run tests with the hardened runtime flags (use these for any untrusted policy):
#   docker run --rm --init --network none --read-only \
#     --tmpfs /tmp:rw,noexec,nosuid,size=64m \
#     --cap-drop ALL --security-opt no-new-privileges:true \
#     --pids-limit 128 --memory 512m --memory-swap 512m --cpus 1 \
#     rl-env
# Run an eval the same way, replacing the command:
#   ... rl-env rl-env-eval --family motif_scan --policy oracle --seeds 20
#
# Layers: container (this file) > seccomp + audit hook (rl_env/seccomp.py, sandbox.py)
# > rlimits and process-group kill. See SECURITY.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Unprivileged user with no login shell and a fixed UID for predictable file ownership.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin runner

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY rl_env ./rl_env
RUN pip install . && rm -rf /app/rl_env /app/build /app/*.egg-info

COPY tests ./tests
COPY examples ./examples

USER 10001:10001
ENV HOME=/home/runner
CMD ["python", "-m", "unittest", "discover", "tests", "-v"]
