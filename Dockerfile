# Pipeline image: bkfeed (Plaid fetch) + bkanalysis.
#
# Code only. Config, secrets and data are mounted at runtime (see bkfeed/DESIGN.md, "Running in a container"):
#   /app/config/  bkconfig.ini (read-only)          /secrets  Plaid .env + token store (local disk, read-only)
#   /plaid        raw Plaid files (read-write)       /data     dashboard data folder (read-write)
# The secret files are owner-only, so run the container with the owner's UID (compose: `user:`).
#
# Build from the repo root: see BUILD_HELP.
FROM python:3.11-slim

# Install from a throwaway copy of the source: only the installed packages stay in the image.
# Our own package is built into a wheel first (its setup.py is ours); then everything, dependencies included, is
# installed from wheels only, so no third-party setup script runs during the build.
COPY setup.py /src/
COPY bkanalysis/ /src/bkanalysis/
COPY bkfeed/ /src/bkfeed/
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels /src \
    && pip install --no-cache-dir --only-binary :all: "$(ls /wheels/bkanalysis-*.whl)[feed]" \
    && rm -rf /src /wheels

# Guard: refuse to build if config, data, notebooks or env files made it into the installed code.
RUN pkgs="$(python -c 'import os, bkanalysis, bkfeed; print(os.path.dirname(bkanalysis.__file__), os.path.dirname(bkfeed.__file__))')" \
    && found="$(find $pkgs \( -name '*.ini' -o -name '*.csv' -o -name '*.json' -o -name '*.ipynb' -o -name '.env*' \) -print)" \
    && if [ -n "$found" ]; then echo "Refusing to build: data or config files in the image:"; echo "$found"; exit 1; fi

# config/bkconfig.ini is resolved relative to the working directory, like bkanalysis' config/config.ini.
WORKDIR /app

# Non-root by default (compose overrides the UID to the secrets' owner). Mount points exist so a bare
# `docker run` fails on missing config rather than on missing folders.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/config /secrets /plaid /data \
    && chown appuser:appuser /plaid /data
USER appuser

ENV PLAID_PATH=/plaid \
    SECRETS_PATH=/secrets \
    DATA_PATH=/data \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Main process: the scheduler (refresh at the times in [schedule]). One-off commands in the running container:
# `docker compose exec <service> bkfeed status | fetch [label...] | refresh | reauth <label>`.
ENTRYPOINT ["bkfeed"]
CMD ["serve"]
