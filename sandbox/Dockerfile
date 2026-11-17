FROM python:3.13-trixie AS sandbox-base

# Render plots without a display and keep Matplotlib's cache in writable temporary storage.
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# Avoid creating large thread pools under the sandbox's CPU and process limits.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# make sandbox-image adds just pyproject.toml to the sandbox build context.
FROM sandbox-base AS documentation-tools
RUN apt-get update \
    && apt-get install --yes --no-install-recommends pandoc \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml install_docs_deps.py /build/
RUN python /build/install_docs_deps.py /build/pyproject.toml
COPY fetch_docs.py docs-sources.json requirements.txt /build/

FROM sandbox-base
COPY --from=offline-docs / /opt/docs
