#!/bin/bash
set -euxo pipefail

# docker pull python:3.13-trixie

mkdir -vp /tmp/test-work

docker run --rm -i \
    --pull=never \
    --network=none \
    --read-only \
    --user="$(id -u):$(id -g)" \
    --cap-drop=ALL \
    --security-opt=no-new-privileges=true \
    --pids-limit=64 \
    --memory=512m \
    --memory-swap=512m \
    --cpus=1 \
    --mount type=bind,src=/tmp/test-work,dst=/work \
    --workdir=/work \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777 \
    --env HOME=/tmp \
    --entrypoint python \
    python:3.13-trixie \
    -B -c 'from pathlib import Path; print(list(Path(".").iterdir()))'
