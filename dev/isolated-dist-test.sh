#!/bin/bash
set -euxo pipefail

# This file is based on https://github.com/haukex/my-py-template/blob/main/dev/isolated-dist-test.sh

##### Test distribution in an isolated environment
# This test takes a built .tar.gz distribution (must be passed as first argument)
# and runs the test suite on it in an isolated venv.
###

python3bin="$( "${PYTHON3BIN:-python}" -c 'import sys; print(sys.executable)' )"

usage() { echo "Usage: $0 DIST_FILE" 1>&2; exit 1; }
[[ $# -eq 1 ]] || usage
dist_file="$(realpath "$1")"
test -f "$dist_file" || usage

cd -- "$( dirname -- "${BASH_SOURCE[0]}" )"/..

temp_dir="$( mktemp --directory )"
trap 'set +e; popd; rm -rf "$temp_dir"' EXIT

rsync -a tests "$temp_dir" --exclude=__pycache__
cp config.example.json5 "$temp_dir/"

pushd "$temp_dir"
"$python3bin" -m venv .venv
.venv/bin/python -m pip -q install --upgrade pip
.venv/bin/python -m pip install "${dist_file}[cli]"
.venv/bin/python -I -X dev -X warn_default_encoding -W error -m unittest -v
