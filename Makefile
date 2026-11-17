## To get help on this makefile, run `make help`.
# https://www.gnu.org/software/make/manual/make.html

# This file is based on https://github.com/haukex/my-py-template/blob/main/Makefile

# Adapt these variables for this project:
py_code_locs = sand_agent tests sandbox
# Hint: $(filter-out whatever,$(py_code_locs))
perm_checks = ./* .gitignore .vscode

# The user can change the following on the command line:
PYTHON3BIN = python

.PHONY: help tasklist installdeps test build-check outdated sandbox-image
.PHONY: smoke-checks nix-checks shellcheck ver-checks coverage unittest unittest-core clean
test:   smoke-checks nix-checks shellcheck ver-checks coverage  ## Run all tests
# Reminder: If the `test` target changes, make the appropriate changes to .github/workflows/tests.yml

# spell-checker: ignore txts tasklist installdeps shellcheck FSTYPE MJSON OSTYPE devpod euxo pythonpath rcfile sdist
# spell-checker: ignore igbpyutils ipynb msys mypy noheadings notruncate pipefail pycache pylint pyproject vfat pathlib

SHELL = /bin/bash
.ONESHELL:  # each recipe is executed as a single script

clean:
	@set -uxo pipefail
	git clean -dxf -e '.venv*'

build-check: smoke-checks
	@set -euxo pipefail
	[[ "$$OSTYPE" =~ linux.* ]]
	$(PYTHON3BIN) -m build --sdist
	dist_files=(dist/*.tar.gz)
	$(PYTHON3BIN) -m twine check --strict "$${dist_files[@]}"
	if [[ $${#dist_files[@]} -ne 1 ]]; then echo "More than one dist file:" "$${dist_files[@]}"; exit 1; fi
	PYTHON3BIN="$(PYTHON3BIN)" dev/isolated-dist-test.sh "$${dist_files[0]}"
	echo "$${dist_files[@]}"

DOCKER_BUILD_FLAGS =
DOCS_CACHE_DIR = $(HOME)/.cache/sand-agent-docs
DOCS_CACHE_VERSION = 1
DOCS_BUILD_FLAGS =
sandbox-image:  ## Build the sandbox image as sand-agent-box:latest
	@set -euxo pipefail
	$(PYTHON3BIN) sandbox/build_image.py --cache "$(DOCS_CACHE_DIR)" --cache-version "$(DOCS_CACHE_VERSION)" \
		$(DOCS_BUILD_FLAGS) -- $(DOCKER_BUILD_FLAGS)

tasklist:	## List open tasks.
	@set -uo pipefail
	command grep --color=auto \
		--exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=.ipynb_checkpoints --exclude-dir='.venv*' \
		--exclude-dir='.*cache' --exclude-dir=node_modules --exclude='LICENSE*' --exclude='.*.swp' \
		-Eri '\bto.?do\b'
	set -e
	for gh_proj in $$( git remote -v | perl -wM5.014 -ne 'say $$1 while m{(?:\s|^)https?://(?:www\.)?github\.com/([^/\s]+/[^/\s]+)\.git(?:\s|$$)}ig' | sort -u ); do
		gh_count="$$(curl -sL https://api.github.com/repos/"$$gh_proj" | jq .open_issues_count)"
		if [ -n "$$gh_count" ] && [ "$$gh_count" != "0" ] && [ "$$gh_count" != "null" ]; then
			echo "There are $$gh_count open issues on GitHub $$gh_proj"
		fi
	done

installdeps:  ## Install project dependencies
	@set -euxo pipefail
	$(PYTHON3BIN) -m pip install --upgrade --upgrade-strategy=eager --no-warn-script-location 'pip>=25.1'
	# Note `--editable .` only installs this project as editable, not all deps. It also installs the project's dependencies.
	$(PYTHON3BIN) -m pip install --upgrade --upgrade-strategy=eager --no-warn-script-location --editable '.[cli,docs]' --group dev
	# other examples: git lfs install / npm ci
	$(PYTHON3BIN) dev/patch_lib.py

smoke-checks:  ## Basic smoke tests
	@set -euxo pipefail
	# example: [[ "$$OSTYPE" =~ linux.* ]]  # this project only runs on Linux
	$(PYTHON3BIN) -c 'import sys; sys.exit(0 if sys.version_info.major==3 else 1)'  # make sure we're on Python 3

nix-checks:  ## Checks that depend on a *NIX OS/FS
	@set -euo pipefail
	unreliable_perms="yes"
	if [[ "$$OSTYPE" =~ ^(msys|cygwin)$$ ]]; then  # e.g. Git bash on Windows
		echo "- Assuming unreliable permission bits because OSTYPE=$$OSTYPE"
		set -x
	else
		fstype="$$( findmnt --all --first --noheadings --list --output FSTYPE --notruncate --target . )"
		if [[ "$$fstype" =~ ^(vfat|vboxsf|9p)$$ ]]; then
			echo "- Assuming unreliable permission bits because fstype=$$fstype"
			set -x
		else  # we can probably depend on permission bits being correct
			unreliable_perms=""
			set -x
			$(PYTHON3BIN) -m simple_perms -r $(perm_checks)  # if this errors, run `simple-perms -m ...` for auto fix
			test -z "$$( find . \( -type d -name '.venv*' -prune \) -o \( -iname '*.sh' ! -executable -print \) )"
		fi
	fi
	# exclusions to the following can be done by adding a line `-path '*/exclude/me.py' -o \` after `find`
	find $(py_code_locs) \
		-type f -iname '*.py' -exec \
		$(PYTHON3BIN) -m igbpyutils.dev.script_vs_lib $${unreliable_perms:+"--exec-git"} --notice '{}' +

shellcheck:  ## Run shellcheck
	@set -euxo pipefail
	# https://www.gnu.org/software/findutils/manual/html_mono/find.html
	find . \( -type d \( -name '.venv*' -o -name '.devpod-internal' \) -prune \) -o \( -iname '*.sh' -exec shellcheck '{}' + \)

# A couple of special things about this recipe: the "; \" are needed because the `make` on macOS GH Action runners
# doesn't support .ONESHELL. And there are some workarounds for getting the commands to run in a sandbox as well.
# https://microsoft.github.io/pyright/#/command-line
ver-checks:  ## Checks that depend on the Python version
	@set -euo pipefail; \
	pyright_cfg=".tmp_pyright_config-$$$$.json"; \
	trap 'set +ex; rm -f -- "$$pyright_cfg"' EXIT; \
	$(PYTHON3BIN) -c "import json, pathlib, sys; prefix=pathlib.Path(sys.prefix).resolve(); json.dump({'extends':'./pyproject.toml', \
		'venvPath':str(prefix.parent), 'venv':prefix.name, 'pythonVersion':'.'.join(map(str, sys.version_info[:2]))}, sys.stdout)" \
		> "$$pyright_cfg"; \
	flake8_opts=(--toml-config=pyproject.toml); \
	pylint_opts=(--rcfile=pyproject.toml --recursive=y); \
	if ! $(PYTHON3BIN) -c \
			'import multiprocessing as mp;pool=mp.Pool(1);result=pool.apply(pow,(2,3));pool.close();pool.join(); assert result==8' \
			>/dev/null 2>&1; then \
		flake8_opts+=(--jobs=1); \
		pylint_opts+=(--jobs=1 --persistent=no); \
	fi; \
	set -x; \
	$(PYTHON3BIN) -m pyright --project "$$pyright_cfg" $(py_code_locs); \
	$(PYTHON3BIN) -m mypy --config-file pyproject.toml $(py_code_locs); \
	$(PYTHON3BIN) -m flake8 "$${flake8_opts[@]}" $(py_code_locs); \
	$(PYTHON3BIN) -m pylint "$${pylint_opts[@]}" $(py_code_locs);

outdated:  ## Check installed packages (only) for newer versions - run installdeps first!
	@set -euxo pipefail
	$(PYTHON3BIN) -m pip list --outdated --exclude-editable

unittest:  ## Run unit tests
	$(PYTHON3BIN) -X dev -X warn_default_encoding -W error -m unittest -v

unittest-core:  ## Run library tests without CLI dependencies (requires Docker)
	$(PYTHON3BIN) -X dev -X warn_default_encoding -W error -m unittest -v \
		tests.test_agent tests.test_bash tests.test_config tests.test_docker tests.test_messages \
		tests.test_output tests.test_sandbox_runner tests.test_structured_output tests.test_tools

coverage:  ## Run unit tests with coverage
	@set -euxo pipefail
	# Note: Don't add command-line arguments here, put them in the rcfile
	# We also don't use --fail_under=100 because then the report won't be written.
	$(PYTHON3BIN) -X dev -X warn_default_encoding -W error -m coverage run --rcfile=pyproject.toml
	$(PYTHON3BIN) -m coverage report --rcfile=pyproject.toml
	# $(PYTHON3BIN) -m coverage html --rcfile=pyproject.toml
	$(PYTHON3BIN) -m coverage xml --rcfile=pyproject.toml
	$(PYTHON3BIN) -m coverage json --rcfile=pyproject.toml -o- \
		| perl -wM5.014 -MJSON::PP=decode_json -MTerm::ANSIColor=colored -0777 -ne \
		'$$_=decode_json($$_)->{totals}{percent_covered};print"=> ",colored([$$_==100?"green":"red"],"$$_% Coverage")," <=\n";exit($$_==100?0:1)'

# https://stackoverflow.com/q/8889035
help:   ## Show this help
	@sed -ne 's/^\([^[:space:]]*\):.*##/\1:\t/p' $(MAKEFILE_LIST) | column -t -s $$'\t'
