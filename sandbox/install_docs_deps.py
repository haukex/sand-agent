#!/usr/bin/env python3
"""Install the main project's docs extra without installing its Python 3.14 application."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
import tomllib


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('pyproject', type=Path)
    with parser.parse_args().pyproject.open('rb') as source:
        dependencies :list[str] = tomllib.load(source)['project']['optional-dependencies']['docs']
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', *dependencies], check=True)
