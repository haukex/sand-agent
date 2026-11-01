"""Count tokens in stdin or files using the configured server's tokenize endpoint."""

import argparse
import fileinput
import os

from openai import OpenAI
from platformdirs import user_config_path

from .config import AgentConfig

# spell: ignore appauthor

def main() -> None:
    parser = argparse.ArgumentParser(description='Count tokens in text using the configured server.')
    parser.add_argument('--config', default=user_config_path('sand-agent', appauthor=False) / 'sandy.config.json5',
        help='JSON5 configuration file (default: %(default)s)')
    parser.add_argument('files', nargs='*', help='UTF-8 input files (default: stdin; use - for stdin)')
    args = parser.parse_args()
    config = AgentConfig.from_file(args.config).llm
    with fileinput.input(files=args.files, encoding='utf-8') as lines:
        content = ''.join(lines)
    with OpenAI(
        base_url=str(config.base_url).rstrip('/').removesuffix('/v1'),
        api_key=os.environ[config.api_key_env] if config.api_key_env else config.api_key.get_secret_value(),
        timeout=config.timeout,
        max_retries=config.max_retries,
    ) as client:
        print(len(client.post(
            '/tokenize',
            body={'model': config.model, 'content': content, 'add_special': False, 'parse_special': False},
            cast_to=dict[str, list[int]],
        )['tokens']))
