"""Command-line access to single turns and interactive conversations."""

import argparse

from .agent import Agent
from .config import AgentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description='Chat with an LLM that can execute sandboxed Python.')
    parser.add_argument('--config', default='config.json5', help='JSON5 configuration file (default: config.json5)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Stream reasoning and print tool calls/results to stderr')
    parser.add_argument('prompt', nargs='?', help='Run a single turn; omit for an interactive conversation')
    args = parser.parse_args()
    config = AgentConfig.from_file(args.config)
    if args.verbose:
        config = config.model_copy(update={'print_thinking': True, 'print_tool_calls': True})
    with Agent(config) as agent:
        chat = agent.new_chat()
        if args.prompt is not None:
            print(chat.run(args.prompt))
            return
        try:
            while True:
                prompt = input('You: ')
                if prompt.strip():
                    print(chat.run(prompt))
        except (EOFError, KeyboardInterrupt):
            print()
