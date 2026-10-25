"""Command-line access to single turns and interactive conversations."""

import argparse
import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from termcolor import colored, cprint

from .agent import Agent
from .config import AgentConfig

# spell: ignore cprint

def main() -> None:
    parser = argparse.ArgumentParser(description='Chat with an LLM that can execute sandboxed Python and Bash.')
    parser.add_argument('--config', default='config.json5', help='JSON5 configuration file (default: config.json5)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Stream reasoning and print tool calls/results to stderr')
    parser.add_argument('prompt', nargs='?', help='Run a single turn; omit for an interactive conversation')
    args = parser.parse_args()
    config = AgentConfig.from_file(args.config)
    if args.verbose:
        config = config.model_copy(update={'print_thinking': True, 'print_tool_calls': True})
    with Agent(config) as agent:
        if args.prompt is not None:
            cprint(agent.new_chat().run(args.prompt), 'green')
            return
        try:
            cprint('Checking sandbox...', 'yellow', file=sys.stderr, flush=True)
            try:
                result = agent.sandbox.run_bash("python -c 'pass'")
                if result.exit_code or result.timed_out or result.output_limit_exceeded or result.oom_killed:
                    raise RuntimeError(f"Test execution failed: {result}")
            except Exception as ex:
                cprint(f"Sandbox check failed: {ex}", 'red', file=sys.stderr, flush=True)
                raise SystemExit(1) from ex
            cprint('Sandbox ready.', 'green', file=sys.stderr, flush=True)
            chat = agent.new_chat()
            input_prompt = colored('You: ', 'cyan', attrs=['bold'])
            session :PromptSession[str]|None = PromptSession(ANSI(input_prompt)) if sys.stdin.isatty() else None
            while True:
                prompt = session.prompt() if session is not None else input(input_prompt)
                if prompt.strip():
                    cprint(chat.run(prompt), 'green')
        except (EOFError, KeyboardInterrupt):
            print()
