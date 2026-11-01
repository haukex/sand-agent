"""Command-line access to single turns and interactive conversations."""

import argparse
import os
from pathlib import Path
import sys

from openai import Omit, omit
from openai.types.chat.completion_create_params import ResponseFormat
from platformdirs import user_config_path
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from pydantic import TypeAdapter

from ._output import colored, cprint
from .agent import Agent, ChatSession
from .config import AgentConfig

# spell: ignore cprint appauthor

def _print_answer(answer :str, chat :ChatSession, *, print_intermediate :bool) -> None:
    if print_intermediate and sys.stdout.isatty() and sys.stderr.isatty():
        try:
            if os.path.samefile(sys.stdout.fileno(), sys.stderr.fileno()):
                return
        except (OSError, ValueError):
            # Wrapped streams may lack usable file descriptors; keep stdout in that case.
            pass
    cprint(answer, 'red' if chat.messages[-1].get('refusal') else 'light_green', stderr=False)


def main() -> None:
    parser = argparse.ArgumentParser(description='Chat with an LLM that can execute sandboxed Python and Bash.')
    parser.add_argument('--config', default=user_config_path('sand-agent', appauthor=False) / 'sandy.config.json5',
        help='JSON5 configuration file (default: %(default)s)')
    parser.add_argument('--workdir', type=Path, metavar='DIR',
        help='Override sandbox.workdir (relative to the current directory; ~ is expanded)')
    parser.add_argument('--reasoning', choices=('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
        help='Override llm.reasoning_effort (support depends on the model/server)')
    parser.add_argument('--plain', metavar='SYSTEM_PROMPT',
        help='Override the system prompt; disable default tools, workspace instructions, and sandbox checks')
    parser.add_argument('-v', '--verbose', action='store_true',
        help='Stream reasoning and assistant text; show prompts and tool calls/results on stderr')
    parser.add_argument('--schema', type=Path, metavar='FILE', help='JSON Schema file for the final response (implies --json)')
    parser.add_argument('--json', action='store_true', dest='json_output', help='Return any JSON object or array, or follow --schema if supplied')
    parser.add_argument('prompt', nargs='?', help='Run a single turn; omit to read redirected stdin or start an interactive terminal conversation')
    args = parser.parse_args()
    if args.plain is not None and not args.plain:
        parser.error('--plain requires a non-empty system prompt')
    prompt :str|None = args.prompt
    if prompt is None and not sys.stdin.isatty():
        try:
            stdin_prompt :str = sys.stdin.read()
            if not stdin_prompt.strip():
                parser.error('stdin must contain a non-empty prompt')
            prompt = stdin_prompt
        except (OSError, UnicodeError) as ex:
            parser.error(f"Cannot read stdin: {ex}")
    response_format :ResponseFormat|Omit = omit
    if args.schema is not None or args.json_output:
        schema :dict[str, object] = {'type': ['object', 'array']}
        if args.schema is not None:
            try:
                schema = TypeAdapter(dict[str, object]).validate_json(args.schema.expanduser().read_text(encoding='utf-8'), strict=True)
            except (OSError, UnicodeError, ValueError) as ex:
                parser.error(f"Cannot load schema: {ex}")
        response_format = {'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': schema}}
    config = AgentConfig.from_file(args.config)
    if args.workdir is not None:
        config = config.model_copy(update={'sandbox': config.sandbox.model_copy(update={'workdir': args.workdir.expanduser().resolve()})})
    if args.reasoning is not None:
        config = config.model_copy(update={'llm': config.llm.model_copy(update={'reasoning_effort': args.reasoning})})
    if args.plain is not None:
        config = config.model_copy(update={'no_default_tools': True, 'system_prompt': args.plain})
    if args.verbose:
        config = config.model_copy(update={'print_intermediate': True})
    with Agent(config) as agent:
        if prompt is not None:
            chat = agent.new_chat()
            answer = chat.run(prompt, response_format=response_format)
            _print_answer(answer, chat, print_intermediate=config.print_intermediate)
            return
        try:
            if not config.no_default_tools:
                cprint('Checking sandbox...', 'yellow')
                try:
                    result = agent.sandbox.run_bash("python -c 'pass'")
                    if result.exit_code or result.timed_out or result.output_limit_exceeded or result.oom_killed:
                        raise RuntimeError(f"Test execution failed: {result}")
                except Exception as ex:
                    cprint(f"Sandbox check failed: {ex}", 'red')
                    raise SystemExit(1) from ex
                cprint('Sandbox ready.', 'green')
            chat = agent.new_chat()
            session :PromptSession[str] = PromptSession(ANSI(colored('You: ', 'light_blue', attrs=['bold'])))
            while True:
                prompt = session.prompt()
                if prompt.strip():
                    answer = chat.run(prompt, response_format=response_format)
                    _print_answer(answer, chat, print_intermediate=config.print_intermediate)
        except (EOFError, KeyboardInterrupt):
            print()
