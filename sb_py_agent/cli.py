"""Command-line access to single turns and interactive conversations."""

import argparse
from pathlib import Path
import sys

from openai import Omit, omit
from openai.types.chat.completion_create_params import ResponseFormat
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from pydantic import TypeAdapter
from termcolor import colored, cprint

from .agent import Agent
from .config import AgentConfig

# spell: ignore cprint

def main() -> None:
    parser = argparse.ArgumentParser(description='Chat with an LLM that can execute sandboxed Python and Bash.')
    parser.add_argument('--config', default='config.json5', help='JSON5 configuration file (default: config.json5)')
    parser.add_argument('--reasoning', choices=('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
        help='Override llm.reasoning_effort (support depends on the model/server)')
    parser.add_argument('--plain', metavar='SYSTEM_PROMPT',
        help='Override the system prompt; disable tools, workspace instructions, and sandbox checks')
    parser.add_argument('-v', '--verbose', action='store_true', help='Show reasoning, intermediate messages, and tool calls/results on stderr')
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
    if args.reasoning is not None:
        config = config.model_copy(update={'llm': config.llm.model_copy(update={'reasoning_effort': args.reasoning})})
    if args.plain is not None:
        config = config.model_copy(update={'no_tools': True, 'system_prompt': args.plain})
    if args.verbose:
        config = config.model_copy(update={'print_thinking': True, 'print_tool_calls': True})
    with Agent(config) as agent:
        if prompt is not None:
            answer = agent.new_chat().run(prompt, response_format=response_format)
            if isinstance(response_format, Omit):
                cprint(answer, 'green')
            else:
                print(answer)
            return
        try:
            if not config.no_tools:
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
            session :PromptSession[str] = PromptSession(ANSI(colored('You: ', 'cyan', attrs=['bold'])))
            while True:
                prompt = session.prompt()
                if prompt.strip():
                    answer = chat.run(prompt, response_format=response_format)
                    if isinstance(response_format, Omit):
                        cprint(answer, 'green')
                    else:
                        print(answer)
        except (EOFError, KeyboardInterrupt):
            print()
