"""Command-line access to single turns and interactive conversations."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import termios

from openai import Omit, omit
from openai.types.chat.completion_create_params import ResponseFormat
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.input.typeahead import clear_typeahead
from prompt_toolkit.output import create_output
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .agent import Agent, ChatSession
from .config import AgentConfig
from .console import ConsoleRenderer, colored, cprint
from .tools import FunctionTool

# spell: ignore TCIFLUSH cprint tcflush

class QuestionArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    question :str = Field(min_length=1)


def _read_prompt(session :PromptSession[str]) -> str:
    # Discard both keys already read by prompt_toolkit and bytes waiting in the terminal.
    clear_typeahead(session.app.input)
    session.app.input.flush_keys()
    try:
        descriptor = session.app.input.fileno()
        if os.isatty(descriptor):
            termios.tcflush(descriptor, termios.TCIFLUSH)
    except (OSError, ValueError, NotImplementedError, termios.error):
        # Wrapped or closed input streams may not expose a usable terminal descriptor.
        pass
    return session.prompt()


def _ask_user(args :QuestionArguments) -> str:
    cprint('### Question', 'light_green', attrs=['bold'])
    cprint(args.question, 'light_green')
    session :PromptSession[str] = PromptSession(ANSI(colored('Answer: ', 'light_blue', attrs=['bold'])),
        output=create_output(stdout=sys.stderr))
    return _read_prompt(session)


def _run_turn(chat :ChatSession, prompt :str, response_format :ResponseFormat|Omit, *, verbose :bool) -> None:
    # The context ends partial streamed lines even when a request fails or is interrupted.
    with ConsoleRenderer(verbose=verbose) as renderer:
        answer = chat.run(prompt, response_format=response_format, on_message=renderer.callback)
    renderer.print_answer(answer, refusal=chat.last_refusal)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Chat with an LLM that can execute sandboxed Python and Bash.')
    parser.add_argument('--config', default=AgentConfig.default_path(),
        help='JSON5 configuration file (default: %(default)s)')
    workdir_options = parser.add_mutually_exclusive_group()
    workdir_options.add_argument('--workdir', type=Path, metavar='DIR',
        help='Override sandbox.workdir (relative to the current directory; ~ is expanded)')
    workdir_options.add_argument('--new-work', action='store_true',
        help='Create an empty directory for /work, keep it and print its path to stderr on exit')
    workdir_options.add_argument('--tmp-work', action='store_true',
        help='Create an empty directory for /work and delete it on exit')
    parser.add_argument('--ro-data', type=Path, metavar='DIR',
        help='Override sandbox.ro_data, mounted read-only at /data (relative to the current directory; ~ is expanded)')
    parser.add_argument('--reasoning', choices=('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'),
        help='Override llm.reasoning_effort (support depends on the model/server)')
    parser.add_argument('--plain', metavar='SYSTEM_PROMPT',
        help='Override the system prompt; disable default tools, workspace instructions, and sandbox checks')
    parser.add_argument('--questions', action='store_true',
        help='Enable the ask_user(question) tool for free-form questions and answers (requires terminal stdin)')
    parser.add_argument('-v', '--verbose', action='store_true',
        help='Show startup diagnostics, prompts, and tool calls/results, and stream reasoning and assistant text on stderr')
    parser.add_argument('--schema', type=Path, metavar='FILE', help='JSON Schema file for the final response (implies --json)')
    parser.add_argument('--json', action='store_true', dest='json_output', help='Return any JSON object or array, or follow --schema if supplied')
    parser.add_argument('prompt', nargs='?', help='Run a single turn; omit to read redirected stdin or start an interactive terminal conversation')
    return parser


def main() -> None:
    parser = _argument_parser()
    args = parser.parse_args()
    if args.plain is not None and not args.plain:
        parser.error('--plain requires a non-empty system prompt')
    if args.questions and not sys.stdin.isatty():
        parser.error('--questions requires stdin to be connected to a terminal')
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
        config = config.model_copy(update={'no_default_tools': True, 'system_prompt': args.plain})
    with ExitStack() as stack:
        if args.new_work or args.tmp_work:
            args.workdir = Path(stack.enter_context(TemporaryDirectory(prefix='sandy-work-', delete=args.tmp_work))).resolve()
            if args.new_work:
                stack.callback(cprint, f"Temporary workdir retained as {args.workdir}", 'cyan')
        for name, directory in (('workdir', args.workdir), ('ro_data', args.ro_data)):
            if directory is not None:
                config = config.model_copy(update={'sandbox': config.sandbox.model_copy(update={name: directory.expanduser().resolve()})})
        agent = stack.enter_context(Agent(config, tools=[FunctionTool(name='ask_user', arguments=QuestionArguments, handler=_ask_user,
            description='Ask the user a free-form question and wait for their free-form text answer. '
                'Use this tool when you need information or clarification from the user. '
                'The sole argument, "question", is the question to ask; the result is their answer.')] if args.questions else []))
        try:
            if not config.no_default_tools:
                if args.verbose:
                    cprint('Checking sandbox...', 'yellow')
                try:
                    result = agent.sandbox.run_bash("python -c 'pass'")
                    if result.exit_code or result.timed_out or result.output_limit_exceeded or result.oom_killed:
                        raise RuntimeError(f"Test execution failed: {result}")
                except Exception as ex:
                    cprint(f"Sandbox check failed: {ex}", 'red')
                    raise SystemExit(1) from ex
                if args.verbose:
                    cprint('Sandbox ready.', 'green')
            chat = agent.new_chat()
            if args.verbose and not config.no_default_tools:
                cprint(f"Sandbox image: {config.sandbox.image}", 'cyan')
                for name, directory in (
                    ('/work', config.sandbox.workdir), ('/tmp', chat.tmpdir), ('/data (read-only)', config.sandbox.ro_data),
                ):
                    if directory is not None:
                        cprint(f"Host {name}: {directory.expanduser().resolve()}", 'cyan')
            if args.verbose:
                cprint(f"Tools: {', '.join(tool.name for tool in agent.tools) or 'none'}", 'cyan')
            if prompt is not None:
                _run_turn(chat, prompt, response_format, verbose=args.verbose)
                return
            session :PromptSession[str] = PromptSession(ANSI(colored('You: ', 'light_blue', attrs=['bold'])))
            while True:
                prompt = _read_prompt(session)
                if prompt.strip():
                    _run_turn(chat, prompt, response_format, verbose=args.verbose)
        except (EOFError, KeyboardInterrupt):
            print()
