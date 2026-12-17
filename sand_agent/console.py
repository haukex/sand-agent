"""Console output for applications and the command-line interface."""

from collections.abc import Iterable
import os
import sys
from types import TracebackType
from typing import Self

from pydantic import ValidationError
from termcolor import colored as termcolor_colored

from .agent import BashArguments, PythonArguments
from .messages import MessageCallback, MessageEvent
from .sandbox_runner import SandboxResult
from .tools import ToolError

# spell: ignore cprint

def colored(text :object, color :str, *, attrs :Iterable[str]|None = None) -> str:
    return termcolor_colored(text, color, attrs=attrs, force_color=True, no_color=bool(os.environ.get('NO_COLOR')))


def cprint(text :object, color :str, *, attrs :Iterable[str]|None = None, end :str = '\n', stderr :bool = True) -> None:
    print(colored(text, color, attrs=attrs) if stderr or sys.stdout.isatty() else text,
        end=end, file=sys.stderr if stderr else sys.stdout, flush=True)


class ConsoleRenderer:
    """Render a turn's transcript on stderr and its final answer on stdout.

    Pass ``renderer.callback`` to ``on_message`` inside a with block so interrupted
    streams end on a fresh line. Call ``print_answer`` after the turn succeeds.
    """

    def __init__(self, *, verbose :bool = True):
        self._verbose = verbose
        self._parts :dict[str, list[str]] = {}
        self._section :tuple[int, str]|None = None
        self._line_open = False

    @property
    def callback(self) -> MessageCallback|None:
        """Return this renderer in verbose mode or None to leave streaming off by default."""
        return self if self._verbose else None

    def end_line(self) -> None:
        if self._line_open:
            print(file=sys.stderr, flush=True)
            self._line_open = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type :type[BaseException]|None, _exc_value :BaseException|None, _traceback :TracebackType|None) -> None:
        self.end_line()
        self._parts.clear()
        self._section = None

    def _write(self, event :MessageEvent) -> None:
        if not event.text:
            return
        section = 'Reasoning' if event.category == 'reasoning' else 'Assistant'
        # termcolor names standard ANSI white 'light_grey'; its 'white' is bright white.
        color = 'light_grey' if event.category == 'reasoning' else 'light_green'
        if self._section != (event.response_index, section):
            self.end_line()
            cprint(f"### {section}", color, attrs=['bold'])
            self._section = (event.response_index, section)
        cprint(event.text, 'red' if event.category == 'refusal' else color, end='')
        self._line_open = not event.text.endswith('\n')

    def __call__(self, event :MessageEvent) -> None:
        if not self._verbose:
            return
        if event.category in {'reasoning', 'assistant', 'refusal'}:
            parts = self._parts.setdefault('reasoning' if event.category == 'reasoning' else 'assistant', [])
            if event.kind == 'delta':
                self._write(event)
                parts.append(event.text)
            else:
                if not parts:
                    self._write(event)
                elif ''.join(parts) != event.text:
                    self.end_line()
                    cprint('CORRECTION', 'light_red')
                    cprint(event.text, 'red' if event.category == 'refusal' else 'light_yellow',
                        end='' if event.text.endswith('\n') else '\n')
                if event.category != 'reasoning':
                    self.end_line()
                    self._parts.clear()
                    self._section = None
            return
        self.end_line()
        self._section = None
        if event.category == 'prompt':
            cprint('### Prompt', 'cyan', attrs=['bold'])
            cprint(event.text, 'cyan', end='' if event.text.endswith('\n') else '\n')
        elif event.category == 'tool_call':
            cprint(f"### Tool call: {event.tool_name} ({event.call_id})", 'light_magenta', attrs=['bold'])
            args = None
            if event.is_default_tool and event.tool_name in {'python', 'bash'}:
                try:
                    args = (BashArguments if event.tool_name == 'bash' else PythonArguments).model_validate_json(event.text)
                except ValidationError:
                    pass
            cprint(args.code if args is not None else event.text, 'light_magenta')
            if isinstance(args, BashArguments) and args.stdin:
                cprint('### Stdin', 'light_magenta', attrs=['bold'])
                cprint(args.stdin, 'light_magenta')
        else:
            cprint(f"### Tool result: {event.call_id}", 'cyan', attrs=['bold'])
            if isinstance(event.result, SandboxResult):
                if event.result.output:
                    cprint(event.result.output,
                        'red' if event.result.exit_code or event.result.timed_out or event.result.output_limit_exceeded
                        or event.result.oom_killed else 'cyan',
                        end='' if event.result.output.endswith('\n') else '\n')
                for field, value in event.result.model_dump(exclude={'output'}).items():
                    if value:
                        cprint(f"{field}: {value}", 'red')
            else:
                cprint(event.text, 'light_yellow' if isinstance(event.result, ToolError) else 'cyan',
                    end='' if event.text.endswith('\n') else '\n')

    def print_answer(self, answer :str, *, refusal :str|None = None) -> None:
        """Print the final answer unless the verbose transcript shares the same terminal."""
        if self._verbose and sys.stdout.isatty() and sys.stderr.isatty():
            try:
                if os.path.samefile(sys.stdout.fileno(), sys.stderr.fileno()):
                    return
            except (OSError, ValueError):
                # Wrapped streams may lack usable file descriptors; keep stdout in that case.
                pass
        cprint(answer, 'red' if refusal else 'light_green', stderr=False)
