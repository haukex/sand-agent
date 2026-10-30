"""Color diagnostics consistently while keeping redirected stdout free of ANSI escapes."""

from collections.abc import Iterable
import os
import sys

from termcolor import colored as termcolor_colored

# spell: ignore cprint

def colored(text :object, color :str, *, attrs :Iterable[str]|None = None) -> str:
    return termcolor_colored(text, color, attrs=attrs, force_color=True, no_color=bool(os.environ.get('NO_COLOR')))


def cprint(text :object, color :str, *, attrs :Iterable[str]|None = None, end :str = '\n', stderr :bool = True) -> None:
    print(colored(text, color, attrs=attrs) if stderr or sys.stdout.isatty() else text,
        end=end, file=sys.stderr if stderr else sys.stdout, flush=True)
