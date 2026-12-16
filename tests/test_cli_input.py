import os
import pty
import termios
from unittest.mock import patch

from openai import omit
from prompt_toolkit import PromptSession
from prompt_toolkit.input.typeahead import store_typeahead
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput

from sand_agent.cli import main
from .test_cli import CLIFixture

# spell: ignore tcflush

class TerminalInputTests(CLIFixture):

    def test_pending_terminal_input_and_typeahead_are_discarded(self) -> None:
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        stream = self.enterContext(os.fdopen(slave, 'r', encoding='utf-8'))
        terminal = Vt100Input(stream)
        session = PromptSession[str](input=terminal, output=DummyOutput())
        with terminal.raw_mode():
            os.write(master, b'\x1b')
            terminal.read_keys()
        os.write(master, b'\naccidental\nunfinished')
        store_typeahead(terminal, [KeyPress('x'), KeyPress(Keys.ControlM)])
        original_prompt = session.prompt
        def send_input() -> None:
            os.write(master, b'fresh\n')
        def prompt() -> str:
            if session.history.get_strings():
                raise EOFError
            return original_prompt(pre_run=send_input)
        self.chat.run.return_value = 'answer'
        with (
            patch('sys.argv', ['sandy']),
            patch('sand_agent.cli.PromptSession', return_value=session),
            patch.object(session, 'prompt', side_effect=prompt),
        ):
            main()
        self.chat.run.assert_called_once_with('fresh', response_format=omit, on_message=None)
        self.assertEqual(session.history.get_strings(), ['fresh'])

    def test_unusable_terminal_descriptor_does_not_prevent_prompting(self) -> None:
        self.session.prompt.side_effect = EOFError
        for error in (OSError('unavailable'), ValueError('closed'), NotImplementedError('no descriptor')):
            with self.subTest(error=error), patch('sys.argv', ['sandy']):
                self.session.app.input.fileno.side_effect = error
                main()
        self.session.app.input.fileno.side_effect = None
        with (
            patch('sys.argv', ['sandy']),
            patch('sand_agent.cli.os.isatty', return_value=True),
            patch('sand_agent.cli.termios.tcflush', side_effect=termios.error(5)),
        ):
            main()
        self.assertEqual(self.session.prompt.call_count, 4)
