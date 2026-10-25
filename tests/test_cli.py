from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from docker.errors import DockerException, ImageNotFound
from openai import omit
from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from termcolor import can_colorize

from sb_py_agent import AgentConfig, SandboxResult
from sb_py_agent.cli import main


class CLITests(unittest.TestCase):

    def setUp(self) -> None:
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch('sb_py_agent.cli.sys.stdin.isatty', return_value=False))
        self.load = self.enterContext(patch('sb_py_agent.cli.AgentConfig.from_file', return_value=AgentConfig()))
        self.agent_factory = self.enterContext(patch('sb_py_agent.cli.Agent'))
        self.agent = self.agent_factory.return_value.__enter__.return_value
        self.agent.sandbox.run_bash.return_value = SandboxResult(
            output='', exit_code=0, timed_out=False, output_limit_exceeded=False, oom_killed=False,
        )
        self.chat = self.agent.new_chat.return_value

    def test_single_turn(self) -> None:
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sb-py-agent', '--config', 'custom.json5', 'question']):
            main()
        self.load.assert_called_once_with('custom.json5')
        self.agent_factory.assert_called_once_with(self.load.return_value)
        self.chat.run.assert_called_once_with('question', response_format=omit)
        self.agent.sandbox.run_bash.assert_not_called()
        self.assertEqual(self.output.getvalue(), 'answer\n')
        self.assertEqual(self.stderr.getvalue(), '')
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_verbose_enables_both_diagnostics(self) -> None:
        self.chat.run.return_value = 'answer'
        for flag in ('-v', '--verbose'):
            with self.subTest(flag=flag), patch('sys.argv', ['sb-py-agent', flag, 'question']):
                main()
                config = self.agent_factory.call_args.args[0]
                self.assertTrue(config.print_thinking)
                self.assertTrue(config.print_tool_calls)
                self.assertEqual(config.llm, self.load.return_value.llm)
        self.assertFalse(self.load.return_value.print_thinking)
        self.assertFalse(self.load.return_value.print_tool_calls)

    def test_json_object_output_is_uncolored(self) -> None:
        self.chat.run.return_value = '{"données": [1, true, {"nested": null}]}'
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        with patch.dict('os.environ', {'FORCE_COLOR': '1'}, clear=True), patch('sys.argv', ['sb-py-agent', '--json', 'question']):
            main()
        self.chat.run.assert_called_once_with('question', response_format={
            'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': 'object'}},
        })
        self.assertEqual(self.output.getvalue(), '{"données": [1, true, {"nested": null}]}\n')

    def test_schema_file_and_json_flag_precedence(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'answer.json'
            path.write_text('{"type":"object","properties":{"données":{"type":"string"}}}', encoding='utf-8')
            self.chat.run.return_value = '{"données":"answer"}'
            for flags in ([], ['--json']):
                with self.subTest(flags=flags), patch('sys.argv', ['sb-py-agent', '--schema', str(path), *flags, 'question']):
                    self.chat.run.reset_mock()
                    main()
                    self.chat.run.assert_called_once_with('question', response_format={
                        'type': 'json_schema', 'json_schema': {
                            'name': 'response', 'schema': {'type': 'object', 'properties': {'données': {'type': 'string'}}},
                        },
                    })
        self.assertEqual(self.output.getvalue(), '{"données":"answer"}\n' * 2)

    def test_schema_load_errors_precede_agent_startup(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'schema.json'
            for content in (None, b'{', b'[]', b'\xff'):
                with self.subTest(content=content), patch('sys.argv', ['sb-py-agent', '--schema', str(path), 'question']):
                    if content is not None:
                        path.write_bytes(content)
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    with self.assertRaises(SystemExit) as caught:
                        main()
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn('Cannot load schema:', self.stderr.getvalue())
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()

    def test_interactive_json_format_applies_to_every_turn(self) -> None:
        self.chat.run.side_effect = ['{"answer":1}', '{"answer":2}']
        with patch('sys.argv', ['sb-py-agent', '--json']), patch('builtins.input', side_effect=['first', 'second', EOFError]):
            main()
        self.assertEqual([item.kwargs for item in self.chat.run.call_args_list], [{
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': 'object'}}},
        }] * 2)
        self.assertEqual(self.output.getvalue(), '{"answer":1}\n{"answer":2}\n\n')

    def test_interactive_conversation(self) -> None:
        self.chat.run.side_effect = ['one', 'two']
        with patch('sys.argv', ['sb-py-agent']), patch('builtins.input', side_effect=[' ', 'first', 'second', EOFError]):
            main()
        self.load.assert_called_once_with('config.json5')
        self.assertEqual([call.args for call in self.chat.run.call_args_list], [('first',), ('second',)])
        self.agent.sandbox.run_bash.assert_called_once_with("python -c 'pass'")
        self.assertEqual(self.agent.mock_calls[0], call.sandbox.run_bash("python -c 'pass'"))
        self.agent.new_chat.assert_called_once()
        self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n')
        self.assertEqual(self.stderr.getvalue(), 'Checking sandbox...\nSandbox ready.\n')

    def test_terminal_input_editing_and_history(self) -> None:
        for exit_key in ('\x04', '\x03'):
            with self.subTest(exit_key=exit_key), create_pipe_input() as pipe:
                self.output.seek(0)
                self.output.truncate()
                self.chat.run.reset_mock()
                self.chat.run.side_effect = ['one', 'two']
                session = PromptSession[str](input=pipe, output=DummyOutput())
                with (
                    patch('sys.argv', ['sb-py-agent']),
                    patch('sb_py_agent.cli.sys.stdin.isatty', return_value=True),
                    patch('sb_py_agent.cli.PromptSession', return_value=session) as factory,
                ):
                    # Left twice, right once, then insert the missing 's' before the final 't'.
                    pipe.send_text('firt\x1b[D\x1b[D\x1b[Cs\nsecond\n' + exit_key)
                    main()
                factory.assert_called_once()
                self.assertEqual([call.args for call in self.chat.run.call_args_list], [('first',), ('second',)])
                self.assertEqual(session.history.get_strings(), ['first', 'second'])
                self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n')

    def test_interactive_sandbox_unavailable(self) -> None:
        for error in (DockerException('Docker unavailable'), ImageNotFound('Missing image')):
            with self.subTest(error=error), patch('sys.argv', ['sb-py-agent']), patch('builtins.input') as read:
                self.agent_factory.reset_mock()
                self.stderr.seek(0)
                self.stderr.truncate()
                self.agent.sandbox.run_bash.side_effect = error
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 1)
                self.agent.sandbox.run_bash.assert_called_once_with("python -c 'pass'")
                read.assert_not_called()
                self.agent.new_chat.assert_not_called()
                self.chat.run.assert_not_called()
                self.assertEqual(self.output.getvalue(), '')
                self.assertEqual(self.stderr.getvalue(), f"Checking sandbox...\nSandbox check failed: {error}\n")
                self.agent_factory.return_value.__exit__.assert_called_once()

    def test_interactive_sandbox_execution_failure(self) -> None:
        success = self.agent.sandbox.run_bash.return_value
        for failure in ({'exit_code': 1}, {'timed_out': True}, {'output_limit_exceeded': True}, {'oom_killed': True}):
            with self.subTest(failure=failure), patch('sys.argv', ['sb-py-agent']), patch('builtins.input') as read:
                self.agent_factory.reset_mock()
                self.agent.sandbox.run_bash.return_value = success.model_copy(update=failure)
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 1)
                read.assert_not_called()
                self.agent.new_chat.assert_not_called()
                self.chat.run.assert_not_called()
                self.assertIn('Sandbox check failed: Test execution failed:', self.stderr.getvalue())
                self.agent_factory.return_value.__exit__.assert_called_once()

    def test_sandbox_check_interrupt(self) -> None:
        self.agent.sandbox.run_bash.side_effect = KeyboardInterrupt
        with patch('sys.argv', ['sb-py-agent']), patch('builtins.input') as read:
            main()
        read.assert_not_called()
        self.agent.new_chat.assert_not_called()
        self.assertEqual(self.output.getvalue(), '\n')
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_interrupt(self) -> None:
        with patch('sys.argv', ['sb-py-agent']), patch('builtins.input', side_effect=KeyboardInterrupt):
            main()
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_module_entrypoint(self) -> None:
        with patch('sb_py_agent.cli.main') as entrypoint:
            runpy.run_module('sb_py_agent')
            entrypoint.assert_not_called()
            runpy.run_module('sb_py_agent', run_name='__main__')
        entrypoint.assert_called_once()
