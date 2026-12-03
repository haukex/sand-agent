from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import ANY, call, patch

from docker.errors import DockerException, ImageNotFound
from docker.types import Mount
from openai import omit
from prompt_toolkit import PromptSession
from prompt_toolkit.input import PipeInput, create_pipe_input
from prompt_toolkit.output import DummyOutput
from termcolor import can_colorize

from sand_agent import Agent, AgentConfig, LLMConfig, SandboxConfig, SandboxResult, SandboxRunner
from sand_agent.cli import ConsoleRenderer, main
from .test_agent import RESULT, completion, tool_call
from .test_output import OutputFixture

# spell: ignore firt appauthor

class CLIFixture(unittest.TestCase):

    def setUp(self) -> None:
        self.enterContext(patch.dict('os.environ', {'NO_COLOR': '1'}))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch('sand_agent.cli.sys.stdin.isatty', return_value=True))
        self.session = self.enterContext(patch('sand_agent.cli.PromptSession')).return_value
        self.session.app.input.fileno.return_value = -1
        self.load = self.enterContext(patch('sand_agent.cli.AgentConfig.from_file', return_value=AgentConfig()))
        self.agent_factory = self.enterContext(patch('sand_agent.cli.Agent'))
        self.agent = self.agent_factory.return_value.__enter__.return_value
        self.agent.sandbox.run_bash.return_value = SandboxResult(
            output='', exit_code=0, timed_out=False, output_limit_exceeded=False, oom_killed=False,
        )
        self.chat = self.agent.new_chat.return_value
        self.chat.last_refusal = None
        self.chat.tmpdir = Path('/host/tmp/chat')
        self.startup = (f"Sandbox image: python:3.13-trixie\nHost /work: {Path.home() / 'llm-work'}\n"
                        'Host /tmp: /host/tmp/chat\n')


class CLITests(CLIFixture):

    def test_single_turn(self) -> None:
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sandy', '--config', 'custom.json5', 'question']):
            main()
        self.load.assert_called_once_with('custom.json5')
        self.agent_factory.assert_called_once_with(self.load.return_value, tools=[])
        self.chat.run.assert_called_once_with('question', response_format=omit, on_message=None)
        self.agent.sandbox.run_bash.assert_not_called()
        self.assertEqual(self.output.getvalue(), 'answer\n')
        self.assertEqual(self.stderr.getvalue(), self.startup)
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_verbose_supplies_a_renderer_without_changing_configuration(self) -> None:
        self.chat.run.return_value = 'answer'
        for flag in ('-v', '--verbose'):
            with self.subTest(flag=flag), patch('sys.argv', ['sandy', flag, 'question']):
                main()
                self.assertIs(self.agent_factory.call_args.args[0], self.load.return_value)
                self.assertIsInstance(self.chat.run.call_args.kwargs['on_message'], ConsoleRenderer)

    def test_reasoning_overrides_configuration(self) -> None:
        self.load.return_value = AgentConfig(llm=LLMConfig(model='test-model', reasoning_effort='low', max_tokens=8192, reasoning_budget=4096))
        self.chat.run.return_value = 'answer'
        for effort in ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'):
            for flags in ([], ['--plain', 'Custom prompt', '--verbose', '--json']):
                with self.subTest(effort=effort, flags=flags), patch('sys.argv', ['sandy', f"--reasoning={effort}", *flags, 'question']):
                    main()
                    config = self.agent_factory.call_args.args[0]
                    self.assertEqual(config.llm, self.load.return_value.llm.model_copy(update={'reasoning_effort': effort}))
                    self.assertEqual(config.sandbox, self.load.return_value.sandbox)
        self.assertEqual(self.load.return_value.llm.reasoning_effort, 'low')

    def test_reasoning_configuration_is_preserved_without_override(self) -> None:
        self.load.return_value = AgentConfig(llm=LLMConfig(reasoning_effort='high'))
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sandy', 'question']):
            main()
        self.agent_factory.assert_called_once_with(self.load.return_value, tools=[])

    def test_reasoning_rejects_invalid_values(self) -> None:
        for values in ([], [''], ['auto'], ['HIGH'], ['null']):
            with self.subTest(values=values), patch('sys.argv', ['sandy', '--reasoning', *values]):
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()

    def test_plain_overrides_configuration_and_combines_with_verbose(self) -> None:
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sandy', '--config', 'custom.json5', '--plain', 'Translate données.', '--verbose', 'question']):
            main()
        self.load.assert_called_once_with('custom.json5')
        config = self.agent_factory.call_args.args[0]
        self.assertTrue(config.no_default_tools)
        self.assertEqual(config.system_prompt, 'Translate données.')
        self.assertIsInstance(self.chat.run.call_args.kwargs['on_message'], ConsoleRenderer)
        self.assertEqual(config.llm, self.load.return_value.llm)
        self.assertEqual(config.sandbox, self.load.return_value.sandbox)
        self.assertFalse(self.load.return_value.no_default_tools)
        self.assertEqual(self.load.return_value.system_prompt, AgentConfig().system_prompt)
        self.chat.run.assert_called_once_with('question', response_format=omit, on_message=ANY)
        self.agent.sandbox.run_bash.assert_not_called()
        self.assertEqual(self.output.getvalue(), 'answer\n')

    def test_plain_requires_a_nonempty_system_prompt(self) -> None:
        for values in ([], ['']):
            with self.subTest(values=values), patch('sys.argv', ['sandy', '--plain', *values]):
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()
        self.assertIn('--plain requires a non-empty system prompt', self.stderr.getvalue())

    def test_no_default_tools_interactive_skips_sandbox(self) -> None:
        self.agent.sandbox.run_bash.side_effect = DockerException('Docker unavailable')
        for flags, loaded_config in ((['--plain', 'Custom prompt'], AgentConfig()), ([], AgentConfig(no_default_tools=True))):
            with self.subTest(flags=flags), patch('sys.argv', ['sandy', *flags]):
                self.load.return_value = loaded_config
                self.chat.run.side_effect = ['one', 'two']
                self.session.prompt.side_effect = ['first', 'second', EOFError]
                main()
                config = self.agent_factory.call_args.args[0]
                self.assertTrue(config.no_default_tools)
                self.assertEqual(config.system_prompt, 'Custom prompt' if flags else loaded_config.system_prompt)
        self.assertEqual([item.args for item in self.chat.run.call_args_list], [('first',), ('second',)] * 2)
        self.agent.sandbox.run_bash.assert_not_called()
        self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n' * 2)
        self.assertEqual(self.stderr.getvalue(), '')

    def test_redirected_json_output_is_uncolored_even_with_force_color(self) -> None:
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        for answer in ('{"données": [1, true, {"nested": null}]}', '[1, true, {"données": null}, ["nested"]]'):
            for prompt_args in (['question'], []):
                with self.subTest(answer=answer, prompt_args=prompt_args), patch.dict('os.environ', {'FORCE_COLOR': '1'}, clear=True):
                    self.output.seek(0)
                    self.output.truncate()
                    self.chat.run.reset_mock()
                    self.chat.run.return_value = answer
                    with patch('sys.stdin', StringIO('question')), patch('sys.argv', ['sandy', '--json', *prompt_args]):
                        main()
                    self.chat.run.assert_called_once_with('question', response_format={
                        'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': ['object', 'array']}},
                    }, on_message=ANY)
                    self.assertEqual(self.output.getvalue(), answer + '\n')

    def test_schema_file_and_json_flag_precedence(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'answer.json'
            path.write_text('{"type":"object","properties":{"données":{"type":"string"}}}', encoding='utf-8')
            self.chat.run.return_value = '{"données":"answer"}'
            for flags in ([], ['--json'], ['--plain', 'Return JSON.']):
                for prompt_args in (['question'], []):
                    with self.subTest(flags=flags, prompt_args=prompt_args), patch('sys.stdin', StringIO('question')):
                        self.chat.run.reset_mock()
                        with patch('sys.argv', ['sandy', '--schema', str(path), *flags, *prompt_args]):
                            main()
                        self.chat.run.assert_called_once_with('question', response_format={
                            'type': 'json_schema', 'json_schema': {
                                'name': 'response', 'schema': {'type': 'object', 'properties': {'données': {'type': 'string'}}},
                            },
                        }, on_message=ANY)
        self.assertEqual(self.output.getvalue(), '{"données":"answer"}\n' * 6)

    def test_schema_load_errors_precede_agent_startup(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'schema.json'
            for content in (None, b'{', b'[]', b'\xff'):
                with self.subTest(content=content), patch('sys.argv', ['sandy', '--schema', str(path), 'question']):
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
        self.chat.run.side_effect = ['{"answer":1}', '[2,"answer"]']
        self.session.prompt.side_effect = ['first', 'second', EOFError]
        with patch('sys.argv', ['sandy', '--json']):
            main()
        self.assertEqual([item.kwargs for item in self.chat.run.call_args_list], [{
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': ['object', 'array']}}},
            'on_message': None,
        }] * 2)
        self.assertEqual(self.output.getvalue(), '{"answer":1}\n[2,"answer"]\n\n')

    def test_interactive_conversation(self) -> None:
        self.chat.run.side_effect = ['one', 'two']
        self.session.prompt.side_effect = [' ', 'first', 'second', EOFError]
        with patch('sys.argv', ['sandy']), patch('sand_agent.cli.user_config_path', return_value=Path('/user-config/sand-agent')) as config_path:
            main()
        config_path.assert_called_once_with('sand-agent', appauthor=False)
        self.load.assert_called_once_with(Path('/user-config/sand-agent/sandy.config.json5'))
        self.assertEqual([call.args for call in self.chat.run.call_args_list], [('first',), ('second',)])
        self.agent.sandbox.run_bash.assert_called_once_with("python -c 'pass'")
        self.assertEqual(self.agent.mock_calls[0], call.sandbox.run_bash("python -c 'pass'"))
        self.agent.new_chat.assert_called_once()
        self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n')
        self.assertEqual(self.stderr.getvalue(), 'Checking sandbox...\nSandbox ready.\n' + self.startup)

    def test_terminal_input_editing_and_history(self) -> None:
        def send_input(pipe :PipeInput, inputs :Iterator[str]) -> None:
            pipe.send_text(next(inputs))
        for exit_key in ('\x04', '\x03'):
            with self.subTest(exit_key=exit_key), create_pipe_input() as pipe:
                self.output.seek(0)
                self.output.truncate()
                self.chat.run.reset_mock()
                self.chat.run.side_effect = ['one', 'two']
                session = PromptSession[str](input=pipe, output=DummyOutput())
                # Queue each answer only after its prompt starts; extra input after the first Enter must be discarded.
                inputs = iter(['firt\x1b[D\x1b[D\x1b[Cs\naccidental\n', 'second\n', exit_key])
                with (
                    patch('sys.argv', ['sandy']),
                    patch('sand_agent.cli.sys.stdin.isatty', return_value=True),
                    patch('sand_agent.cli.PromptSession', return_value=session) as factory,
                    patch.object(session, 'prompt', side_effect=partial(session.prompt,
                        pre_run=partial(send_input, pipe, inputs))),
                ):
                    # Left twice, right once, then insert the missing 's' before the final 't'.
                    main()
                factory.assert_called_once()
                self.assertEqual([call.args for call in self.chat.run.call_args_list], [('first',), ('second',)])
                self.assertEqual(session.history.get_strings(), ['first', 'second'])
                self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n')

    def test_interactive_sandbox_unavailable(self) -> None:
        for error in (DockerException('Docker unavailable'), ImageNotFound('Missing image')):
            with self.subTest(error=error), patch('sys.argv', ['sandy']):
                self.agent_factory.reset_mock()
                self.stderr.seek(0)
                self.stderr.truncate()
                self.agent.sandbox.run_bash.side_effect = error
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 1)
                self.agent.sandbox.run_bash.assert_called_once_with("python -c 'pass'")
                self.session.prompt.assert_not_called()
                self.agent.new_chat.assert_not_called()
                self.chat.run.assert_not_called()
                self.assertEqual(self.output.getvalue(), '')
                self.assertEqual(self.stderr.getvalue(), f"Checking sandbox...\nSandbox check failed: {error}\n")
                self.agent_factory.return_value.__exit__.assert_called_once()

    def test_interactive_sandbox_execution_failure(self) -> None:
        success = self.agent.sandbox.run_bash.return_value
        for failure in ({'exit_code': 1}, {'timed_out': True}, {'output_limit_exceeded': True}, {'oom_killed': True}):
            with self.subTest(failure=failure), patch('sys.argv', ['sandy']):
                self.agent_factory.reset_mock()
                self.agent.sandbox.run_bash.return_value = success.model_copy(update=failure)
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 1)
                self.session.prompt.assert_not_called()
                self.agent.new_chat.assert_not_called()
                self.chat.run.assert_not_called()
                self.assertIn('Sandbox check failed: Test execution failed:', self.stderr.getvalue())
                self.agent_factory.return_value.__exit__.assert_called_once()

    def test_sandbox_check_interrupt(self) -> None:
        self.agent.sandbox.run_bash.side_effect = KeyboardInterrupt
        with patch('sys.argv', ['sandy']):
            main()
        self.session.prompt.assert_not_called()
        self.agent.new_chat.assert_not_called()
        self.assertEqual(self.output.getvalue(), '\n')
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_interrupt(self) -> None:
        self.session.prompt.side_effect = KeyboardInterrupt
        with patch('sys.argv', ['sandy']):
            main()
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_module_entrypoint(self) -> None:
        with patch('sand_agent.cli.main') as entrypoint:
            runpy.run_module('sand_agent')
            entrypoint.assert_not_called()
            runpy.run_module('sand_agent', run_name='__main__')
        entrypoint.assert_called_once()


class MountPathCLITests(CLIFixture):

    def test_startup_reports_selected_image_and_resolved_mount_paths(self) -> None:
        for prompt_args in (['question'], []):
            with self.subTest(prompt_args=prompt_args):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.load.return_value = AgentConfig(sandbox=SandboxConfig(image='custom:latest', workdir=Path('~/configured-work')))
                self.chat.run.return_value = '{"answer":42}'
                self.session.prompt.side_effect = ['question', EOFError]
                with patch('sys.argv', ['sandy', '--json', '--ro-data', './données with spaces', *prompt_args]):
                    main()
                self.assertEqual(self.stderr.getvalue(), ('' if prompt_args else 'Checking sandbox...\nSandbox ready.\n')
                    + f"Sandbox image: custom:latest\nHost /work: {Path.home() / 'configured-work'}\n"
                    + f"Host /tmp: /host/tmp/chat\nHost /data (read-only): {Path.cwd() / 'données with spaces'}\n")
        self.assertEqual(self.output.getvalue(), '{"answer":42}\n' * 2 + '\n')

    def test_mount_paths_override_configuration_and_resolve_paths(self) -> None:
        self.load.return_value = AgentConfig(sandbox=SandboxConfig(
            workdir=Path('/configured/workspace'), ro_data=Path('/configured/data'), runtime='runsc', time_limit=12.0))
        self.chat.run.return_value = 'answer'
        for option, name in (('--workdir', 'workdir'), ('--ro-data', 'ro_data')):
            for path, expected in (
                (str(Path.cwd().parent / 'absolute-work'), Path.cwd().parent / 'absolute-work'),
                ('./données with spaces', Path.cwd() / 'données with spaces'),
                ('~/cli-work', Path.home() / 'cli-work'),
                ('.', Path.cwd()),
            ):
                for flags in ([], ['--reasoning=high', '--plain', 'Custom prompt', '--verbose', '--json']):
                    for prompt_args in (['question'], []):
                        with self.subTest(option=option, path=path, flags=flags, prompt_args=prompt_args):
                            self.session.prompt.side_effect = EOFError
                            with patch('sys.argv', ['sandy', '--config', 'elsewhere/config.json5', option, path, *flags, *prompt_args]):
                                main()
                            self.assertEqual(self.agent_factory.call_args.args[0].sandbox,
                                self.load.return_value.sandbox.model_copy(update={name: expected}))
        self.assertEqual(self.load.return_value.sandbox, SandboxConfig(
            workdir=Path('/configured/workspace'), ro_data=Path('/configured/data'), runtime='runsc', time_limit=12.0))

    def test_configured_mount_paths_are_preserved_without_override(self) -> None:
        self.load.return_value = AgentConfig(sandbox=SandboxConfig(workdir=Path('/configured/workspace'), ro_data=Path('/configured/data')))
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sandy', 'question']):
            main()
        self.agent_factory.assert_called_once_with(self.load.return_value, tools=[])

    def test_invalid_mount_options(self) -> None:
        for options in (['--workdir'], ['--ro-data'], ['--workdir', './work', '--tmp-work']):
            with self.subTest(options=options), patch('sys.argv', ['sandy', *options]), self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 2)
        self.assertIn('--tmp-work: not allowed with argument --workdir', self.stderr.getvalue())
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()

    def test_both_mount_paths_can_be_overridden(self) -> None:
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sandy', '--workdir', './work', '--ro-data', './data', 'question']):
            main()
        self.assertEqual(self.agent_factory.call_args.args[0].sandbox,
            self.load.return_value.sandbox.model_copy(update={'workdir': Path.cwd() / 'work', 'ro_data': Path.cwd() / 'data'}))

    def test_temporary_workdir_is_reported_when_agent_startup_fails(self) -> None:
        self.agent_factory.side_effect = RuntimeError('startup failed')
        with TemporaryDirectory() as parent, patch('tempfile.tempdir', parent), patch('sys.argv', ['sandy', '--tmp-work', 'question']):
            with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                main()
            directory = self.agent_factory.call_args.args[0].sandbox.workdir
            self.assertTrue(directory.is_dir())
            self.assertEqual(self.stderr.getvalue(), f"Temporary workdir retained as {directory}\n")


class StartupPathTests(OutputFixture):

    def test_startup_reports_mounts_and_retains_temporary_workdir(self) -> None:
        def execute(_command :list[str], *, mounts :list[Mount]) -> SandboxResult:
            self.assertIn(f"Host /tmp: {mounts[1]['Source']}\n", self.stderr.getvalue())
            return RESULT
        for workdir_args in ([], ['--tmp-work']):
            self.queue(False, completion(calls=[tool_call()]), completion('done'), completion('{"done":true}'))
            with (
                self.subTest(workdir_args=workdir_args),
                patch('tempfile.tempdir', str(self.workdir)),
                patch.dict('os.environ', {'NO_COLOR': '1'}),
                patch('sand_agent.cli.AgentConfig.from_file', return_value=self.agent.config),
                patch('sand_agent.cli.Agent', side_effect=partial(Agent, client=self.client)),
                patch.object(SandboxRunner, '_run', side_effect=execute) as run,
                patch('sys.argv', ['sandy', '--json', *workdir_args, 'task']),
            ):
                main()
                mounts = {mount['Target']: Path(mount['Source']) for mount in run.call_args.kwargs['mounts']}
                workdir = mounts['/work']
                self.assertFalse(mounts['/tmp'].exists())
                self.assertIn(f"Host /work: {workdir}\n", self.stderr.getvalue())
                self.assertNotIn('Host /data', self.stderr.getvalue())
                if workdir_args:
                    self.assertEqual(workdir.parent, self.workdir.resolve())
                    self.assertTrue(workdir.is_dir())
                    self.assertTrue(self.stderr.getvalue().endswith(f"Temporary workdir retained as {workdir}\n"))
                else:
                    self.assertEqual(workdir, self.workdir.resolve())
        self.assertEqual(self.stdout.getvalue(), '{"done":true}\n' * 2)


class TerminalOutputTests(CLIFixture):

    def test_only_a_shared_terminal_suppresses_the_verbose_echo(self) -> None:
        self.chat.run.return_value = 'answer'
        for prompt_args in (['question'], []):
            for intermediate, stdout_tty, stderr_tty, same_terminal in (
                (False, True, True, True), (True, True, True, True), (True, True, True, False),
                (True, False, True, True), (True, True, False, True), (True, False, False, True),
            ):
                with self.subTest(prompt_args=prompt_args, intermediate=intermediate, stdout_tty=stdout_tty,
                        stderr_tty=stderr_tty, same_terminal=same_terminal):
                    self.output.seek(0)
                    self.output.truncate()
                    self.session.prompt.side_effect = ['question', EOFError]
                    with (
                        patch.object(self.output, 'isatty', return_value=stdout_tty),
                        patch.object(self.stderr, 'isatty', return_value=stderr_tty),
                        patch.object(self.output, 'fileno', return_value=10),
                        patch.object(self.stderr, 'fileno', return_value=11),
                        patch('sand_agent.cli.os.path.samefile', return_value=same_terminal) as samefile,
                        patch('sys.argv', ['sandy', *(['--verbose'] if intermediate else []), *prompt_args]),
                    ):
                        main()
                    expected = '' if intermediate and stdout_tty and stderr_tty and same_terminal else 'answer\n'
                    self.assertEqual(self.output.getvalue(), expected + ('' if prompt_args else '\n'))
                    if intermediate and stdout_tty and stderr_tty:
                        samefile.assert_called_once_with(10, 11)
                    else:
                        samefile.assert_not_called()

    def test_unavailable_terminal_identity_preserves_stdout(self) -> None:
        self.chat.run.return_value = 'answer'
        for error in (OSError('unavailable'), ValueError('closed')):
            for target in ('fileno', 'samefile'):
                with self.subTest(error=error, target=target):
                    self.output.seek(0)
                    self.output.truncate()
                    with (
                        patch.object(self.output, 'isatty', return_value=True),
                        patch.object(self.stderr, 'isatty', return_value=True),
                        patch.object(self.output, 'fileno', side_effect=error if target == 'fileno' else None, return_value=10),
                        patch.object(self.stderr, 'fileno', return_value=11),
                        patch('sand_agent.cli.os.path.samefile', side_effect=error if target == 'samefile' else None),
                        patch('sys.argv', ['sandy', '--verbose', 'question']),
                    ):
                        main()
                    self.assertEqual(self.output.getvalue(), 'answer\n')


class StdinCLITests(CLIFixture):

    def test_multiline_stdin_is_one_turn_with_whitespace_preserved(self) -> None:
        prompt = '\nHallo,\n  dies ist ein test.\t \n\n'
        self.chat.run.return_value = 'answer'
        for flags in ([], ['--plain', 'Translate German to English.', '--verbose']):
            with self.subTest(flags=flags), patch('sys.stdin', StringIO(prompt)), patch('sys.argv', ['sandy', *flags]):
                self.chat.run.reset_mock()
                main()
                self.chat.run.assert_called_once_with(prompt, response_format=omit, on_message=ANY)
        self.agent.sandbox.run_bash.assert_not_called()
        self.session.prompt.assert_not_called()
        self.assertEqual(self.output.getvalue(), 'answer\n' * 2)
        self.assertEqual(self.stderr.getvalue(), self.startup)

    def test_positional_prompt_leaves_stdin_unread(self) -> None:
        self.chat.run.return_value = 'answer'
        for prompt in ('question', ''):
            with self.subTest(prompt=prompt), patch('sys.stdin', StringIO('ignored\ninput\n')) as stdin:
                self.chat.run.reset_mock()
                with patch('sys.argv', ['sandy', prompt]):
                    main()
                self.chat.run.assert_called_once_with(prompt, response_format=omit, on_message=ANY)
                self.assertEqual(stdin.tell(), 0)
        self.session.prompt.assert_not_called()

    def test_empty_stdin_is_rejected_before_startup(self) -> None:
        for prompt in ('', ' \t\r\n'):
            with self.subTest(prompt=prompt), patch('sys.stdin', StringIO(prompt)), patch('sys.argv', ['sandy']):
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()
        self.assertEqual(self.output.getvalue(), '')
        self.assertIn('stdin must contain a non-empty prompt', self.stderr.getvalue())

    def test_stdin_read_errors_are_reported_before_startup(self) -> None:
        for error in (OSError('Cannot read'), UnicodeError('Cannot decode')):
            with self.subTest(error=error), patch('sys.stdin', StringIO()) as stdin:
                with patch.object(stdin, 'read', side_effect=error), patch('sys.argv', ['sandy']):
                    with self.assertRaises(SystemExit) as caught:
                        main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(f"Cannot read stdin: {error}", self.stderr.getvalue())
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()
        self.assertEqual(self.output.getvalue(), '')
