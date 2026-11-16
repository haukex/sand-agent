from contextlib import closing
import json
import os
from socket import SocketIO, socket
from threading import Event
from unittest.mock import MagicMock, call, patch

from docker.errors import APIError

from sand_agent import Agent, AgentConfig, SandboxConfig, SandboxRunner, ToolError
# Exercise the private transport directly to test partial writes and shutdown failures without Docker.
from sand_agent.sandbox_runner import _AttachedOutput  # pyright: ignore[reportPrivateUsage]
from .test_agent import RESULT, AgentFixture, completion, tool_call
from .test_docker import DockerFixture
from .test_sandbox_runner import SandboxFixture

# spell: ignore Privs noprofile norc xdone

class BashAgentTests(AgentFixture):

    def test_dispatch_and_mixed_tools(self) -> None:
        for stdin in (None, '', 'données\x00\r\n$literal'):
            with self.subTest(stdin=stdin):
                self.run_bash.reset_mock()
                self.assertEqual(self.agent.dispatch(tool_call('cat >x.txt', name='bash', stdin=stdin)), RESULT)
                self.run_bash.assert_called_once_with('cat >x.txt', stdin or '', tmpdir=None)
        self.create.side_effect = [
            completion(calls=[tool_call(), tool_call('cat x.txt', name='bash', call_id='call-2')]), completion('done'),
        ]
        self.assertEqual(self.agent.ask('use both tools'), 'done')
        self.run_tool.assert_called_once()

    def test_invalid_arguments_and_limits(self) -> None:
        for arguments in ('{', 'null', '[]', '"command"', '1', 'true', '{}', '{"code":1}', '{"code":"x","stdin":null}',
                '{"code":"x","extra":0}', '{"command":1}', '{"command":null}', '{"command":true}', '{"command":[]}', '{"command":{}}',
                '{"command":"x","stdin":""}', '{"command":"x","stdin":"data"}', '{"command":"x","stdin":null}',
                '{"command":"x","code":"x"}', '{"command":"x","code":"y"}', '{"command":"x","extra":0}'):
            with self.subTest(arguments=arguments):
                tool = tool_call(name='bash')
                tool.function.arguments = arguments
                self.assertEqual(self.agent.dispatch(tool), ToolError(
                    error='Invalid arguments for tool bash; expected JSON matching its schema'))
        self.assertEqual(self.agent.dispatch(tool_call('bad\x00code', name='bash')), ToolError(error='Code must not contain NUL characters'))
        self.assertEqual(self.agent.dispatch(tool_call('cat', name='bash', stdin='é' * 32_769)),
            ToolError(error='Stdin exceeds the size limit in UTF-8 bytes'))
        self.run_bash.assert_not_called()

    def test_command_alias_and_code_limits(self) -> None:
        for code in ('', 'printf "données\\n"'):
            with self.subTest(code=code):
                self.run_bash.reset_mock()
                tool = tool_call(name='bash')
                tool.function.arguments = json.dumps({'command': code})
                self.assertEqual(self.agent.dispatch(tool), RESULT)
                self.run_bash.assert_called_once_with(code, '', tmpdir=None)
        self.run_bash.reset_mock()
        for code, error in (('bad\x00code', 'Code must not contain NUL characters'),
                ('é' * 25_001, 'Code exceeds the size limit in UTF-8 bytes')):
            with self.subTest(error=error):
                tool = tool_call(name='bash')
                tool.function.arguments = json.dumps({'command': code})
                self.assertEqual(self.agent.dispatch(tool), ToolError(error=error))
        self.run_bash.assert_not_called()
        tool = tool_call()
        tool.function.arguments = '{"command":"print(42)"}'
        self.assertEqual(self.agent.dispatch(tool), ToolError(
            error='Invalid arguments for tool python; expected JSON matching its schema'))
        self.run_tool.assert_not_called()


class BashInputTests(SandboxFixture):

    def test_attach_and_start_failures_close_streams(self) -> None:
        for stage in ('attach', 'start'):
            with self.subTest(stage=stage):
                self.set_output(b'')
                incoming = MagicMock(spec=socket)
                self.container.attach_socket.side_effect = [self.stream, APIError('attach failed') if stage == 'attach' else incoming]
                self.container.start.side_effect = APIError('start failed') if stage == 'start' else None
                with self.assertRaises(APIError):
                    self.runner.run_bash('cat')
                self.stream.close.assert_called_once()
                if stage == 'start':
                    incoming.close.assert_called_once()
        self.assertEqual(self.docker.api.remove_container.call_count, 2)

    def test_bash_command_and_validation(self) -> None:
        incoming = MagicMock(spec=socket)
        incoming.send.return_value = 4
        self.container.attach_socket.side_effect = [self.stream, incoming]
        self.assertEqual(self.runner.run_bash('cat', 'data'), RESULT.model_copy(update={'output': 'hello\n'}))
        options = self.docker.containers.create.call_args.kwargs
        self.assertEqual(options['entrypoint'], ['bash'])
        self.assertEqual(options['command'], ['--noprofile', '--norc', '-c', 'cat'])
        self.assertTrue(options['stdin_open'])
        self.assertEqual(self.container.attach_socket.call_args_list, [
            call(params={'stdout': 1, 'stderr': 1, 'stream': 1}), call(params={'stdin': 1, 'stdout': 0, 'stderr': 0, 'stream': 1}),
        ])
        incoming.close.assert_called_once()
        self.docker.info.reset_mock()
        runner = SandboxRunner(SandboxConfig(workdir=self.workdir, code_limit=4, stdin_limit=4))
        runner.validate_stdin('éé')
        for code, stdin in (('bad\x00', ''), ('12345', ''), ('cat', 'ééé')):
            with self.subTest(code=code, stdin=stdin), self.assertRaises(ValueError):
                runner.run_bash(code, stdin)
        self.docker.info.assert_not_called()

    def test_partial_writes_and_timeouts(self) -> None:
        incoming = MagicMock(spec=socket)
        incoming.send.side_effect = [TimeoutError('blocked'), 2, 2]
        finished = Event()
        incoming.close.side_effect = finished.set
        with closing(_AttachedOutput(self.stream, 1024)) as output:
            output.feed(incoming, b'data')
            self.assertTrue(finished.wait(2))
            output.collect()
        self.assertEqual([bytes(item.args[0]) for item in incoming.send.call_args_list], [b'data', b'data', b'ta'])
        incoming.settimeout.assert_called_once_with(0.1)
        incoming.close.assert_called_once()

    def test_early_exit_does_not_require_consuming_stdin(self) -> None:
        for error in (BrokenPipeError('exited'), ConnectionResetError('exited')):
            with self.subTest(error=error):
                self.set_output(b'')
                incoming = MagicMock(spec=socket)
                incoming.send.side_effect = error
                finished = Event()
                incoming.close.side_effect = finished.set
                with closing(_AttachedOutput(self.stream, 1024)) as output:
                    output.feed(incoming, b'data')
                    self.assertTrue(finished.wait(2))
                    output.collect()

    def test_input_transport_errors_propagate(self) -> None:
        for result in (0, OSError('write failed')):
            with self.subTest(result=result):
                self.set_output(b'')
                incoming = MagicMock(spec=socket)
                if isinstance(result, OSError):
                    incoming.send.side_effect = result
                else:
                    incoming.send.return_value = result
                finished = Event()
                incoming.close.side_effect = finished.set
                with self.assertRaises(OSError), closing(_AttachedOutput(self.stream, 1024)) as output:
                    output.feed(incoming, b'data')
                    self.assertTrue(finished.wait(2))
                    output.collect()
                incoming.close.assert_called_once()

    def test_stop_cancels_blocked_input_and_socket_failure_cleans_up(self) -> None:
        started = Event()
        incoming = MagicMock(spec=socket)
        def blocked_send(_data :memoryview) -> int:
            started.set()
            raise TimeoutError('blocked')
        incoming.send.side_effect = blocked_send
        with closing(_AttachedOutput(self.stream, 1024)) as output:
            output.feed(incoming, b'data')
            self.assertTrue(started.wait(2))
        incoming.close.assert_called_once()
        self.set_output(b'')
        invalid = MagicMock(spec=SocketIO)
        invalid.fileno.return_value = -1
        with self.assertRaises(OSError), closing(_AttachedOutput(self.stream, 1024)) as output:
            output.feed(invalid, b'data')
        invalid.close.assert_called_once()


class BashDockerTests(DockerFixture):

    def test_literal_stdin_and_shared_workspace(self) -> None:
        data = 'données\r\n$HOME `date` "quoted"\x00no final newline'
        result = self.runner.run_bash('cat >x.txt', data)
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, '')
        self.assertEqual((self.workdir / 'x.txt').read_bytes(), data.encode('utf-8'))
        result = self.runner.run_py("from pathlib import Path; print(repr(Path('x.txt').read_bytes()))")
        self.assertEqual(result.output, repr(data.encode('utf-8')) + '\n')
        self.assertEqual(result.exit_code, 0, result)

    def test_saved_script_and_fresh_shell(self) -> None:
        self.assertEqual(self.runner.run_bash('cat >script.sh', 'set -euo pipefail\nprintf "script works\\n"\n').exit_code, 0)
        self.assertEqual(self.runner.run_bash('bash script.sh').output, 'script works\n')
        self.assertEqual(self.runner.run_bash('export SCRATCH=value; cd /tmp; touch ephemeral').exit_code, 0)
        result = self.runner.run_bash('test -z "${SCRATCH-}" && test ! -e /tmp/ephemeral && pwd')
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, '/work\n')

    def test_eof_and_large_bidirectional_io(self) -> None:
        for stdin in ('', 'x' * 65_536):
            with self.subTest(size=len(stdin)):
                result = self.runner.run_bash('printf "%60000s" x; cat >input.txt; printf done', stdin)
                self.assertEqual(result.exit_code, 0, result)
                self.assertEqual(result.output, ' ' * 59_999 + 'xdone')
                self.assertEqual((self.workdir / 'input.txt').read_bytes(), stdin.encode('utf-8'))
        self.assertEqual(self.runner.run_bash('exit 7', 'unused' * 9000).exit_code, 7)

    def test_bash_status_stderr_and_explicit_strict_mode(self) -> None:
        result = self.runner.run_bash('printf out; printf err >&2; exit 3')
        self.assertEqual(result.exit_code, 3, result)
        self.assertIn('out', result.output)
        self.assertIn('err', result.output)
        self.assertEqual(self.runner.run_bash('false; printf continued').output, 'continued')
        result = self.runner.run_bash('set -euo pipefail; false | cat; printf unreachable')
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(result.output, '')

    def test_shared_restrictions_and_output_limit(self) -> None:
        result = self.runner.run_bash(
            f'test "$(id -u)" = {os.getuid()} && test "$(id -g)" = {os.getgid()} && '
            'test "$(ls /sys/class/net)" = lo && ! touch /etc/not-writable && '
            'grep -q "NoNewPrivs:[[:space:]]*1" /proc/self/status && printf verified'
        )
        self.assertEqual(result.exit_code, 0, result)
        self.assertTrue(result.output.endswith('verified'))
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=1024)).run_bash('while :; do printf "%4096s" x; done')
        self.assertTrue(result.output_limit_exceeded)
        self.assertEqual(len(result.output), 1024)
        self.assertFalse(result.timed_out)

    def test_conversation_uses_both_languages(self) -> None:
        with Agent(AgentConfig(sandbox=self.config)) as agent:
            with patch.object(agent.client.chat.completions, 'create', side_effect=[
                completion(calls=[tool_call('cat >script.py', name='bash', stdin='print(42)\n')]),
                completion(calls=[tool_call('python script.py', name='bash')]),
                completion(calls=[tool_call('print(open("script.py").read())')]), completion('42'),
            ]):
                self.assertEqual(agent.ask('write and run a script'), '42')
