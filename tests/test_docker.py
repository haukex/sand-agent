"""Sandbox integration tests included in normal unittest discovery.

A reachable Docker daemon and an installed python:3.14-trixie image are required. No AI host is needed.
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

import docker
from docker.models.containers import Container

from sand_agent import Agent, AgentConfig, SandboxConfig, SandboxRunner
from .test_agent import completion, tool_call

# spell: ignore DGRAM EMFILE ENETUNREACH ENOSPC EROFS NOFILE Privs RDONLY RLIMIT getrlimit waitpid

class DockerFixture(unittest.TestCase):

    def setUp(self) -> None:
        # Pylint does not recognize that TestCase.enterContext registers cleanup, including on setup failure.
        self.workdir = Path(self.enterContext(TemporaryDirectory(prefix='sandy-')))  # pylint: disable=consider-using-with
        self.config = SandboxConfig(workdir=self.workdir)
        self.runner = SandboxRunner(self.config)
        self.docker = docker.from_env()
        self.addCleanup(self.docker.close)
        self.before = {container.id for container in self.docker.containers.list(
            all=True, filters={'label': 'application=local-python-sandbox'})}

    def tearDown(self) -> None:
        after = {container.id for container in self.docker.containers.list(
            all=True, filters={'label': 'application=local-python-sandbox'})}
        self.assertEqual(after, self.before, 'Sandbox containers were left behind')


class DockerTests(DockerFixture):

    def test_restrictions(self) -> None:
        result = self.runner.run_py(
            'import errno, os\n'
            'from pathlib import Path\n'
            f"assert os.getuid() == {os.getuid()}\n"
            f"assert os.getgid() == {os.getgid()}\n"
            "assert Path.cwd() == Path('/work')\n"
            "assert set(os.listdir('/sys/class/net')) == {'lo'}\n"
            "status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())\n"
            "assert status['NoNewPrivs'].strip() == '1'\n"
            "assert int(status['CapEff'].strip(), 16) == 0\n"
            "try:\n    Path('/etc/sandbox-write').write_text('no')\n"
            'except OSError as ex:\n    assert ex.errno == errno.EROFS\n'
            "else:\n    raise AssertionError('Root filesystem is writable')\n"
            "Path('/tmp/writable').write_text('yes')\n"
            "Path('workspace.txt').write_text('yes')\n"
            "print('restrictions verified')"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output, 'restrictions verified\n')
        self.assertEqual((self.workdir / 'workspace.txt').read_text(encoding='utf-8'), 'yes')

    def test_network_unreachable(self) -> None:
        # A numeric documentation address avoids DNS and dependencies on external services.
        result = self.runner.run_py(dedent("""\
            import errno, socket
            for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
                with socket.socket(socket.AF_INET, kind) as connection:
                    connection.settimeout(0.5)
                    try:
                        connection.connect(('192.0.2.1', 443))
                    except OSError as ex:
                        assert ex.errno == errno.ENETUNREACH, ex
                    else:
                        raise AssertionError('External network is reachable')
            print('external network blocked')
            """))
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, 'external network blocked\n')

    def test_host_files_not_mounted(self) -> None:
        with TemporaryDirectory(prefix='sandy-private-') as private:
            private_file = Path(private) / 'private.txt'
            private_file.write_text('host-only data', encoding='utf-8')
            (self.workdir / 'shared.txt').write_text('shared data', encoding='utf-8')
            result = self.runner.run_py(
                'from pathlib import Path\n'
                f"assert not Path({str(private_file)!r}).exists()\n"
                "assert Path('/work/shared.txt').read_text() == 'shared data'\n"
                "print('host files isolated')"
            )
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, 'host files isolated\n')

    def test_process_limit(self) -> None:
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, pids_limit=8)).run_py(dedent("""\
            import errno, os
            read_fd, write_fd = os.pipe()
            children = []
            try:
                # Even without the limit, create at most eight children.
                for _ in range(8):
                    try:
                        pid = os.fork()
                    except OSError as ex:
                        assert ex.errno == errno.EAGAIN, ex
                        assert len(children) == 7, children
                        break
                    if pid == 0:
                        os.close(write_fd)
                        os.read(read_fd, 1)
                        os._exit(0)
                    children.append(pid)
                else:
                    raise AssertionError('PID limit was not enforced')
            finally:
                # Closing the pipe releases all children without sleeps or signals.
                os.close(write_fd)
                os.close(read_fd)
                for pid in children:
                    os.waitpid(pid, 0)
            print('PID limit enforced')
            """))
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, 'PID limit enforced\n')

    def test_file_descriptor_limit(self) -> None:
        result = self.runner.run_py(dedent("""\
            import errno, os, resource
            assert resource.getrlimit(resource.RLIMIT_NOFILE) == (256, 256)
            assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
            descriptors = []
            try:
                for _ in range(256):
                    try:
                        descriptors.append(os.open('/dev/null', os.O_RDONLY))
                    except OSError as ex:
                        assert ex.errno == errno.EMFILE, ex
                        assert descriptors
                        break
                else:
                    raise AssertionError('File descriptor limit was not enforced')
            finally:
                for fd in descriptors:
                    os.close(fd)
            print('file descriptor limit enforced')
            """))
        self.assertEqual(result.exit_code, 0, result)
        self.assertEqual(result.output, 'file descriptor limit enforced\n')

    def test_read_only_data(self) -> None:
        with TemporaryDirectory(prefix='sandy-data-') as directory:
            data = Path(directory)
            (data / 'nested').mkdir()
            (data / 'nested' / 'input.txt').write_text('données', encoding='utf-8')
            result = SandboxRunner(SandboxConfig(workdir=self.workdir, ro_data=data)).run_py(dedent("""\
                import errno
                from pathlib import Path
                source = Path('/data/nested/input.txt')
                assert source.read_text(encoding='utf-8') == 'données'
                Path('/work/copy.txt').write_text(source.read_text(encoding='utf-8'), encoding='utf-8')
                for operation in (
                    lambda: source.write_text('changed'),
                    source.unlink,
                    lambda: source.rename('/data/renamed.txt'),
                    lambda: source.chmod(0o600),
                    lambda: Path('/data/new.txt').touch(),
                    lambda: Path('/data/newdir').mkdir(),
                ):
                    try:
                        operation()
                    except OSError as ex:
                        assert ex.errno == errno.EROFS, ex
                    else:
                        raise AssertionError('/data allows writes')
                print('read-only data verified')
                """))
            self.assertEqual(result.exit_code, 0, result)
            self.assertEqual(result.output, 'read-only data verified\n')
            self.assertEqual((data / 'nested' / 'input.txt').read_text(encoding='utf-8'), 'données')
            self.assertEqual((self.workdir / 'copy.txt').read_text(encoding='utf-8'), 'données')

    def test_temporary_storage_shared_by_chat_tools_and_isolated_between_chats(self) -> None:
        with Agent(AgentConfig(sandbox=self.config)) as agent:
            with patch.object(agent.client.chat.completions, 'create', side_effect=[
                completion(calls=[tool_call("from pathlib import Path; Path('/tmp/value').write_text('saved')")]), completion('saved'),
                completion(calls=[tool_call('cat /tmp/value', name='bash')]), completion('read'),
                completion(calls=[tool_call("from pathlib import Path; print(Path('/tmp/value').exists())")]), completion('isolated'),
            ]):
                with agent.new_chat() as first, agent.new_chat() as second:
                    self.assertEqual(first.run('save'), 'saved')
                    directory = first.tmpdir
                    self.assertEqual((directory / 'value').read_text(encoding='utf-8'), 'saved')
                    first.reset()
                    self.assertEqual(first.run('read'), 'read')
                    self.assertIn('"output":"saved","exit_code":0', str(first.messages[-2].get('content')))
                    self.assertEqual(second.run('check'), 'isolated')
                    self.assertIn('"output":"False\\n","exit_code":0', str(second.messages[-2].get('content')))
                self.assertFalse(directory.exists())

    def test_conversation_with_real_tools_and_persistent_files(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Keep generated files in /work.\n', encoding='utf-8')
        write_code = 'from pathlib import Path; value = 42; Path("value.txt").write_text(str(value))'
        read_code = 'from pathlib import Path; assert "value" not in globals(); print(Path("value.txt").read_text())'
        with Agent(AgentConfig(sandbox=self.config)) as agent:
            with patch.object(agent.client.chat.completions, 'create', side_effect=[
                completion(calls=[tool_call(write_code)]), completion('saved'),
                completion(calls=[tool_call(read_code)]), completion('42'),
            ]):
                chat = agent.new_chat()
                self.assertEqual([message['role'] for message in chat.messages], ['system', 'user'])
                self.assertIn('Keep generated files in /work.', str(chat.messages[1].get('content')))
                self.assertEqual(chat.run('save the value'), 'saved')
                self.assertEqual(chat.run('read it again'), '42')
                self.assertIn('42\\n', str(chat.messages[-2].get('content')))
                self.assertEqual(len(chat.messages), 10)
                chat.reset()
                self.assertEqual(len(chat.messages), 2)
        self.assertEqual((self.workdir / 'value.txt').read_text(encoding='utf-8'), '42')

    def test_python_errors(self) -> None:
        result = self.runner.run_py('print("before error"); raise ValueError("test failure")')
        self.assertEqual(result.exit_code, 1)
        self.assertIn('before error', result.output)
        self.assertIn('ValueError: test failure', result.output)
        self.assertFalse(result.timed_out)

    def test_output_limit(self) -> None:
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=1024)).run_py('while True: print("x" * 4096)')
        self.assertTrue(result.output_limit_exceeded)
        self.assertEqual(len(result.output.encode('utf-8')), 1024)
        self.assertFalse(result.timed_out)

    @unittest.skipIf(os.environ.get('GITHUB_ACTIONS') == 'true', 'Docker OOM reporting is unreliable on GitHub Actions')
    # The CI-only skip leaves this body uncovered; its assertions still run locally.
    def test_memory_limit(self) -> None:  # pragma: no cover
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, memory_limit=32 * 1024 * 1024)).run_py('data = bytearray(128 * 1024 * 1024)')
        self.assertTrue(result.oom_killed, result)
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertFalse(result.output_limit_exceeded)

    def test_many_short_output_lines_survive_log_rotation(self) -> None:
        result = self.runner.run_py("import sys; sys.stdout.write('BEGIN\\n' + '\\n' * 50000 + 'END\\n')")
        self.assertEqual(result.output, 'BEGIN\n' + '\n' * 50000 + 'END\n')
        self.assertEqual(result.exit_code, 0)
        self.assertFalse(result.output_limit_exceeded)

    def test_rapid_finite_output_over_limit(self) -> None:
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=2 * 1024 * 1024)).run_py(
            "import sys; sys.stdout.write('BEGIN\\n' + 'x' * (3 * 1024 * 1024) + '\\nEND\\n')"
        )
        self.assertEqual(result.output, 'BEGIN\n' + 'x' * (2 * 1024 * 1024 - 6))
        self.assertTrue(result.output_limit_exceeded)
        self.assertFalse(result.timed_out)

    def test_exit_race_during_output_limit(self) -> None:
        original_kill = Container.kill
        def exit_before_kill(container :Container) -> None:
            container.wait(timeout=5)  # pyright: ignore [reportUnknownMemberType]
            original_kill(container)
        with patch.object(Container, 'kill', autospec=True, side_effect=exit_before_kill) as kill:
            result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=1024)).run_py(
                'import time; print("x" * 4096); time.sleep(0.4)',
            )
        kill.assert_called_once()
        self.assertFalse(result.timed_out)
        self.assertTrue(result.output_limit_exceeded)
