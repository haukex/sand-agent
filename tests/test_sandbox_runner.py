from functools import partial
import os
from pathlib import Path
from socket import SocketIO, socket
import struct
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import ANY, MagicMock, call, patch

from docker import APIClient, DockerClient
from docker.errors import APIError, ImageNotFound, NotFound
from docker.models.containers import Container
from requests import Response
from requests.exceptions import ReadTimeout
from urllib3.exceptions import ProtocolError

from sand_agent import SandboxConfig, SandboxResult, SandboxRunner

# spell: ignore Bxxx healthcheck ijklmnop memswap nofile qrstuvwx rprivate ulimits

class SandboxFixture(unittest.TestCase):

    def setUp(self) -> None:
        # Pylint does not recognize that TestCase.enterContext registers cleanup, including on setup failure.
        self.workdir = Path(self.enterContext(TemporaryDirectory()))  # pylint: disable=consider-using-with
        self.config = SandboxConfig(workdir=self.workdir, runtime='runsc')
        self.runner = SandboxRunner(self.config)
        self.docker = MagicMock(spec=DockerClient)
        self.docker.api = MagicMock(spec=APIClient)
        self.enterContext(patch('sand_agent.sandbox_runner.docker.from_env', return_value=self.docker))
        self.enterContext(patch('sand_agent.sandbox_runner.os.getuid', return_value=1000))
        self.enterContext(patch('sand_agent.sandbox_runner.os.getgid', return_value=1001))
        self.docker.info.return_value = dict.fromkeys(('MemoryLimit', 'SwapLimit', 'PidsLimit', 'CpuCfsPeriod', 'CpuCfsQuota'), True)
        self.docker.images.get.return_value.id = 'sha256:immutable'
        self.docker.images.get.return_value.attrs = {'Config': {}}
        self.container = MagicMock(spec=Container)
        self.container.attrs = {
            'State': {'Status': 'exited', 'ExitCode': 0},
            'HostConfig': {'Memory': 512 * 1024 * 1024, 'MemorySwap': 512 * 1024 * 1024, 'NanoCpus': 1_000_000_000, 'PidsLimit': 64},
        }
        self.docker.containers.create.return_value = self.container
        self.set_output(struct.pack('>BxxxI', 1, 6) + b'hello\n')

    def set_output(self, data :bytes, *, close_writer :bool = True) -> None:
        """Exercise real descriptor polling and SDK reads without a Docker daemon."""
        read_fd, write_fd = os.pipe()
        raw = self.enterContext(os.fdopen(read_fd, 'rb', buffering=0))
        self.writer = self.enterContext(os.fdopen(write_fd, 'wb', buffering=0))
        self.stream = MagicMock(spec=SocketIO, wraps=raw)
        self.container.attach_socket.return_value = self.stream
        self.writer.write(data)
        if close_writer:
            self.writer.close()


class SandboxRunnerTests(SandboxFixture):

    def test_inspection_failure_after_creation_removes_container(self) -> None:
        # Keep the real SDK's create-then-inspect sequence without reading local Docker credentials.
        with patch('docker.utils.config.find_config_file', return_value=None):
            client = DockerClient(version='1.45')
        self.addCleanup(client.close)
        error = ReadTimeout('inspection failed after creation')
        with (
            patch('sand_agent.sandbox_runner.docker.from_env', return_value=client),
            patch.object(client.api, 'info', return_value=self.docker.info.return_value),
            patch.object(client.api, 'inspect_image', return_value={'Id': 'sha256:immutable', 'Config': {}}),
            patch.object(client.api, 'create_container', return_value={'Id': 'created-container', 'Warnings': None}) as create,
            patch.object(client.api, 'inspect_container', side_effect=error),
            patch.object(client.api, 'remove_container') as remove,
            patch.object(client, 'close') as close,
        ):
            with self.assertRaises(ReadTimeout) as caught:
                self.runner.run_py('pass')
            self.assertIs(caught.exception, error)
            create.assert_called_once()
            remove.assert_called_once()
            remove.assert_called_once_with(create.call_args.kwargs['name'], force=True, v=True)
            close.assert_called_once()

    def test_success_and_container_restrictions(self) -> None:
        result = self.runner.run_py('print("hello")')
        self.assertEqual(result, SandboxResult(
            output='hello\n', exit_code=0, timed_out=False, output_limit_exceeded=False, oom_killed=False,
        ))
        self.docker.images.get.assert_called_once_with(self.config.image)
        options = self.docker.containers.create.call_args.kwargs
        self.assertEqual(options['image'], 'sha256:immutable')
        self.assertEqual(options['entrypoint'], ['python'])
        self.assertEqual(options['command'], ['-B', '-u', '-c', 'print("hello")'])
        self.assertEqual(options['working_dir'], '/work')
        self.assertEqual(options['user'], '1000:1001')
        self.assertEqual(options['runtime'], 'runsc')
        self.assertEqual(options['network_mode'], 'none')
        self.assertTrue(options['read_only'])
        self.assertFalse(options['privileged'])
        self.assertEqual(options['cap_drop'], ['ALL'])
        self.assertEqual(options['security_opt'], ['no-new-privileges:true'])
        self.assertFalse(options['use_config_proxy'])
        self.assertEqual(len(options['mounts']), 2)
        self.assertEqual(options['mounts'][0]['Source'], str(self.workdir))
        self.assertEqual(options['mounts'][0]['Target'], '/work')
        self.assertFalse(options['mounts'][0]['ReadOnly'])
        self.assertEqual(options['mounts'][0]['BindOptions']['Propagation'], 'rprivate')
        self.assertEqual(options['mounts'][1]['Target'], '/tmp')
        self.assertFalse(options['mounts'][1]['ReadOnly'])
        self.assertEqual(options['mounts'][1]['Type'], 'bind')
        self.assertEqual(options['mounts'][1]['BindOptions']['Propagation'], 'rprivate')
        self.assertFalse(Path(options['mounts'][1]['Source']).exists(), 'Standalone call did not clean up temporary storage')
        self.assertEqual(options['environment'], {'HOME': '/tmp', 'TMPDIR': '/tmp', 'PYTHONIOENCODING': 'utf-8'})
        self.assertNotIn('tmpfs', options)
        self.assertEqual(options['mem_limit'], 512 * 1024 * 1024)
        self.assertEqual(options['memswap_limit'], options['mem_limit'])
        self.assertEqual(options['pids_limit'], 64)
        self.assertEqual(options['nano_cpus'], 1_000_000_000)
        self.assertEqual(options['ulimits'], [{'Name': 'nofile', 'Soft': 256, 'Hard': 256}, {'Name': 'core', 'Soft': 0, 'Hard': 0}])
        self.assertEqual(options['log_config'], {'Type': 'json-file', 'Config': {'max-size': '1m', 'max-file': '1'}})
        self.assertEqual(options['restart_policy'], {'Name': 'no'})
        self.assertEqual(options['healthcheck'], {'test': ['NONE']})
        self.assertFalse(options['stdin_open'])
        self.assertFalse(options['tty'])
        self.assertLess(self.container.mock_calls.index(call.attach_socket(params={'stdout': 1, 'stderr': 1, 'stream': 1})),
            self.container.mock_calls.index(call.start()))
        self.container.logs.assert_not_called()
        self.docker.api.remove_container.assert_called_once_with(options['name'], force=True, v=True)
        self.container.kill.assert_not_called()
        self.stream.close.assert_called_once()
        self.docker.close.assert_called_once()

    def test_explicit_temporary_directory_and_read_only_data(self) -> None:
        data = self.workdir / 'données with spaces'
        data.mkdir()
        SandboxRunner(SandboxConfig(workdir=self.workdir, ro_data=data)).run_py('pass', tmpdir=self.workdir)
        mounts = self.docker.containers.create.call_args.kwargs['mounts']
        self.assertEqual(mounts[1]['Source'], str(self.workdir))
        self.assertTrue(self.workdir.is_dir(), 'Caller-owned temporary directory was removed')
        self.assertEqual(mounts[2], {
            'Target': '/data', 'Source': str(data), 'Type': 'bind', 'ReadOnly': True, 'BindOptions': {'Propagation': 'rprivate'},
        })

    def test_invalid_data_and_temporary_directories_never_connect(self) -> None:
        path = self.workdir / 'file'
        path.touch()
        for directory, error in ((self.workdir / 'missing', FileNotFoundError), (path, ValueError)):
            for mount in ('ro_data', 'tmpdir'):
                with self.subTest(mount=mount, directory=directory), self.assertRaises(error):
                    if mount == 'ro_data':
                        SandboxRunner(SandboxConfig(workdir=self.workdir, ro_data=directory)).run_py('pass')
                    else:
                        self.runner.run_py('pass', tmpdir=directory)
        self.docker.info.assert_not_called()

    def test_configured_resources_and_default_runtime(self) -> None:
        self.container.attrs['HostConfig'].update(Memory=100_000_000, MemorySwap=100_000_000, NanoCpus=500_000_000, PidsLimit=16)
        SandboxRunner(SandboxConfig(workdir=self.workdir, memory_limit=100_000_000, nano_cpus=500_000_000, pids_limit=16)).run_py('pass')
        options = self.docker.containers.create.call_args.kwargs
        self.assertIsNone(options['runtime'])
        self.assertEqual(options['mem_limit'], 100_000_000)
        self.assertEqual(options['memswap_limit'], 100_000_000)
        self.assertEqual(options['nano_cpus'], 500_000_000)
        self.assertEqual(options['pids_limit'], 16)

    def test_invalid_code_never_connects(self) -> None:
        runner = SandboxRunner(SandboxConfig(workdir=self.workdir, code_limit=4))
        runner.validate_code('éé')
        for code in ('a\x00b', 'ééé', '12345'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                runner.run_py(code)
        self.docker.info.assert_not_called()

    def test_invalid_workspace_and_root_never_connect(self) -> None:
        with self.assertRaises(FileNotFoundError):
            SandboxRunner(SandboxConfig(workdir=self.workdir / 'missing')).run_py('pass')
        path = self.workdir / 'file'
        path.touch()
        with self.assertRaisesRegex(ValueError, 'existing directory'):
            SandboxRunner(SandboxConfig(workdir=path)).run_py('pass')
        with patch('sand_agent.sandbox_runner.os.getuid', return_value=0), self.assertRaisesRegex(RuntimeError, 'non-root'):
            self.runner.run_py('pass')
        self.docker.info.assert_not_called()

    def test_reject_unsupported_daemon_limits(self) -> None:
        for name in ('MemoryLimit', 'SwapLimit', 'PidsLimit', 'CpuCfsPeriod', 'CpuCfsQuota'):
            with self.subTest(name=name):
                self.docker.info.return_value[name] = False
                with self.assertRaisesRegex(RuntimeError, 'must support'):
                    self.runner.run_py('pass')
                self.docker.info.return_value[name] = True
        self.docker.images.get.assert_not_called()
        self.container.start.assert_not_called()
        self.assertEqual(self.docker.close.call_count, 5)

    def test_reject_discarded_container_limits(self) -> None:
        for name, value in self.container.attrs['HostConfig'].copy().items():
            with self.subTest(name=name):
                self.container.attrs['HostConfig'][name] = 0
                with self.assertRaisesRegex(RuntimeError, 'did not apply'):
                    self.runner.run_py('pass')
                self.container.attrs['HostConfig'][name] = value
        self.container.start.assert_not_called()
        self.container.attach_socket.assert_not_called()
        self.assertEqual(self.docker.api.remove_container.call_count, 4)
        self.assertEqual(self.docker.close.call_count, 4)

    def test_reject_image_volumes(self) -> None:
        self.docker.images.get.return_value.attrs = {'Config': {'Volumes': {'/data': {}}}}
        with self.assertRaisesRegex(RuntimeError, 'VOLUME'):
            self.runner.run_py('pass')
        self.docker.containers.create.assert_not_called()
        self.docker.close.assert_called_once()

    def test_reject_image_without_id(self) -> None:
        self.docker.images.get.return_value.id = None
        with self.assertRaisesRegex(RuntimeError, 'immutable ID'):
            self.runner.run_py('pass')
        self.docker.containers.create.assert_not_called()
        self.docker.close.assert_called_once()

    def test_missing_image_never_pulls(self) -> None:
        self.docker.images.get.side_effect = ImageNotFound('not installed')
        with self.assertRaises(ImageNotFound):
            self.runner.run_py('pass')
        self.docker.images.pull.assert_not_called()
        self.docker.containers.create.assert_not_called()
        self.docker.close.assert_called_once()

    def test_output_limit_kills_and_drains(self) -> None:
        self.container.attrs['State'].update(Status='running', ExitCode=137)
        def kill_container() -> None:
            self.stream.close.assert_called_once()
            self.container.attrs['State'].update(Status='exited')
        self.container.kill.side_effect = kill_container
        self.set_output(struct.pack('>BxxxI', 1, 8) + b'abcdefgh')
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=4)).run_py('pass')
        self.assertEqual(result.output, 'abcd')
        self.assertTrue(result.output_limit_exceeded)
        self.assertFalse(result.timed_out)
        self.container.kill.assert_called_once()
        self.container.wait.assert_called_once_with(timeout=10)

    def test_output_limit_exact_boundary_and_decoding(self) -> None:
        runner = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=4))
        self.set_output(struct.pack('>BxxxI', 1, 4) + b'1234')
        self.assertFalse(runner.run_py('pass').output_limit_exceeded)
        self.set_output(struct.pack('>BxxxI', 1, 5) + 'ab€'.encode('utf-8'))
        result = runner.run_py('pass')
        self.assertEqual(result.output, 'ab�')
        self.assertTrue(result.output_limit_exceeded)

    def test_empty_frames_and_stderr(self) -> None:
        self.set_output(struct.pack('>BxxxI', 1, 0) + struct.pack('>BxxxI', 2, 4) + b'err\n')
        self.assertEqual(self.runner.run_py('pass').output, 'err\n')


class OutputTests(SandboxFixture):

    def test_output_limit_closes_attachment_while_inspection_blocks(self) -> None:
        inspecting = Event()
        closed = Event()
        def read_output(_size :int) -> bytes:
            self.assertTrue(inspecting.wait(2), 'Docker inspection never started')
            return struct.pack('>BxxxI', 1, 8) + b'abcdefgh'
        def inspect_container() -> None:
            inspecting.set()
            self.assertTrue(closed.wait(2), 'Output collection stalled during Docker inspection')
        self.stream.read.side_effect = read_output
        self.stream.close.side_effect = closed.set
        self.container.reload.side_effect = inspect_container
        result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=4)).run_py('pass')
        self.assertEqual(result.output, 'abcd')
        self.assertTrue(result.output_limit_exceeded)
        self.assertFalse(result.timed_out)
        self.stream.read.assert_called_once_with(64 * 1024)
        self.stream.close.assert_called_once()
        self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)

    def test_exited_output_overflow_stops_before_drain_timeout(self) -> None:
        # Leave a partial frame and unread output beyond the cap; draining it would exhaust the deadline.
        self.stream.read.side_effect = [struct.pack('>BxxxI', 1, 32) + b'abcdefgh', b'ijklmnop', b'qrstuvwx', b'yz012345', b'']
        with patch('sand_agent.sandbox_runner.time.monotonic', side_effect=[0.0, 0.0, 0.0, 0.5, 1.0]):
            result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=4, docker_timeout=1)).run_py('pass')
        self.assertEqual(result, SandboxResult(
            output='abcd', exit_code=0, timed_out=False, output_limit_exceeded=True, oom_killed=False,
        ))
        self.assertEqual(self.stream.read.call_count, 1)
        self.assertEqual(self.container.reload.call_count, 2)
        self.stream.close.assert_called_once()
        self.container.kill.assert_not_called()
        self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)
        self.docker.close.assert_called_once()

    def test_fragmented_output_and_interrupted_reads(self) -> None:
        frames = struct.pack('>BxxxI', 1, 6) + b'hello\n' + struct.pack('>BxxxI', 2, 4) + b'err\n'
        self.stream.read.side_effect = [None, frames[:2], frames[2:7], frames[7:11], frames[11:], b'']
        self.assertEqual(self.runner.run_py('pass').output, 'hello\nerr\n')

    def test_socket_reads_have_bounded_timeouts(self) -> None:
        stream = MagicMock(spec=socket)
        stream.fileno.return_value = self.stream.fileno()
        stream.recv.side_effect = [TimeoutError('partial TLS record'), struct.pack('>BxxxI', 1, 6) + b'hello\n', b'']
        stream.close.side_effect = self.stream.close
        self.container.attach_socket.return_value = stream
        self.assertEqual(self.runner.run_py('pass').output, 'hello\n')
        stream.settimeout.assert_called_once_with(0.1)
        stream.close.assert_called_once()

    def test_truncated_output_is_rejected(self) -> None:
        for data in (b'\x01\x00', struct.pack('>BxxxI', 1, 4), struct.pack('>BxxxI', 1, 4) + b'ab'):
            with self.subTest(data=data):
                self.set_output(data)
                with self.assertRaisesRegex(RuntimeError, 'Truncated Docker output frame'):
                    self.runner.run_py('pass')
                self.stream.close.assert_called_once()

    def test_invalid_output_stream_is_rejected(self) -> None:
        self.set_output(struct.pack('>BxxxI', 3, 4) + b'oops')
        with self.assertRaisesRegex(RuntimeError, 'Invalid Docker output stream'):
            self.runner.run_py('pass')

    def test_timeout_kills(self) -> None:
        self.container.attrs['State'].update(Status='running', ExitCode=137)
        self.container.kill.side_effect = lambda: self.container.attrs['State'].update(Status='exited')
        with patch('sand_agent.sandbox_runner.time.monotonic', return_value=0.0) as monotonic:
            self.container.start.side_effect = partial(setattr, monotonic, 'return_value', 31.0)
            result = self.runner.run_py('pass')
        self.assertTrue(result.timed_out)
        self.assertFalse(result.output_limit_exceeded)
        self.container.kill.assert_called_once()
        self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)
        self.docker.close.assert_called_once()

    def test_poll_until_exit_after_output_closes_and_oom(self) -> None:
        self.container.attrs['State'].update(Status='running', ExitCode=137, OOMKilled=True)
        def exit_container() -> None:
            if self.container.reload.call_count == 4:
                self.container.attrs['State'].update(Status='dead')
        self.container.reload.side_effect = exit_container
        result = self.runner.run_py('pass')
        self.assertEqual(result.exit_code, 137)
        self.assertTrue(result.oom_killed)
        self.container.kill.assert_not_called()

    def test_exit_race_during_timeout_and_output_limit(self) -> None:
        for overflow in (False, True):
            with self.subTest(overflow=overflow):
                self.container.attrs['State'].update(Status='running')
                self.container.kill.reset_mock()
                self.set_output(struct.pack('>BxxxI', 1, 6) + b'hello\n' if overflow else b'', close_writer=overflow)
                response = Response()
                response.status_code = 409
                def exit_before_kill(error_response :Response = response) -> None:
                    self.container.attrs['State'].update(Status='exited')
                    raise APIError('already stopped', response=error_response)
                self.container.kill.side_effect = exit_before_kill
                with patch('sand_agent.sandbox_runner.time.monotonic', return_value=0.0) as monotonic:
                    if not overflow:
                        self.container.start.side_effect = partial(setattr, monotonic, 'return_value', 31.0)
                    else:
                        self.container.start.side_effect = None
                    result = SandboxRunner(SandboxConfig(workdir=self.workdir, output_limit=4 if overflow else 64)).run_py('pass')
                self.container.kill.assert_called_once()
                self.assertEqual(result.timed_out, not overflow)
                self.assertEqual(result.output_limit_exceeded, overflow)
                self.assertEqual(result.output, 'hell' if overflow else '')

    def test_other_kill_failures_propagate(self) -> None:
        self.container.attrs['State'].update(Status='running')
        for status in (409, 500):
            with self.subTest(status=status):
                self.set_output(b'')
                response = Response()
                response.status_code = status
                self.container.kill.side_effect = APIError('kill failed', response=response, explanation='kill failed')
                with patch('sand_agent.sandbox_runner.time.monotonic', return_value=0.0) as monotonic:
                    self.container.start.side_effect = partial(setattr, monotonic, 'return_value', 31.0)
                    with self.assertRaisesRegex(APIError, 'kill failed'):
                        self.runner.run_py('pass')
                self.stream.close.assert_called_once()

    def test_transport_errors_are_not_swallowed(self) -> None:
        for status in ('running', 'exited'):
            for error in (OSError('stream failed'), ProtocolError('connection interrupted')):
                with self.subTest(status=status, error=error):
                    self.container.attrs['State'].update(Status=status)
                    self.set_output(b'')
                    self.stream.read.side_effect = error
                    with self.assertRaises(type(error)) as caught:
                        self.runner.run_py('pass')
                    self.assertIs(caught.exception, error)
                    self.stream.close.assert_called_once()
        self.assertEqual(self.docker.close.call_count, 4)
        self.assertEqual(self.docker.api.remove_container.call_count, 4)

    def test_stalled_output_is_closed_on_drain_timeout(self) -> None:
        self.set_output(b'', close_writer=False)
        runner = SandboxRunner(SandboxConfig(workdir=self.workdir, docker_timeout=1))
        with patch('sand_agent.sandbox_runner.time.monotonic', side_effect=[0.0, 0.0, 0.0, 2.0]):
            with self.assertRaisesRegex(RuntimeError, 'output stream did not close'):
                runner.run_py('pass')
        self.stream.close.assert_called_once()
        self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)
        self.docker.close.assert_called_once()

    def test_failures_cleanup(self) -> None:
        for method in (self.docker.info, self.docker.containers.create, self.container.attach_socket,
                self.container.start, self.container.reload, self.container.wait):
            with self.subTest(method=method):
                self.set_output(b'')
                self.docker.api.remove_container.reset_mock()
                self.docker.close.reset_mock()
                method.side_effect = APIError('failed')
                with self.assertRaises(APIError):
                    self.runner.run_py('pass')
                if method is self.docker.info:
                    self.docker.api.remove_container.assert_not_called()
                else:
                    self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)
                if method not in (self.docker.info, self.docker.containers.create, self.container.attach_socket):
                    self.stream.close.assert_called_once()
                self.docker.close.assert_called_once()
                method.side_effect = None

    def test_registration_failure_closes_stream(self) -> None:
        with patch('sand_agent.sandbox_runner.select.poll') as poll:
            poll.return_value.register.side_effect = OSError('cannot poll stream')
            with self.assertRaisesRegex(OSError, 'cannot poll stream'):
                self.runner.run_py('pass')
        self.stream.close.assert_called_once()
        self.container.start.assert_not_called()
        self.docker.close.assert_called_once()

    def test_response_owns_attachment_cleanup(self) -> None:
        response = MagicMock(spec=Response)
        self.stream.configure_mock(_response=response)
        self.runner.run_py('pass')
        response.close.assert_called_once()
        self.stream.close.assert_not_called()

    def test_stream_close_failure_still_cleans_up(self) -> None:
        self.stream.close.side_effect = OSError('close failed')
        with self.assertRaisesRegex(OSError, 'close failed'):
            self.runner.run_py('pass')
        self.docker.api.remove_container.assert_called_once_with(ANY, force=True, v=True)
        self.docker.close.assert_called_once()

    def test_removed_container_is_allowed(self) -> None:
        self.docker.api.remove_container.side_effect = NotFound('already removed')
        self.assertEqual(self.runner.run_py('pass').exit_code, 0)
        self.docker.close.assert_called_once()

    def test_cleanup_failure_is_not_hidden(self) -> None:
        self.docker.api.remove_container.side_effect = APIError('cleanup failed')
        with self.assertRaisesRegex(APIError, 'cleanup failed'):
            self.runner.run_py('pass')
        self.stream.close.assert_called_once()
        self.docker.close.assert_called_once()
