"""Execute untrusted Python only in disposable, restricted Docker containers."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from functools import partial
import os
import select
from socket import SocketIO
import struct
from threading import Event
import time
from typing import Protocol, TypedDict
from uuid import uuid4

import docker
from docker.errors import APIError, NotFound
from docker.types import LogConfig, Mount, Ulimit
from requests import Response

from .config import SandboxConfig

# spell: ignore healthcheck memswap nofile rprivate ulimits

class SandboxResult(TypedDict):
    output :str
    exit_code :int
    timed_out :bool
    output_limit_exceeded :bool
    oom_killed :bool


class _OutputSocket(Protocol):
    def close(self) -> None: ...
    def recv(self, size :int, /) -> bytes: ...
    def settimeout(self, timeout :float, /) -> None: ...


class _AttachedOutput:
    """Drain Docker's attachment independently of blocking control requests."""

    def __init__(self, stream :SocketIO|_OutputSocket, limit :int):
        self.stream = stream
        self.output = bytearray()
        self.exceeded = False
        self._response :Response|None = getattr(stream, '_response', None)
        self._stop = Event()
        try:
            self._poller = select.poll()
            if isinstance(stream, SocketIO):
                self._poller.register(stream, select.POLLIN)
            else:
                # A partial TLS record must not block execution deadlines or cleanup.
                stream.settimeout(0.1)
        except Exception:
            self._close_stream()
            raise
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future = self._executor.submit(self._read, limit)

    @property
    def closed(self) -> bool:
        return self._future.done()

    def close(self) -> None:
        self._stop.set()
        try:
            self._future.result()
        finally:
            self._executor.shutdown()

    def _close_stream(self) -> None:
        # The response owns the socket; closing SocketIO first breaks HTTP cleanup.
        if self._response is not None:
            self._response.close()
        else:
            self.stream.close()

    def collect(self) -> None:
        if self.closed:
            time.sleep(0.1)
        else:
            wait((self._future,), timeout=0.1)
        if self.closed:
            self._future.result()

    def _read(self, limit :int) -> None:
        pending = bytearray()
        remaining = 0
        try:
            while not self._stop.is_set():
                try:
                    if isinstance(self.stream, SocketIO):
                        if not self._poller.poll(100):
                            continue
                        chunk = self.stream.read(64 * 1024)
                    else:
                        # TLS and SSH can buffer data that descriptor polling cannot see.
                        chunk = self.stream.recv(64 * 1024)
                except TimeoutError:
                    continue
                if chunk is None:
                    continue
                if not chunk:
                    if pending or remaining:
                        raise RuntimeError('Truncated Docker output frame')
                    return
                pending.extend(chunk)
                while pending:
                    if not remaining:
                        if len(pending) < 8:
                            break
                        stream_id, remaining = struct.unpack('>BxxxI', pending[:8])
                        del pending[:8]
                        if stream_id not in (1, 2):
                            raise RuntimeError('Invalid Docker output stream')
                    size = min(remaining, len(pending))
                    available = limit - len(self.output)
                    self.output.extend(pending[:min(size, available)])
                    if size > available:
                        self.exceeded = True
                        return
                    del pending[:size]
                    remaining -= size
        finally:
            self._close_stream()


class SandboxRunner:
    """Run fresh Python processes, sharing only the configured host workspace."""

    def __init__(self, config :SandboxConfig):
        self.config = config

    def validate_code(self, code :str) -> None:
        if '\x00' in code:
            raise ValueError('Code must not contain NUL characters')
        if len(code.encode('utf-8')) > self.config.code_limit:
            raise ValueError('Code exceeds the size limit in UTF-8 bytes')

    def run(self, code :str) -> SandboxResult:
        """Execute Python; always remove the container and close its Docker client."""
        self.validate_code(code)
        workdir = self.config.workdir.expanduser().resolve(strict=True)
        if not workdir.is_dir():
            raise ValueError('Sandbox workdir must be an existing directory')
        if not os.getuid():
            raise RuntimeError('Run this application as a non-root Linux or WSL user')

        client = docker.from_env(timeout=self.config.docker_timeout)
        container_name :str|None = None
        try:
            # attach_socket() bypasses the SDK's timeout handling; bind a default on this private client's POST requests.
            client.api.post = partial(client.api.post, timeout=self.config.docker_timeout)  # type: ignore[method-assign]
            capabilities = client.info()
            if any(capabilities.get(name) is not True for name in ('MemoryLimit', 'SwapLimit', 'PidsLimit', 'CpuCfsPeriod', 'CpuCfsQuota')):
                raise RuntimeError('Docker must support memory, swap, PID, and CPU limits')
            # Resolve an installed image to its immutable local ID; never pull/build.
            image = client.images.get(self.config.image)
            if not image.id:
                raise RuntimeError('Sandbox image has no immutable ID')
            if image.attrs.get('Config', {}).get('Volumes'):
                raise RuntimeError('Sandbox image must not declare VOLUME paths')
            # The SDK inspects after creation; keep a cleanup target even if that inspection fails.
            container_name = f"sb-py-agent-{uuid4().hex}"
            container = client.containers.create(
                image=image.id,
                name=container_name,
                entrypoint=['python'],
                command=['-B', '-u', '-c', code],
                working_dir='/work',
                user=f"{os.getuid()}:{os.getgid()}",
                environment={'HOME': '/tmp', 'TMPDIR': '/tmp', 'PYTHONIOENCODING': 'utf-8'},
                use_config_proxy=False,
                runtime=self.config.runtime,
                network_mode='none',
                read_only=True,
                cap_drop=['ALL'],
                security_opt=['no-new-privileges:true'],
                privileged=False,
                mounts=[Mount(target='/work', source=str(workdir), type='bind', read_only=False, propagation='rprivate')],
                tmpfs={'/tmp': 'rw,noexec,nosuid,nodev,size=64m,mode=1777'},
                shm_size='16m',
                mem_limit=self.config.memory_limit,
                memswap_limit=self.config.memory_limit,
                nano_cpus=self.config.nano_cpus,
                pids_limit=self.config.pids_limit,
                ulimits=[Ulimit(name='nofile', soft=256, hard=256), Ulimit(name='core', soft=0, hard=0)],
                log_config=LogConfig(type='json-file', config={'max-size': '1m', 'max-file': '1'}),
                healthcheck={'test': ['NONE']},
                # Docker's "no" restart policy is supported but absent from the SDK stubs.
                restart_policy={'Name': 'no'},  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
                labels={'application': 'local-python-sandbox'},
                stdin_open=False,
                tty=False,
            )
            if any(container.attrs['HostConfig'].get(name) != value for name, value in {
                'Memory': self.config.memory_limit, 'MemorySwap': self.config.memory_limit,
                'NanoCpus': self.config.nano_cpus, 'PidsLimit': self.config.pids_limit,
            }.items()):
                raise RuntimeError('Docker did not apply the requested sandbox resource limits')
            # Attach before starting: rotating daemon logs are not an output transport.
            # Docker's attachment stubs leave the params argument untyped.
            stream = container.attach_socket(params={'stdout': 1, 'stderr': 1, 'stream': 1})  # pyright: ignore[reportUnknownMemberType]
            with closing(
                # The SDK's attachment return type omits socket methods on supported transports.
                _AttachedOutput(stream, self.config.output_limit),  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
            ) as output:
                deadline = time.monotonic() + self.config.time_limit
                container.start()
                timed_out = False
                drain_deadline :float|None = None
                while True:
                    # With restarts disabled, terminal state remains valid while attachment output drains.
                    if drain_deadline is None or container.attrs['State']['Status'] not in {'exited', 'dead'}:
                        container.reload()
                    if container.attrs['State']['Status'] in {'exited', 'dead'}:
                        # Once output exceeds the cap, no further draining or status polling is useful.
                        if output.closed or output.exceeded:
                            break
                        if drain_deadline is None:
                            drain_deadline = time.monotonic() + self.config.docker_timeout
                    elif drain_deadline is None and (output.exceeded or time.monotonic() >= deadline):
                        timed_out = not output.exceeded
                        # Release attachment backpressure before Docker waits for the process to die.
                        output.close()
                        try:
                            container.kill()
                        except APIError as ex:
                            if ex.status_code != 409:
                                raise
                            container.reload()
                            if container.attrs['State']['Status'] not in {'exited', 'dead'}:
                                raise
                        drain_deadline = time.monotonic() + self.config.docker_timeout
                    if drain_deadline is not None and time.monotonic() >= drain_deadline:
                        raise RuntimeError('Sandbox output stream did not close')
                    output.collect()
                container.wait(timeout=self.config.docker_timeout)
            container.reload()
            state = container.attrs['State']
            return {
                'output': output.output.decode('utf-8', errors='replace'),
                'exit_code': state['ExitCode'],
                'timed_out': timed_out,
                'output_limit_exceeded': output.exceeded,
                'oom_killed': bool(state.get('OOMKilled', False)),
            }
        finally:
            # force=True also terminates a running container after errors.
            try:
                if container_name is not None:
                    try:
                        client.api.remove_container(container_name, force=True, v=True)
                    except NotFound:
                        pass
            finally:
                client.close()
