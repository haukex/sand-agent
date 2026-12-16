#!/usr/bin/env python3
"""Build the sandbox using a portable, host-owned documentation cache."""

from argparse import ArgumentParser, Namespace, REMAINDER
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
from tarfile import TarFile, TarInfo
from tempfile import TemporaryDirectory, TemporaryFile
import tomllib

LOG = logging.getLogger(__name__)

# spell: ignore pandoc

class Builder:
    def __init__(self, cache :Path, *, cache_version :str, image :str, flags :list[str], refresh :bool, offline :bool):
        self.cache = cache.expanduser().resolve()
        self.cache_version = cache_version
        self.image = image
        self.flags = flags
        self.refresh = refresh
        self.offline = offline
        self.tools_image = 'sand-agent-doc-tools:local'
        self.files :dict[str, tuple[bytes, int]] = {}
        sandbox = Path(__file__).resolve().parent
        for path in (sandbox / 'Dockerfile', sandbox / 'requirements.txt', sandbox / 'fetch_docs.py',
                     sandbox / 'docs-sources.json', sandbox / 'install_docs_deps.py', sandbox.parent / 'pyproject.toml'):
            self.files[path.name] = (path.read_bytes(), path.stat().st_mode & 0o777)

    def build(self, *, tools :bool = False, manuals :Path|None = None) -> None:
        command = ['docker', 'build', *self.flags, '--tag', self.tools_image if tools else self.image]
        if tools:
            command.extend(['--target', 'documentation-tools'])
        if manuals is not None:
            command.extend(['--build-context', f'offline-docs={manuals}'])
        with TemporaryFile() as context:
            with TarFile(fileobj=context, mode='w') as archive:
                for name, (content, mode) in self.files.items():
                    entry = TarInfo(name)
                    entry.size = len(content)
                    entry.mode = mode
                    archive.addfile(entry, BytesIO(content))
            context.seek(0)
            subprocess.run([*command, '-'], stdin=context, check=True)

    def tool_output(self, *command :str) -> str:
        return subprocess.run(
            ['docker', 'run', '--rm', '--pull=never', '--network=none', '--entrypoint', command[0], self.tools_image, *command[1:]],
            capture_output=True, encoding='utf-8', check=True,
        ).stdout

    def inputs(self) -> dict[str, str]:
        return {
            'python_version': self.tool_output('python', '--version').strip().removeprefix('Python '),
            'bash_version': self.tool_output('bash', '-c', 'printf %s "$BASH_VERSION"').partition('(')[0],
            'pandoc_version': self.tool_output('pandoc', '--version'),
            'generator': sha256(self.files['fetch_docs.py'][0]).hexdigest(),
            'sources': sha256(self.files['docs-sources.json'][0]).hexdigest(),
            'requirements': sha256(self.files['requirements.txt'][0]).hexdigest(),
            'dependencies': json.dumps(tomllib.loads(self.files['pyproject.toml'][0].decode('utf-8'))
                                       ['project']['optional-dependencies']['docs']),
        }

    def validate(self, manuals :Path, inputs :dict[str, str]) -> None:
        manifest = json.loads((manuals / 'manifest.json').read_text(encoding='utf-8'))['manuals']
        sources = json.loads(self.files['docs-sources.json'][0])
        requirements = dict(re.findall(r'^([\w.-]+)\s*==\s*([\w.+-]+)', self.files['requirements.txt'][0].decode('utf-8'), re.MULTILINE))
        requirements.update({name: inputs['bash_version'] if name == 'bash' else source.get('package_version', '')
                             for name, source in sources.items() if source.get('format') == 'text'})
        if set(manifest) != {'python', *requirements} or not (manuals / 'README.md').is_file():
            raise ValueError('Cached manuals do not match the required package set')
        if manifest['python']['package_version'] != inputs['python_version']:
            raise ValueError('Cached Python manual does not match the sandbox interpreter')
        for name, version in requirements.items():
            # A manual's note can also report unavailable upstream pages after the configured source note.
            if (manifest[name]['package_version'] != version
                    or any(manifest[name].get(key) != value for key, value in sources[name].items() if key != 'note')
                    or not manifest[name].get('note', '').startswith(sources[name].get('note', ''))):
                raise ValueError(f"{name}: cached manual does not match the requirement or source configuration")
        for name, manual in manifest.items():
            if not (manuals / name / manual['entry']).is_file():
                raise ValueError(f"{name}: missing cached manual entry point")

    def import_manuals(self, image :str, destination :Path) -> None:
        container = subprocess.run(['docker', 'create', '--network=none', image],
                                   capture_output=True, encoding='utf-8', check=True).stdout.strip()
        try:
            subprocess.run(['docker', 'cp', f'{container}:/opt/docs/.', str(destination)], check=True)
        finally:
            subprocess.run(['docker', 'rm', container], check=True)

    def manuals(self, inputs :dict[str, str], import_image :str|None) -> Path:
        fingerprint = sha256(json.dumps(inputs, sort_keys=True).encode('utf-8')).hexdigest()
        bundles = self.cache / self.cache_version / 'bundles'
        bundles.mkdir(parents=True, exist_ok=True)
        bundle = bundles / fingerprint
        if not self.refresh and (bundle / 'complete.json').is_file():
            self.validate(bundle / 'docs', inputs)
            LOG.info('Reusing completed manuals from %s', bundle / 'docs')
            return bundle / 'docs'
        if self.offline and import_image is None:
            raise ValueError('No completed manual bundle for these inputs; run once without --offline to generate it')
        with TemporaryDirectory(prefix=f'.{fingerprint}-', dir=bundles) as temporary:
            staging = Path(temporary)
            if import_image is not None:
                LOG.info('Importing existing manuals from %s without downloading documentation', import_image)
                (staging / 'docs').mkdir()
                self.import_manuals(import_image, staging / 'docs')
            else:
                LOG.info('Generating manuals using host cache %s', self.cache / self.cache_version)
                subprocess.run([
                    'docker', 'run', '--rm', '--pull=never', '--read-only', '--user', f'{os.getuid()}:{os.getgid()}',
                    '--env', 'HOME=/tmp', '--tmpfs', '/tmp:rw,nosuid,nodev,size=128m,mode=1777',
                    '--mount', f'type=bind,src={self.cache},dst=/cache', '--entrypoint', 'python', self.tools_image,
                    '-B', '/build/fetch_docs.py', '--cache', f'/cache/{self.cache_version}',
                    '--output', f"/cache/{staging.relative_to(self.cache).as_posix()}/docs", *(['--refresh'] if self.refresh else []),
                ], check=True)
            self.validate(staging / 'docs', inputs)
            (staging / 'complete.json').write_text(json.dumps(inputs, indent=2) + '\n', encoding='utf-8')
            if bundle.exists():
                shutil.rmtree(bundle)
            staging.rename(bundle)
        return bundle / 'docs'


class Options(Namespace):
    cache :Path
    cache_version :str
    image :str
    refresh :bool
    offline :bool
    import_manuals_from_image :str|None
    docker_flags :list[str]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path.home() / '.cache' / 'sand-agent-docs')
    parser.add_argument('--cache-version', default='1', help='Documentation cache namespace')
    parser.add_argument('--image', default='sand-agent-box:latest')
    parser.add_argument('--refresh', action='store_true', help='Fetch a fresh documentation snapshot')
    parser.add_argument('--offline', action='store_true', help='Require a completed bundle; never fetch documentation')
    parser.add_argument('--import-manuals-from-image', help='Adopt existing, unchanged manuals after checking their versions and sources')
    parser.add_argument('docker_flags', nargs=REMAINDER, help='Extra docker build flags after --')
    args = parser.parse_args(namespace=Options())
    if not args.cache_version.isdecimal() or int(args.cache_version) < 1:
        parser.error('--cache-version must be a positive integer')
    if args.refresh and args.offline:
        parser.error('--refresh and --offline cannot be combined')
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    builder = Builder(args.cache, cache_version=args.cache_version, image=args.image,
                      flags=args.docker_flags[1:] if args.docker_flags[:1] == ['--'] else args.docker_flags,
                      refresh=args.refresh, offline=args.offline)
    builder.cache.mkdir(parents=True, exist_ok=True)
    with (builder.cache / '.lock').open('w', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        builder.build(tools=True)
        manuals = builder.manuals(builder.inputs(), args.import_manuals_from_image)
        builder.build(manuals=manuals)
    LOG.info('Built %s; documentation cache: %s', args.image, builder.cache)


if __name__ == '__main__':
    main()
