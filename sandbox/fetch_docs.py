#!/usr/bin/env python3
"""Prepare searchable offline manuals without importing or executing documentation examples."""

from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import batched
import gzip
import inspect
import json
import logging
from pathlib import Path, PurePosixPath
import platform
import posixpath
import re
import shutil
import subprocess
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from bs4 import BeautifulSoup, Tag

# spell: ignore SANDDOCS copybtn docstrings genindex headerlink llms modindex pandoc rowspan viewcode whatsnew

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    documentation_version :str
    url :str
    version_pattern :str
    package_version :str = ''
    archive_url :str = ''
    format :str = 'html'
    paths :list[str] = field(default_factory=list[str])
    note :str = ''
    description :str = ''
    entry :str = 'index.md'


@dataclass(frozen=True)
class TextSource(Source):
    encoding :str = 'utf-8'


class Downloads:
    """Cache successful responses on disk; preserve checksums for the output manifest."""

    def __init__(self, cache :Path, refresh :bool):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.records :dict[str, tuple[str, int]] = {}
        self.lock = Lock()
        self.hits = 0
        self.fetched = 0

    def get(self, url :str) -> bytes:
        path = self.cache / sha256(url.encode('utf-8')).hexdigest()
        data :bytes
        cached = path.is_file() and (not self.refresh or url in self.records)
        if cached:
            data = path.read_bytes()
        else:
            attempt = 0
            while True:
                try:
                    with urlopen(Request(url, headers={
                        'User-Agent': 'sand-agent-offline-docs/0.1 (+https://github.com/haukex/sand-agent)',
                    }), timeout=45) as response:
                        data = response.read()
                    temporary = path.with_suffix('.tmp')
                    temporary.write_bytes(data)
                    temporary.replace(path)
                    break
                except (URLError, TimeoutError) as ex:
                    if isinstance(ex, HTTPError):
                        if ex.code < 500 and ex.code != 429:
                            raise
                    if attempt == 3:
                        raise
                    LOG.warning('Retrying %s after %s', url, ex)
                    time.sleep(2 ** attempt)
                    attempt += 1
        with self.lock:
            self.records[url] = (sha256(data).hexdigest(), len(data))
            self.hits += int(cached)
            self.fetched += int(not cached)
        return data


class Manual:
    """Convert one package's selected pages, keeping links within that manual local."""

    def __init__(self, name :str, source :Source, directory :Path, downloads :Downloads, *, workers :int, limit :int):
        self.name = name
        self.source = source
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.downloads = downloads
        self.workers = workers
        self.limit = limit
        self.pages :dict[str, str] = {}
        self.symbols :dict[str, str] = {}
        self.unavailable :dict[str, int] = {}

    def relative(self, url :str) -> str|None:
        target = urlsplit(urljoin(self.source.url, url))
        base = urlsplit(self.source.url)
        if target.scheme != 'https' or target.netloc != base.netloc or not target.path.startswith(base.path):
            return None
        relative = unquote(target.path[len(base.path):])
        if not relative or relative.endswith('/'):
            relative += 'index.md' if self.source.format == 'markdown' else 'index.html'
        path = PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts or not relative.endswith(('.html', '.md')):
            return None
        if relative.startswith(('_', 'search.', 'genindex.', 'py-modindex.', 'sg_execution_times.',
                                'development/', 'devel/', 'contributing/', 'whatsnew/', 'release/',
                                'users/prev_whats_new/', 'users/release_notes.html',
                                'get-started/changelog/', 'get-started/contributing/')):
            return None
        if relative not in ('index.html', 'index.md') and self.source.paths and not relative.startswith(tuple(self.source.paths)):
            return None
        return path.as_posix()

    def check_version(self, html :bytes) -> None:
        soup = BeautifulSoup(html.decode('utf-8'), 'html.parser')
        match = re.search(self.source.version_pattern, soup.get_text(' ', strip=True))
        if match is None or match[1] != self.source.documentation_version:
            raise ValueError(f"{self.name}: expected documentation {self.source.documentation_version}; version check failed")
        footer = '\n\n'.join(dict.fromkeys(tag.get_text(' ', strip=True) for tag in soup.select('footer, .copyright')))
        (self.directory / 'NOTICE.txt').write_text(f"Upstream: {self.source.url}\n\n{footer}\n", encoding='utf-8')

    # Keep source metadata, link rewrites, and verbatim blocks together so each page is parsed only once.
    def html_page(self, item :tuple[str, bytes]) -> tuple[str, str, list[str], dict[str, str]]:  # pylint: disable=too-many-locals
        relative, data = item
        url = urljoin(self.source.url, relative)
        soup = BeautifulSoup(data.decode('utf-8'), 'html.parser')
        links = sorted({target for tag in soup.select('a[href]')
                        if isinstance(href := tag.get('href'), str)
                        and (target := self.relative(urljoin(url, href))) is not None})
        output = PurePosixPath(relative).with_suffix('.md')
        article = soup.select_one('article')
        if article is None:
            article = soup.select_one('[role="main"]')
        if article is None:
            redirect = soup.select_one('meta[http-equiv="refresh" i]')
            content = redirect.get('content') if redirect is not None else None
            match = re.search(r'url\s*=\s*(.+)', content, flags=re.IGNORECASE) if isinstance(content, str) else None
            target = self.relative(urljoin(url, match[1].strip(" '\""))) if match else None
            if target is None:
                raise ValueError(f"{url}: no documentation article or local redirect found")
            self.write(output, f"# {output.stem}\n\nThis alias redirects to "
                       f"[{PurePosixPath(target).stem}]({posixpath.relpath(PurePosixPath(target).with_suffix('.md'), output.parent)}).", url)
            return output.as_posix(), output.stem, [target], {output.stem: output.as_posix()}
        heading = article.find('h1')
        title = heading.get_text(' ', strip=True).rstrip('¶#').strip() if isinstance(heading, Tag) else relative
        symbols = {identifier: output.as_posix() for tag in article.select('[id]')
                   if isinstance(identifier := tag.get('id'), str) and identifier.startswith(f"{self.name}.")}
        for tag in article.select('script, style, nav, button, svg, .headerlink, .viewcode-link, .copybtn'):
            tag.decompose()
        for tag in article.select('a[href]'):
            href = tag.get('href')
            if isinstance(href, str):
                absolute = urljoin(url, href)
                target = self.relative(absolute)
                tag['href'] = posixpath.relpath(PurePosixPath(target).with_suffix('.md'), output.parent) if target else absolute
        blocks :dict[str, str] = {}
        for tag in article.select('pre'):
            token = f"SANDDOCS{sha256(data).hexdigest()[:12].upper()}{len(blocks)}END"
            fence = '`' * max(3, max((len(match[0]) for match in re.finditer(r'`+', tag.get_text())), default=0) + 1)
            blocks[token] = f"{fence}\n{tag.get_text().rstrip('\n')}\n{fence}"
            placeholder = soup.new_tag('p')
            placeholder.string = token
            tag.replace_with(placeholder)
        for tag in article.select('.math'):
            formula = tag.get_text().strip()
            if formula.startswith(('\\(', '\\[')) and formula.endswith(('\\)', '\\]')):
                formula = formula[2:-2]
            token = f"SANDDOCS{sha256(data).hexdigest()[:12].upper()}{len(blocks)}END"
            blocks[token] = f"$$\n{formula}\n$$" if tag.name == 'div' else f"${formula}$"
            tag.replace_with(token)
        for tag in article.select('img'):
            tag.replace_with(f"[Figure: {tag.get('alt', '')}; {urljoin(url, str(tag.get('src', '')))}]")
        for tag in article.find_all(True):
            tag.attrs = {key: value for key, value in tag.attrs.items() if key in ('href', 'colspan', 'rowspan')}
        for tag in article.select('div, span, section'):
            tag.unwrap()
        content = subprocess.run(
            ['pandoc', '--from=html', '--to=markdown-raw_html-native_divs-native_spans', '--wrap=none'],
            input=article.decode_contents(), capture_output=True, encoding='utf-8', check=True, timeout=60,
        ).stdout.strip()
        for token, replacement in blocks.items():
            content = content.replace(token, replacement)
        if not content:
            raise ValueError(f"{url}: conversion produced an empty page")
        self.write(output, content, url)
        return output.as_posix(), title, links, symbols

    def write(self, path :PurePosixPath, content :str, url :str) -> None:
        destination = self.directory / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            f"Source: {url}\nPackage: {self.name} {self.source.package_version}; "
            f"documentation: {self.source.documentation_version}\n\n{content}\n", encoding='utf-8',
        )

    def record(self, result :tuple[str, str, list[str], dict[str, str]]) -> list[str]:
        path, title, links, symbols = result
        self.pages[path] = title
        self.symbols.update(symbols)
        if len(self.pages) > self.limit:
            raise ValueError(f"{self.name}: exceeded --max-pages={self.limit}; check the documentation scope")
        if not len(self.pages) % 100:
            LOG.info('%s: %s pages', self.name, len(self.pages))
        return links

    def archive(self, executor :ThreadPoolExecutor) -> None:
        LOG.info('%s: downloading HTML archive', self.name)
        with ZipFile(BytesIO(self.downloads.get(self.source.archive_url))) as archive:
            root = min((PurePosixPath(name).parent for name in archive.namelist() if name.endswith('/index.html') or name == 'index.html'),
                       key=lambda path: len(path.parts))
            self.check_version(archive.read((root / 'index.html').as_posix()))
            entries :list[tuple[str, str]] = []
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                name = entry.filename
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError(f"Unsafe archive path: {name}")
                if path.is_relative_to(root) and (relative := self.relative(path.relative_to(root).as_posix())) is not None:
                    entries.append((relative, name))
            for batch in batched(sorted(entries), self.workers * 2):
                for result in executor.map(self.html_page, ((relative, archive.read(name)) for relative, name in batch)):
                    self.record(result)

    def crawl(self, executor :ThreadPoolExecutor) -> None:
        queue = ['index.html']
        seen = set(queue)
        while queue:
            batch, queue = queue[:self.workers], queue[self.workers:]
            for result in executor.map(self.download_page, batch):
                for relative in self.record(result):
                    if relative not in seen:
                        seen.add(relative)
                        queue.append(relative)
                if len(seen) > self.limit:
                    raise ValueError(f"{self.name}: discovered more than --max-pages={self.limit} pages")

    def download_page(self, relative :str) -> tuple[str, str, list[str], dict[str, str]]:
        url = urljoin(self.source.url, relative)
        try:
            data = self.downloads.get(url)
        except HTTPError as ex:
            if ex.code not in (404, 410):
                raise
            LOG.warning('%s: upstream page unavailable (%s): %s', self.name, ex.code, url)
            with self.downloads.lock:
                self.unavailable[relative] = ex.code
            output = PurePosixPath(relative).with_suffix('.md')
            self.write(output, f"# Upstream page unavailable\n\nThe upstream server returned HTTP {ex.code} for this page.\n"
                       'Search the other manual pages, or use `python -m pydoc PACKAGE.OBJECT` for installed API help.', url)
            return output.as_posix(), f"Unavailable upstream: {relative}", [], {}
        return self.html_page((relative, data))

    def markdown(self, executor :ThreadPoolExecutor) -> None:
        index = self.downloads.get(urljoin(self.source.url, 'llms.txt')).decode('utf-8')
        pages = sorted({relative for url in re.findall(r'https://[^\s)>]+\.md', index)
                        if (relative := self.relative(url)) is not None})
        if not pages:
            raise ValueError(f"{self.name}: no Markdown pages found in llms.txt")
        for batch in batched(pages, self.workers * 2):
            for relative, data in zip(batch, executor.map(self.downloads.get, (urljoin(self.source.url, path) for path in batch)), strict=True):
                content = data.decode('utf-8')
                heading = re.search(r'^# (.+)', content, flags=re.MULTILINE)
                if heading is None:
                    raise ValueError(f"{relative}: missing Markdown title")
                content = content[heading.start():]
                for url in re.findall(r'\]\((https://[^\s)]+)\)', content):
                    if (local := self.relative(url)) is not None:
                        content = content.replace(f"]({url})", f"]({posixpath.relpath(local, PurePosixPath(relative).parent)})")
                self.write(PurePosixPath(relative), content, urljoin(self.source.url, relative))
                self.record((relative, heading[1], [], {}))

    def build(self) -> dict[str, object]:
        LOG.info('%s: package %s, documentation %s', self.name, self.source.package_version, self.source.documentation_version)
        prepared = self.downloads.cache / ('manual-' + sha256((
            inspect.getsource(Manual) + json.dumps(asdict(self.source), sort_keys=True)
            + (subprocess.run(['pandoc', '--version'], capture_output=True, encoding='utf-8', check=True).stdout
               if self.source.format == 'html' else 'native-markdown')
        ).encode('utf-8')).hexdigest())
        if not self.downloads.refresh and (prepared / 'manual.json').is_file():
            shutil.copytree(prepared / 'pages', self.directory, dirs_exist_ok=True)
            LOG.info('%s: reused completed manual from cache', self.name)
            return {**json.loads((prepared / 'manual.json').read_text(encoding='utf-8')),
                    'cache_hits': 0, 'fetched': 0, 'prepared_cache': True}
        if self.source.note:
            LOG.warning('%s: %s', self.name, self.source.note)
        self.check_version(self.downloads.get(self.source.url))
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            if self.source.format == 'markdown':
                self.markdown(executor)
            elif self.source.archive_url:
                self.archive(executor)
            else:
                self.crawl(executor)
        if not self.pages:
            raise ValueError(f"{self.name}: no documentation pages produced")
        if not (self.directory / self.source.entry).is_file():
            raise ValueError(f"{self.name}: missing manual entry point {self.source.entry}")
        (self.directory / 'PAGES.tsv').write_text(''.join(f"{path}\t{title}\n" for path, title in sorted(self.pages.items())), encoding='utf-8')
        (self.directory / 'SYMBOLS.tsv').write_text(''.join(f"{name}\t{path}\n" for name, path in sorted(self.symbols.items())), encoding='utf-8')
        (self.directory / 'UNAVAILABLE.tsv').write_text(''.join(
            f"{path}\t{status}\t{urljoin(self.source.url, path)}\n" for path, status in sorted(self.unavailable.items())
        ), encoding='utf-8')
        LOG.info('%s: finished %s pages, %s API symbols; %s cached, %s downloaded',
                 self.name, len(self.pages), len(self.symbols), self.downloads.hits, self.downloads.fetched)
        result :dict[str, object] = {**asdict(self.source), 'pages': len(self.pages), 'symbols': len(self.symbols), 'downloads': [
            {'url': url, 'sha256': digest, 'bytes': size} for url, (digest, size) in sorted(self.downloads.records.items())
        ], 'cache_hits': self.downloads.hits, 'fetched': self.downloads.fetched, 'unavailable_pages': self.unavailable}
        if self.unavailable:
            result['note'] = f"{self.source.note} {len(self.unavailable)} upstream pages unavailable; see UNAVAILABLE.tsv.".strip()
        else:
            if prepared.exists():
                shutil.rmtree(prepared)
            shutil.copytree(self.directory, prepared / 'pages')
            (prepared / 'manual.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        return result


def text_manual(name :str, source :TextSource, output :Path, downloads :Downloads) -> dict[str, object]:
    data = downloads.get(source.url)
    text = (gzip.decompress(data) if data.startswith(b'\x1f\x8b') else data).decode(source.encoding)
    match = re.search(source.version_pattern, text)
    if match is None or match[1] != source.documentation_version:
        raise ValueError(f"{name}: expected documentation {source.documentation_version}; version check failed")
    entry = PurePosixPath(source.entry)
    if entry.is_absolute() or '..' in entry.parts or entry.suffix != '.txt':
        raise ValueError(f"{name}: expected a relative .txt manual entry point")
    directory = output / name
    (directory / entry).parent.mkdir(parents=True, exist_ok=True)
    (directory / entry).write_text(text, encoding='utf-8')
    (directory / 'PAGES.tsv').write_text(
        f"{entry}\t{next(line.strip() for line in text.splitlines() if line.strip())}\n", encoding='utf-8',
    )
    (directory / 'NOTICE.txt').write_text(
        f"Upstream: {source.url}\nSource encoding: {source.encoding}\nSaved encoding: UTF-8\n\n"
        f"The complete upstream text, including its copyright and license notices, is retained in {entry}.\n", encoding='utf-8',
    )
    LOG.info('%s: saved UTF-8 text manual; %s cached, %s downloaded', name, downloads.hits, downloads.fetched)
    return {
        **asdict(source),
        'package_version': (subprocess.run(['bash', '-c', 'printf %s "$BASH_VERSION"'],
                                          capture_output=True, encoding='utf-8', check=True).stdout.partition('(')[0]
                            if name == 'bash' else source.package_version),
        'pages': 1, 'symbols': 0, 'cache_hits': downloads.hits, 'fetched': downloads.fetched,
        'downloads': [{'url': source.url, 'sha256': sha256(data).hexdigest(), 'bytes': len(data)}],
    }


def python_manual(version :str, output :Path, downloads :Downloads) -> dict[str, object]:
    if not re.fullmatch(r'3\.13\.\d+', version):
        raise ValueError('Specify a complete Python 3.13 patch version, for example --python-version 3.13.18')
    url = f"https://www.python.org/ftp/python/doc/{version}/python-{version}-docs-text.zip"
    LOG.info('python: downloading %s text manual', version)
    directory = output / 'python'
    directory.mkdir()
    pages :dict[str, str] = {}
    data = downloads.get(url)
    with ZipFile(BytesIO(data)) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError(f"Unsafe Python archive path: {entry.filename}")
            if not entry.is_dir() and path.suffix == '.txt' and len(path.parts) > 1:
                relative = PurePosixPath(*path.parts[1:])
                content = archive.read(entry).decode('utf-8')
                destination = directory / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(content, encoding='utf-8')
                pages[relative.as_posix()] = next((line for line in content.splitlines() if line.strip()), relative.stem)
    if 'library/json.txt' not in pages or 'contents.txt' not in pages:
        raise ValueError('Python documentation archive is missing expected manual pages')
    (directory / 'PAGES.tsv').write_text(''.join(f"{path}\t{title}\n" for path, title in sorted(pages.items())), encoding='utf-8')
    LOG.info('python: finished %s pages; %s cached, %s downloaded', len(pages), downloads.hits, downloads.fetched)
    return {'package_version': version, 'documentation_version': version, 'url': url, 'pages': len(pages), 'note': '',
            'description': 'Python language, standard library, tutorial, and C API.', 'entry': 'contents.txt',
            'cache_hits': downloads.hits, 'fetched': downloads.fetched,
            'downloads': [{'url': url, 'sha256': sha256(data).hexdigest(), 'bytes': len(data)}]}


class Options(Namespace):
    requirements :Path
    sources :Path
    output :Path
    cache :Path
    python_version :str
    workers :int
    max_pages :int
    packages :list[str]|None
    refresh :bool


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--requirements', type=Path, default=Path(__file__).with_name('requirements.txt'))
    parser.add_argument('--sources', type=Path, default=Path(__file__).with_name('docs-sources.json'))
    parser.add_argument('--output', type=Path, required=True, help='Empty destination directory; /opt/docs in the image')
    parser.add_argument('--cache', type=Path, default=Path.home() / '.cache' / 'sand-agent-docs' / '1',
                        help='Persistent download cache; default: ~/.cache/sand-agent-docs/1')
    parser.add_argument('--python-version', default=platform.python_version(), help='Full Python 3.13 version; defaults to this interpreter')
    parser.add_argument('--workers', type=int, default=4, help='Parallel requests and conversions per package')
    parser.add_argument('--max-pages', type=int, default=20000, help='Fail if a package exceeds this page count')
    parser.add_argument('--packages', nargs='+', help='Only the named manuals; default: Python, all requirements, and text manuals')
    parser.add_argument('--refresh', action='store_true', help='Refresh cached responses; otherwise cached downloads are reused')
    args = parser.parse_args(namespace=Options())
    if not 1 <= args.workers <= 16 or args.max_pages < 1:
        parser.error('--workers must be between 1 and 16, and --max-pages must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('--output must be an empty directory')
    requirements :dict[str, str] = {}
    for line in args.requirements.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r'([\w.-]+)\s*==\s*([\w.+-]+)', line)
        if match is None or match[1].lower() in requirements:
            parser.error(f"Expected one unique, exactly pinned requirement per line: {line}")
        requirements[match[1].lower()] = match[2]
    sources :dict[str, Source] = {name: (TextSource if definition.get('format') == 'text' else Source)(**definition) for name, definition
                                in json.loads(args.sources.read_text(encoding='utf-8')).items()}
    selected = args.packages if args.packages is not None else [
        'python', *requirements, *(name for name, source in sources.items() if isinstance(source, TextSource) and name not in requirements),
    ]
    for name in selected:
        if name != 'python' and (name not in sources or (name not in requirements and not isinstance(sources[name], TextSource))):
            parser.error(f"No requirement or text-manual source for {name}; update {args.sources}")
        if name in requirements and requirements[name] != sources[name].package_version:
            parser.error(f"{name}: requirement changed; review the documentation version and update {args.sources}")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    manuals :dict[str, dict[str, object]] = {}
    for name in selected:
        downloads = Downloads(args.cache / name / (args.python_version if name == 'python' else sources[name].documentation_version), args.refresh)
        if name == 'python':
            manuals[name] = python_manual(args.python_version, args.output, downloads)
        elif isinstance(source := sources[name], TextSource):
            manuals[name] = text_manual(name, source, args.output, downloads)
        else:
            manuals[name] = Manual(name, source, args.output / name, downloads, workers=args.workers, limit=args.max_pages).build()
    (args.output / 'manifest.json').write_text(json.dumps({
        'generated_at': datetime.now(timezone.utc).isoformat(), 'manuals': manuals,
    }, indent=2) + '\n', encoding='utf-8')
    rows = '\n'.join(
        f"| [{name}]({name}/{manual['entry']}) | {manual['description']} | "
        f"{manual['package_version'] or '-'} | {manual['documentation_version']} | {manual['pages']} | {manual['note']} |"
        for name, manual in manuals.items()
    )
    (args.output / 'README.md').write_text(
        '# Offline documentation and manuals\n\n'
        'Use the `bash` tool to search and read these files. No network or documentation service is required.\n\n'
        '1. Choose the relevant manual in the table below and check its installed/documentation versions and notes.\n'
        '2. Use its `PAGES.tsv` (page paths and titles) and, where available, `SYMBOLS.tsv` (API names) to find relevant pages. '
        'Keep searches within that manual under `/opt/docs`.\n'
        "3. Read bounded sections, for example `sed -n '1,160p' FILE`. "
        'A whole manual or a large API page can exceed the tool output limit.\n'
        '4. For installed Python API signatures and docstrings, use `pydoc PACKAGE.OBJECT`, for example `pydoc json.loads`. '
        'For Bash builtin help, use `help BUILTIN`, for example `help read`.\n\n'
        'Documentation can describe optional dependencies that are not installed. Figures retain captions and source URLs; images are omitted.\n\n'
        'Manual links below are relative to /opt/docs.\n\n'
        '| Package/manual | Useful for | Installed version | Documentation version | Pages | Notes |\n'
        '| --- | --- | --- | --- | --- | --- |\n' + rows + '\n\n'
        '```sh\ngrep -n "read_csv" /opt/docs/pandas/SYMBOLS.tsv\n'
        'grep -R -l "read_parquet" /opt/docs/pandas | head\n'
        "sed -n '1,160p' /opt/docs/python/library/json.txt\n"
        'pydoc pandas.read_csv\n'
        'help read\n'
        'grep -n "Here Documents" /opt/docs/bash/bash.txt\n'
        "sed -n '1,100p' /opt/docs/abs-guide/abs-guide.txt\n```\n\n"
        'Source URLs and SHA-256 checksums are in manifest.json. NOTICE.txt preserves upstream site attribution.\n'
        'Broken upstream links have explicit placeholder pages and are listed in each manual\'s UNAVAILABLE.tsv.\n'
        'Installed and documentation versions can differ; check each manual\'s version and notes.\n', encoding='utf-8',
    )
    LOG.info('Finished: %s manuals in %s', len(manuals), args.output)


if __name__ == '__main__':
    main()
