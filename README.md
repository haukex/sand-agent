# AI Agent with Sandbox Support

`sand-agent` provides the [`sandy` CLI](#command-line-interface) and a synchronous
[Python API](#python-api) for OpenAI-compatible Chat Completions servers.
The agent can run Python and Bash in restricted Docker containers and call
functions you provide in your application.

🤖 This repository is largely AI-generated.

## Command-line interface

Run `sandy [options] [prompt]` or `python -m sand_agent [options] [prompt]`
after [installing and configuring the package](#installation-and-configuration).

- **Single turn** — A positional prompt takes precedence and leaves stdin unread.
- **Piped or redirected input** — Omit the prompt to send all of stdin through EOF
  as one turn, preserving whitespace and line breaks. Blank input is rejected.
- **Interactive chat** — Omit the prompt with stdin connected to a terminal.
  Press Ctrl-D or Ctrl-C to exit.

```sh
sandy --tmp-work --ro-data ./inputs 'Summarize the CSV files in /data.'
printf 'Hallo,\ndies ist ein Test.\n' | sandy --plain 'Translate German to English.'
sandy -v 'Explain the calculation in /work/analysis.py.' > answer.txt
```

| Option | Effect |
| --- | --- |
| `-h`, `--help` | Show usage and the resolved default configuration path. |
| `--config FILE` | Load a different JSON5 configuration file. |
| `--workdir DIR` | Mount an existing directory at `/work` in place of `sandbox.workdir` (default `~/llm-work`). |
| `--new-work` | Create an empty workspace, keep it and print its path to stderr on exit. |
| `--tmp-work` | Create an empty workspace and delete it with its contents on exit. |
| `--ro-data DIR` | Mount an existing directory read-only at `/data`, overriding `sandbox.ro_data`. |
| `--reasoning LEVEL` | Override `llm.reasoning_effort` for every request. Choose `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` if supported. |
| `--plain SYSTEM_PROMPT` | Use a nonempty replacement prompt. Load the model settings but skip default tools, workspace instructions and sandbox checks. No Docker or workspace required. |
| `--questions` | Let the model ask for clarification with `ask_user(question)`. Requires terminal stdin. |
| `-v`, `--verbose` | Show startup diagnostics and [stream the transcript](#streaming-and-events) to stderr. |
| `--json` | Request any JSON object or array as the final answer on each turn. |
| `--schema FILE` | Request a specific [JSON Schema](#structured-output) on each turn. Implies `--json` and takes precedence over it. |

Choose at most one of `--workdir`, `--new-work` and `--tmp-work`. With default
tools enabled, `sandy` [checks the sandbox](#docker-requirements) once at startup.
A failed check prints an error and exits with status 1 before contacting the model.

`--questions` is off by default. It works in single-turn and interactive use,
including with `--plain` and structured output. Questions and the `Answer:` prompt
go to stderr. Press Enter to return your free-form answer verbatim and continue
the turn. Ctrl-D or Ctrl-C exits. Before each `You:` or `Answer:` prompt, `sandy`
discards pending input, including keys typed while the model was working.

All input modes support tools, `--plain`, `--verbose`, `--json` and `--schema`.
The final answer goes to stdout. In verbose mode, `sandy` skips the duplicate
answer when stdout and stderr share a terminal. Redirected stdout always gets
the full answer without color codes.

The companion command `count-tokens [--config FILE] [files ...]` sends the combined
UTF-8 input to the configured server's `/tokenize` endpoint and prints the total.
Use `-` or omit the files to read stdin.

## Python API

```python
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from pydantic import BaseModel, ConfigDict

from sand_agent import Agent, AgentConfig, FunctionTool, ToolError
from sand_agent.console import ConsoleRenderer, colored


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    item_id :str


def search(args :SearchArgs) -> str|ToolError:
    if args.item_id == 'ABC':
        return 'Item ABC is available.'
    return ToolError(error='Unknown item ID')


SYS_PROMPT = 'Use the search tool to answer inventory questions.'
DUMMY_SEARCH_TOOL = FunctionTool(
    name='search',
    description='Look up an inventory item by ID.',
    arguments=SearchArgs,
    handler=search,
)


def main():
    conf = AgentConfig.model_validate({
        **AgentConfig.from_file().model_dump(),
        'no_default_tools': True,
        'system_prompt': SYS_PROMPT,
    })
    with Agent(conf, tools=[DUMMY_SEARCH_TOOL]) as agent, agent.new_chat() as chat:
        session = PromptSession(ANSI(
            colored('You: ', 'light_blue', attrs=['bold'])))
        try:
            while True:
                prompt = session.prompt()
                if not prompt.strip():
                    continue
                with ConsoleRenderer() as renderer:
                    answer = chat.run(prompt, on_message=renderer.callback)
                renderer.print_answer(answer, refusal=chat.last_refusal)
        except (EOFError, KeyboardInterrupt):
            print()


if __name__ == '__main__':
    main()
```

This example uses the `cli` extra, the [default configuration file](#configuration-files)
and a model with function calling. The dummy search runs in Python on the host,
so you can try “Is item ABC available?” without Docker.

| API | Purpose |
| --- | --- |
| `AgentConfig` | Load settings with `from_file()` or construct them directly. `LLMConfig` controls model requests and `SandboxConfig` controls Docker execution. |
| `Agent` | Share a client, workspace and tools. Use `ask(prompt)` for a fresh single turn, `new_chat()` for a conversation or `dispatch(call)` to invoke a tool directly. |
| `ChatSession` | Call `run(prompt)` for each turn, inspect [history](#history-and-cleanup) with `messages` and `last_refusal`, or clear it with `reset()`. |
| `FunctionTool`, `ToolError` | Register a synchronous [application tool](#application-tools) and report recoverable errors to the model. |
| `SandboxRunner`, `SandboxResult` | Call `run_py(code)` or `run_bash(code, stdin='')` directly and inspect [output, exit status and resource limits](#running-code-and-reading-results). |
| `MessageCallback`, `MessageEvent` | Observe a turn with `on_message`. `MessageCategory`, `MessageKind` and `MessagePhase` describe [event fields](#streaming-and-events). |
| `sand_agent.console.ConsoleRenderer` | Display a turn like `sandy -v` using the optional `cli` extra. |
| `AgentError` | Catch incomplete or invalid model responses and exhausted [turn budgets](#model-and-turn-limits). |

`ask()` and `run()` return a string or a [validated Pydantic instance](#structured-output).
Neither writes to stdout or stderr. Use context managers or call `close()` on chats
and agents to release their resources.

## Installation and configuration

Use Python 3.14+ on Linux or WSL with an OpenAI-compatible Chat Completions
server. Tools require function calling support. With Git installed, run the
following commands in a virtual environment to install the library and CLI,
replacing the version number with the version you would like to install.
For the core library alone, omit `[cli]` from the command.

```sh
python -m pip install "sand-agent[cli]@git+https://github.com/haukex/sand-agent.git@v0.2.1"
curl -LSsf -o config.json5 https://raw.githubusercontent.com/haukex/sand-agent/v0.2.1/config.example.json5
```

Edit `config.json5` to set `llm.base_url`, `llm.model` and your API key. Check
the workspace, image and runtime before using the default tools. With
[Docker ready](#docker-requirements), try the defaults.

```sh
mkdir -p ~/llm-work
docker pull python:3.14-trixie
python -m sand_agent --config config.json5 'List the files in /work.'
```

### Configuration files

`AgentConfig.from_file()`, `sandy` and `count-tokens` share the path returned by
`AgentConfig.default_path()`. Both commands show it in `--help`.

| Platform | Default file |
| --- | --- |
| Linux or WSL | `$XDG_CONFIG_HOME/sand-agent/sandy.config.json5` or, if unset, `~/.config/sand-agent/sandy.config.json5` |
| Windows | `%LOCALAPPDATA%\sand-agent\sandy.config.json5` |

Save your configuration there to omit the path, or select a file with
`AgentConfig.from_file('config.json5')` or `--config config.json5`.
Paths expand `~`. Relative mount paths in a file resolve against its directory.
CLI paths resolve against the current directory, as do relative paths passed
directly to `SandboxConfig` at execution time.

[config.example.json5](config.example.json5) lists every option and its default.
UTF-8 JSON5 supports comments and trailing commas. The loader and Pydantic reject
duplicate keys, unknown options, invalid types and out-of-range limits.
Configuration representations mask API keys. Set `llm.api_key_env` to an environment
variable name to read the key from there instead of `llm.api_key`. A missing
variable fails agent construction.

### Model and turn limits

| Setting | Scope | Default |
| --- | --- | --- |
| `llm.reasoning_effort` | Reasoning level, overridden by `--reasoning` | `null` |
| `llm.max_tokens` | Positive integer limiting generated tokens per request | `null` |
| `llm.reasoning_budget` | Nonnegative integer limiting reasoning tokens on supporting backends | `null` |
| `max_steps` | Model requests per user turn, including the final response and any formatting request | `12` |
| `max_tool_calls` | Calls to all tools per turn, including invalid calls | `12` |

For example, use `LLMConfig(reasoning_effort='high', max_tokens=8192, reasoning_budget=4096)`.
The three model settings apply independently to every request, including tool
follow-ups and formatting, with or without streaming. `null` (`None` in Python)
omits a parameter and leaves the server default in effect. The agent sends
`'none'` and a zero budget explicitly. Support, interpretation and interactions
depend on the model and server.

The agent sends the reasoning budget via `extra_body` as `reasoning_budget_tokens`
with a `reasoning_budget_message` asking the model to finish reasoning and answer.
Hitting the generation limit raises `AgentError`. The agent rejects an entire batch
that would exceed `max_tool_calls` before running any call in it.

## Conversations and tools

### History and cleanup

Each `agent.new_chat()` starts an independent history. Override the configured
prompt for one chat with `system_prompt='...'`. Calls on the same chat must never
overlap. Chats on one agent share the workspace and tool handlers, so use separate
agents with distinct workspaces when files must stay isolated.

```python
from sand_agent import Agent, AgentConfig

with Agent(AgentConfig.from_file('config.json5')) as agent, agent.new_chat() as chat:
    print(chat.run('Write the first ten Fibonacci numbers to /work/fib.txt.'))
    print(chat.run('Read that file and calculate their sum.'))
    history = chat.messages
    chat.reset()
    print(agent.ask('What is 2 + 2?'))
```

`chat.messages` is an independent snapshot. Following the [OpenAI function
calling flow](https://developers.openai.com/api/docs/guides/function-calling),
the agent records assistant tool calls before their results. It retains response
text and backend metadata such as `reasoning_content` and tool-call thought
signatures for subsequent requests, regardless of streaming or callbacks. It
omits SDK parsing fields, parsed instances and streaming call indices.

`chat.last_refusal` holds the last successful turn's refusal or `None` after an
ordinary answer or `reset()`. Reset preserves the system prompt and workspace
instructions. Failed turns leave history and `last_refusal` unchanged. Neither
failure nor reset rolls back completed tool effects, including writes to `/work`
and `/tmp`.

Each chat creates a host `TemporaryDirectory` on first use of `/tmp`. `chat.tmpdir` exposes
its path. Closing or discarding the chat removes it, and `agent.ask()` cleans up
after its single turn. Closing the agent closes all live chats and its own OpenAI
client. If you inject an `OpenAI` client via `client=`, you retain ownership.

### Workspace instructions

With default tools enabled, each new chat reads a non-blank UTF-8 `AGENTS.md`
from the workspace root only. It must be a regular file. Symlinks are rejected.
An injected `SandboxRunner` (`sandbox=`) supplies the workspace when present.

The agent inserts the instructions before the task as a separate user message
headed `Workspace instructions for /work` and wrapped in `<INSTRUCTIONS>` tags.
They apply to `/work` throughout the chat, including after `reset()`. Start a new
chat to load edits.

`agent.new_chat(workspace_instructions='...')` skips file discovery and uses
the same wrapper, even with default tools disabled. Pass `''` to suppress
instructions or `None` (the default) for automatic loading when enabled.

### Application tools

**Application handlers run in the host process with your application's permissions.**
They must enforce their own resource limits. Sandbox limits apply to execution
through `SandboxRunner`. The [turn budgets](#model-and-turn-limits) cover all tools.

Pass `tools=[...]` to `Agent` to add functions alongside Python and Bash.
Set `no_default_tools=True` in `AgentConfig` (or `true` in JSON5) to keep only
your tools and skip automatic workspace instructions and the CLI sandbox check.
The default is `False`. This setting leaves the system prompt intact, so replace
the sandbox-specific default for custom tools or tool-free chats. If no tools
are registered, unexpected tool calls raise `AgentError` before execution.

- **Registration.** Each `FunctionTool` takes a name, description, Pydantic
  argument class and synchronous handler. Names allow 1–64 ASCII letters,
  digits, underscores or dashes. Duplicate names raise `ValueError` at agent
  construction. You can reuse `python` or `bash` only when defaults are disabled.
  `agent.tools` returns a tuple in registration order. Changing the original
  collection leaves the registry intact.
- **Arguments.** `tool.schema()` describes the function. `tool.invoke(arguments)`
  validates JSON according to the supplied model and passes an instance to the
  handler. Use `ConfigDict(extra='forbid', strict=True)` to reject extra fields
  and type coercion.
- **Results.** `agent.dispatch(call)` invokes the named tool and returns its
  string or Pydantic result. The agent sends strings verbatim and serializes
  models as JSON. Return `ToolError(error='...')` for recoverable problems.
  Dispatch also returns `ToolError` before execution for unknown tools, invalid
  arguments or invalid sandbox code or stdin. Uncaught handler exceptions
  propagate to the caller.

## Structured output

For `sandy --schema FILE`, supply a UTF-8 file containing the JSON Schema object
itself, for example `{"type":"object","properties":{"total":{"type":"number"}},"required":["total"]}`.
`--json` uses `{"type":["object","array"]}` with unrestricted properties and items.

The CLI sends `response_format` as
`{"type":"json_schema","json_schema":{"name":"response","schema":...}}`.
It leaves `strict` unset to allow open schemas and backend-specific features.
[Schema support and enforcement](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat)
depend on the model and server.

In Python, choose `response_format` on each `chat.run()` or `agent.ask()` call.
Pass a Pydantic model class to get a validated instance with its type inferred.
Omit the format or pass an SDK `ResponseFormat` dictionary (`text`, `json_object`
or `json_schema`) to get a string. Use `json.loads()` to parse JSON text.

```python
from pydantic import BaseModel

class Total(BaseModel):
    total :float

result = chat.run('Add 12.50 and 3.75.', response_format=Total)
print(result.total)
text = chat.run('Explain the calculation.')
json_text = agent.ask('Return a JSON object.', response_format={'type': 'json_object'})
```

### How the agent formats a turn

- **Text** uses the ordinary tool loop with no extra formatting request.
- **JSON or Pydantic without tools** sends the format on the first and only
  request, with no schema hint.
- **JSON or Pydantic with any tools**, including custom tools alone, first
  completes the task without a response-format constraint. A specific schema
  goes into the prompt so the model can gather the right information. Generic
  JSON needs no hint. If the model refuses during generation, the agent skips
  formatting. Otherwise, one additional request formats the draft with tools
  disabled. This accommodates backends such as llama.cpp's Gemma 4 parser,
  where schemas take precedence over tool generation. The request counts
  toward `max_steps`. History retains the hint, draft and formatting instruction
  when used.

These rules apply with and without streaming. Pydantic calls use SDK parsing
helpers and strict function schemas for every registered tool. The SDK makes
even fields with defaults required, so Bash calls must include `stdin` (`""`
for no input). Other formats use non-strict tool schemas and retain defaults
such as optional Bash stdin. The server must support the resulting schemas.

For Pydantic output, refusals and missing parsed results raise `AgentError`.
SDK parsing and validation exceptions propagate. Strict argument parsing may
fail before dispatch can return a `ToolError`. Text and dictionary formats
return refusals as text.

## Streaming and events

`sandy -v` lists available tools at startup and, when sandboxing is enabled,
the image and host paths for `/work`, `/tmp` and optional read-only `/data`.
The stderr transcript includes injected prompts, available reasoning, assistant
text accompanying calls, full tool names and arguments (including code and Bash
stdin), results, drafts and final answers. Partial output can remain visible
after interruption or failed validation.

`ConsoleRenderer()` streams this transcript by default. Its context manager
ends any partial line on exit. Call `print_answer()` after success for the CLI's
stdout behavior. With `verbose=False`, `renderer.callback` is `None`. Use the
renderer or your own callback in place of the removed `print_intermediate` option.

```python
from sand_agent import MessageEvent

events :list[MessageEvent] = []
answer = chat.run('Calculate a total.', on_message=events.append)
for event in events:
    print(event.category, event.kind, event.response_index, event.phase, event.text)
```

Callbacks apply to one `run()` or `ask()` invocation. They run synchronously in
order on the calling thread. By default (`stream=None`), a callback enables
streaming. Set `stream=False` to receive completed messages and tool events only,
or `stream=True` to stream even without a callback. Return types and history
semantics stay the same.

| `MessageEvent` field | Meaning |
| --- | --- |
| `category` | `prompt`, `reasoning`, `assistant`, `refusal`, `tool_call` or `tool_result` |
| `kind` | `delta` for streamed text, `complete` for full text, prompts, calls and results |
| `text` | Exact text without headings or ANSI codes, raw JSON arguments for calls or the exact tool result sent to the model |
| `response_index` | Zero-based response number within this turn. Injected prompts refer to the upcoming response. |
| `phase` | `generation` or `formatting`, including the prompt before final formatting |
| `tool_name`, `call_id` | Identity on calls and results, otherwise `None` |
| `is_default_tool` | True only for built-in Python and Bash calls and results, even if a custom tool uses the same name |
| `result` | Independent snapshot of a Pydantic tool result, otherwise `None`. String results appear in `text`. |

Prompt events report schema hints and formatting instructions. After assembling
and checking a batch, the agent emits each complete call before dispatch and
its result after execution. `ToolError` and sandbox exit flags remain structured.
`event.model_dump_json()` preserves these fields. Event fields are frozen, but
editing a nested snapshot leaves the original result and history untouched.

### Rendering a stream

Group deltas by response and category, keeping reasoning separate and combining
assistant and refusal text. Use response boundaries and category changes for
headings. A `complete` event supplies authoritative text and category. Reconcile
it with what you displayed to avoid duplication. Completed reasoning appears
when available. A completed message can precede more calls, formatting or a
validation error. The turn succeeds only when `run()` or `ask()` returns.

The console compares accumulated text exactly with the SDK's completed message,
normally assembled from that same stream. A mismatch prints `CORRECTION` and
the completed text on stderr. If no text deltas arrived, it prints the completed
text directly.

Streaming uses `delta.content`, `delta.refusal` and optional `delta.reasoning_content`,
including with Gemma 4 26B-A4B on llama.cpp behind LiteLLM. If a server returns
ordinary JSON, the agent parses the same HTTP response without retrying.
Servers that reject streaming requests raise their API error.

For a web backend, run synchronous turns in a worker and forward events through
an application-managed queue. Raising from a callback aborts the turn, closes
active streams and propagates the exception. Cancelling a blocked request or
tool handler requires separate coordination.

## Sandbox

### Docker requirements

Run as a non-root Linux or WSL user with access to a reachable Docker daemon.
The image must already be installed, contain Python and Bash, and declare no
`VOLUME` paths. The runner never pulls images. It checks daemon support for
memory, swap, PID and CPU limits and verifies that Docker applied them before
starting code. The CLI startup check mounts the selected directories and runs
Python through Bash in the configured image.

Each `python(code)` or `bash(code, stdin='')` call runs in a fresh container
in `/work`. Containers are removed after success or failure. Interpreter and
shell state end with the call. Both tools share limits and these host mounts.

| Container path | Access | Lifetime |
| --- | --- | --- |
| `/work` | Read/write. The directory must exist and be writable by your UID/GID inside the container. | Across calls and turns. Reuse the same directory to keep files across runs. |
| `/tmp` | Read/write. Private to one chat. | Until [chat cleanup](#history-and-cleanup), including CLI exit |
| `/data` | Read-only. Set `sandbox.ro_data` or `--ro-data DIR` to an existing directory. | Omitted by default (`null`) |

Both `--new-work` and `--tmp-work` create workspaces in the system temporary
directory even if the configured workspace is missing. Their exit behavior
also applies on errors, Ctrl-C and Ctrl-D. Forced termination such as `SIGKILL`
can prevent cleanup.

With a remote daemon, all bind paths, including host temporary directories,
must refer to the same directories on the daemon host. Direct `SandboxRunner`
and `Agent.dispatch()` calls use fresh temporary storage per sandbox call
unless you pass `tmpdir=Path(...)` and manage its lifetime yourself.

### Running code and reading results

Python runs with `python -B -u -c`. Use `print()` for output. Bash runs with
`bash -c` and can list files (`ls`), read them (`cat`) or run saved scripts
(`bash scriptname.sh`). The tool description recommends `set -euo pipefail`
for substantial scripts. The script must enable these options itself.

For literal file contents, pass `code: 'cat >x.txt'` and the contents in `stdin`.
Bash receives UTF-8 bytes with no added newline, then EOF. Empty or omitted
input gives immediate EOF. For compatibility, Bash accepts exactly
`{"command":"..."}` as `{"code":"..."}`. This alias permits no other fields,
including `stdin`, and is omitted from the tool schema and description.

`sandbox.code_limit`, `sandbox.stdin_limit` and `sandbox.output_limit` count UTF-8
bytes independently (defaults 50,000, 65,536 and 65,536). `SandboxRunner.run_py()`
and `run_bash()` return a Pydantic `SandboxResult`. Inspect `result.output`,
`result.exit_code` and the flags `timed_out`, `output_limit_exceeded` and
`oom_killed`. Uncaught Python exceptions
inside the container appear in `output` with a nonzero exit code. Docker and
transport failures raise exceptions.

`result.output` combines stdout and stderr under one output limit. The runner
attaches directly before execution, independently of Docker log rotation.
A background reader drains output during Docker status requests and closes
the stream on overflow.

### Security and data exposure

**Only mount files the agent may read, and only put files it may change or
delete in `/work`.** Read-only `/data` prevents writes through that mount.
The agent sends tool results to the configured LLM endpoint. Anyone who can
read verbose output may also see reasoning, code and results.

The sandbox limits access to host files and blocks direct external networking.
Containers have a read-only root filesystem, all capabilities dropped, privilege
escalation disabled and bounded resources and logs. Workspace and temporary
storage have no disk quotas, so code can exhaust host disk space. `/tmp` is now
a host bind mount, replacing the former size-limited, non-executable tmpfs.

Standard Docker containers share the host Linux kernel. Kernel or runtime
vulnerabilities may allow escape. Where available, configure
[gVisor's `runsc`](https://gvisor.dev/docs/user_guide/quick_start/docker/) in
Docker and set `sandbox.runtime` to `'runsc'`. Its userspace kernel reduces
host kernel exposure. It still relies on host security and resource controls.
Escape risks and hardware side channels remain. See the [gVisor security
model](https://gvisor.dev/docs/architecture_guide/security/).
[Docker Desktop with WSL](https://github.com/diogovalada/gvisor-docker-desktop-windows)
lacks native `runsc` support.

Third-party code may be deliberately hostile. For benign tasks with trusted
inputs, the project assumes model-generated code is less likely to be
intentionally malicious. This provides no security guarantee. The sandbox
treats both as untrusted. The default prompt assumes trusted workspace content.
Unexpected instructions in files can still misdirect the model and cause
unwanted changes in `/work`.

## Scientific image and offline manuals

Run `make sandbox-image` from the repository root and set `sandbox.image` to
`'sand-agent-box:latest'` for a `python:3.14-trixie` image with
[scientific and data-analysis packages](sandbox/requirements.txt) and searchable UTF-8 text and Markdown
manuals. Matplotlib uses a headless backend and caches under `/tmp` so plots
work with a read-only root filesystem.

### Finding documentation in the container

The default and example system prompts require the agent to read the index
first and follow its instructions. Add the same guidance to customized prompts.
Use each manual's `PAGES.tsv` and, where available, `SYMBOLS.tsv` to locate pages.
Read bounded sections to stay within the default 64 KiB output limit.

```sh
cat /opt/docs/README.md
grep -n 'read_csv' /opt/docs/pandas/SYMBOLS.tsv
sed -n '1,160p' /opt/docs/python/library/json.txt
```

The index also explains search, bounded reads, `help` for Bash builtins and
`pydoc PACKAGE.OBJECT` for installed Python docstrings. The prompts fall back
to `pydoc` for Python API help when the index is missing. Manuals may describe
optional features whose dependencies are absent.

The index records the installed Bash version. Both shell manuals retain their
complete upstream text and license notices.

| Manual | Path and conversion |
| --- | --- |
| GNU Bash 5.3 reference | `/opt/docs/bash/bash.txt`, decoded as UTF-8 |
| Advanced Bash-Scripting Guide (last updated March 2014) | `/opt/docs/abs-guide/abs-guide.txt`, decompressed and converted from Latin-1 to UTF-8 |

### Builds and caching

[sandbox/build_image.py](sandbox/build_image.py) needs Python 3.11+ on the
Linux or WSL host. It builds a documentation tools image from the sandbox files
and [pyproject.toml](pyproject.toml), which defines the `docs` extra. A temporary
container generates missing manuals with the host cache mounted read/write under
your UID/GID. Successful downloads survive interrupted builds.

The portable host cache at `~/.cache/sand-agent-docs` holds downloads, converted
manuals and completed bundles. It survives Docker cache pruning and can be copied
between machines. Override its location with `DOCS_CACHE_DIR`. The default
namespace is `1`.

| Command | Documentation behavior |
| --- | --- |
| `make sandbox-image` | Reuse completed bundles and Docker layers for unchanged inputs. |
| `make sandbox-image DOCS_BUILD_FLAGS=--refresh` | Fetch a fresh snapshot. |
| `make sandbox-image DOCS_CACHE_VERSION=2` | Use a new namespace to retain the old snapshot. |
| `make sandbox-image DOCS_BUILD_FLAGS=--offline` | Require a completed bundle and skip documentation downloads. Docker may still fetch missing image or build dependencies. |

Bundle keys include the generator, requirements, source configuration, Python,
Bash and Pandoc versions, and converter dependencies. A separate small build
context supplies finished manuals to the final image. Raw downloads, Pandoc
and Beautiful Soup stay outside it.

### Maintaining the manuals

Review [sandbox/docs-sources.json](sandbox/docs-sources.json) when changing
`sandbox/requirements.txt`. It records reviewed package and documentation
versions, URLs, scope and source encodings. The fetcher rejects unknown packages,
changed pins and unexpected documentation versions. The index and `manifest.json`
record that SciPy and openpyxl manuals lag their package pins. The manifest
includes source URLs and SHA-256 checksums.

Conversion removes navigation, preserves code and mathematical notation, and
keeps figure descriptions and upstream URLs. Broken links returning HTTP 404
or 410 get placeholder pages and `UNAVAILABLE.tsv` entries. The index reports
these gaps. Failed manual entry points, unexpected formats and other persistent
HTTP errors fail the build.

To inspect manuals locally without the tools container, install Pandoc and
the `docs` extra. Use a fresh output directory and keep it and the reusable
download cache outside `sandbox/`.

```sh
python -m pip install -e '.[docs]'
python sandbox/fetch_docs.py --python-version 3.14.10 --output /tmp/sand-agent-docs
```

Limit the selection with `--packages python pint pydantic` or `--packages bash abs-guide`.
Add `--refresh` to refresh the selected downloads.

## Development

Run the following commands from the repository root as a non-root Linux or WSL
user with Docker access. The tests need the sandbox image but no LLM server.
`make installdeps` includes the documentation dependency. The standard lint
and type checks cover all sandbox scripts.

```sh
make installdeps
docker pull python:3.14-trixie
make test PYTHON3BIN=.venv3.14/bin/python
```

`make test` runs all checks. `make unittest` runs just the tests and `make coverage`
adds coverage reporting. All three include mocked unit tests and [Docker
integration tests](tests/test_docker.py). The latter exercise TCP/UDP and
host-file isolation, read-only filesystems and `/data`, user identity,
capabilities, memory, output, process and file descriptor limits, and chat
temporary storage persistence, isolation and cleanup. Timeout tests use a
mocked clock.

`make unittest-core` runs all library tests, including Docker integration,
without the `cli` extra. You can check a core-only installation in a separate environment.

```sh
python -m venv .venv-core
.venv-core/bin/python -m pip install .
.venv-core/bin/python dev/patch_lib.py  # Docker SDK fix for strict encoding warnings.
make unittest-core PYTHON3BIN=.venv-core/bin/python
```

<!-- spell: ignore LOCALAPPDATA Matplotlib Pandoc docstrings installdeps openpyxl pydoc pyproject scriptname userspace -->
