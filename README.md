AI Agent with Sandbox Support
=============================

A synchronous tool-calling agent for an OpenAI-compatible Chat Completions server.
The default Python and Bash tools run code in a new restricted Docker container
for each call. Files in the configured workspace persist, and files in `/tmp`
persist for the chat session; interpreter and shell state do not. Application
function tools run as synchronous Python callbacks.

🤖 This repository is largely AI-generated.

Requires Python 3.14+, Linux or WSL, and an LLM server. Tools require a model/server
with function calling support. The default sandbox tools also require a reachable
Docker daemon. Run the harness as a non-root user with Docker access when using
the default tools. The workspace must exist and be writable by that user's UID/GID
inside the container. With a remote daemon, all bind-mount paths, including the host
temporary directory, must refer to the same directories on the daemon's host. The
daemon must support memory, swap, PID, and CPU limits; the runner rejects unsupported
daemons and discarded resource limits before starting code.

```sh
python -m pip install -e '.[cli]'
cp config.example.json5 config.json5
mkdir -p ~/llm-work
docker pull python:3.14-trixie
python -m sand_agent --config config.json5 'List the files in /work.'
```

Python applications can install the core library with `python -m pip install -e .`.
The `cli` extra supplies terminal input and coloring. Importing `sand_agent`
does not import those terminal packages.

`AgentConfig.from_file()` loads the same default configuration file as `sandy`
and `count-tokens`. Use `AgentConfig.default_path()` to get its location.

- Linux/WSL: `~/.config/sand-agent/sandy.config.json5`, or
  `$XDG_CONFIG_HOME/sand-agent/sandy.config.json5` when `XDG_CONFIG_HOME` is set.
- Windows: `%LOCALAPPDATA%\sand-agent\sandy.config.json5`.

Use `AgentConfig.from_file(path)` or `--config FILE` to select another file.
The examples use `--config config.json5` to load `config.json5` from the current
directory. `--help` shows the resolved default path.

Edit `config.json5` to set the server URL, model, API key, workspace, image, and
runtime. The image must contain Python and Bash; the runner only uses images already
installed in Docker. Set `llm.api_key_env` to an environment variable name to read a
key from that variable instead of `llm.api_key`. A missing variable fails at agent
construction.

For a sandbox with scientific/data-analysis packages and offline Python, package,
and Bash manuals, build the bundled image:

```sh
make sandbox-image
```

Then set `sandbox.image` to `'sand-agent-box:latest'` in your configuration file.
The image is based on `python:3.14-trixie`; its dependencies are listed in
`sandbox/requirements.txt`. Matplotlib uses a headless backend and stores its
cache under `/tmp` so plotting works with the sandbox's read-only root filesystem.

The build installs searchable UTF-8 text and Markdown manuals under `/opt/docs`.
Start with `/opt/docs/README.md`, then use each manual's `PAGES.tsv` and, where
available, `SYMBOLS.tsv` to find relevant pages. For example:

```sh
cat /opt/docs/README.md
grep -n 'read_csv' /opt/docs/pandas/SYMBOLS.tsv
sed -n '1,160p' /opt/docs/python/library/json.txt
```

Use bounded reads for large pages: tool output defaults to a 64 KiB limit.
The default/example system prompts require reading this index first and following
its lookup instructions; existing customized prompts can add the same instruction.
The index explains searching, bounded reads, `pydoc` for Python APIs, and `help`
for Bash builtins. If the index is unavailable, the prompts fall back to `pydoc`
for Python API help. Documentation may cover optional features
whose dependencies are not installed. API docstrings remain available through
`pydoc PACKAGE.OBJECT` for help matching the installed package exactly.

The collection also includes the GNU Bash reference manual at
`/opt/docs/bash/bash.txt` and the Advanced Bash-Scripting Guide at
`/opt/docs/abs-guide/abs-guide.txt`. These use upstream text downloads, retaining
their complete contents and license notices. The Bash text is decoded as UTF-8;
the compressed ABS Guide is decompressed and converted from Latin-1 to UTF-8.
The index records the installed Bash version and notes that the GNU manual
covers Bash 5.3 while the ABS Guide was last updated in March 2014.

The documentation cache lives on the host at `~/.cache/sand-agent-docs`, including
downloads, converted package manuals, and completed manual bundles. It survives
Docker build-cache pruning and can be copied to another machine. Override the
location with `DOCS_CACHE_DIR`. Namespace `1` is used by default.

The build first prepares a documentation-tools image, then generates any missing
manual bundle in a temporary container with the host cache mounted read/write.
This preserves successful downloads even if generation is interrupted. Container
files are written with your UID/GID. Completed bundles are keyed by the generator,
requirements, source configuration, Python/Bash/Pandoc versions, and converter
dependencies. The final image consumes the finished manuals as a separate, small
build context; raw downloads, Pandoc, and Beautiful Soup stay outside that image.
Unchanged builds reuse the completed host bundle and Docker layers.

To deliberately fetch a fresh documentation snapshot, use `--refresh`, or choose
a new namespace to retain the old snapshot:

```sh
make sandbox-image DOCS_BUILD_FLAGS=--refresh
make sandbox-image DOCS_CACHE_VERSION=2
```

`DOCS_BUILD_FLAGS=--offline` requires an existing completed bundle and prevents
documentation downloads. Docker may still need to obtain ordinary image/build
dependencies if its own image cache has been pruned.

`sandbox/docs-sources.json` records the reviewed package versions, documentation
versions, URLs, scope, and text source encodings. Review it when changing
`sandbox/requirements.txt`; the fetcher fails for unknown packages, changed pins,
or unexpected documentation versions. SciPy and openpyxl currently publish manuals
older than their package pins; that difference is recorded in the index and
`manifest.json`, alongside source URLs and SHA-256 checksums. Navigation is removed,
code and mathematical notation are preserved, and figures retain their descriptions
and upstream URLs. Broken links returning HTTP 404/410 get explicit placeholder
pages and entries in `UNAVAILABLE.tsv`; the index reports these gaps. Failed
requests for manual entry points, unexpected formats, and other persistent HTTP
errors fail the build.

`sandbox/build_image.py` uses the sandbox files and `pyproject.toml` as the tools
build context; the optional `docs` extra defines the Python build dependency.
It requires Python 3.11+ on the host and supports the project's Linux/WSL setup.
For local inspection without the tools container, install
Pandoc and `python -m pip install -e '.[docs]'`, then run the same fetcher with a
fresh output directory and a reusable download cache:

```sh
python sandbox/fetch_docs.py --python-version 3.14.10 --output /tmp/sand-agent-docs
```

`--packages python pint pydantic` selects a smaller set for inspection;
`--packages bash abs-guide` selects the two shell manuals. `--refresh`
refreshes that selection's cached downloads. `make installdeps` installs the
optional dependency, and the ordinary lint/type checks include all sandbox
scripts. Generated manuals and download caches should stay outside `sandbox/`.

The CLI mounts `sandbox.workdir` (default `~/llm-work`) at `/work`. To override
it for one invocation, choose one of these mutually exclusive options.

| Option | Host directory mounted at `/work` | On exit |
| --- | --- | --- |
| `--workdir DIR` | Existing directory of your choice | Kept |
| `--new-work` | New empty directory in the system temporary directory | Kept, with its path printed to stderr |
| `--tmp-work` | New empty directory in the system temporary directory | Deleted along with its contents |

The configured directory or one specified with `--workdir` must already exist
when used. Both `--new-work` and `--tmp-work` work without it. Files in `/work`
survive all tool calls and turns in the same invocation. The exit behavior also
applies on errors, Ctrl-C, and Ctrl-D. Forced termination (e.g. `SIGKILL`) can
prevent cleanup.

```sh
sandy --workdir ./work 'List the files in /work.'
sandy --new-work 'Write a script in /work to generate Fibonacci numbers.'
sandy --tmp-work --ro-data ./inputs 'Summarize the CSV files in /data.'
```

Set `sandbox.ro_data` or pass `--ro-data DIR` to mount an existing host directory
at `/data` read-only, for example `sandy --ro-data ./inputs 'Summarize /data/report.txt.'`.
The default is `null`, which omits this mount. Paths in the configuration file are
relative to that file; CLI paths are relative to the current directory. Both expand `~`.

The same command is installed as `sandy`. With no positional prompt, redirected
or piped stdin is read until EOF and sent as one prompt, preserving whitespace and
line breaks. Empty or whitespace-only input is rejected. A positional prompt takes
precedence and leaves stdin unread:

```sh
sandy < prompt.txt
printf 'Hallo,\ndies ist ein test.\n' | sandy --plain 'Translate German to English.'
```

With the default tools enabled, `sandy` checks the sandbox once at startup for
positional prompts, redirected input, and interactive conversations. It mounts
the selected directories and runs Python through Bash in the configured Docker
image. If the check fails, `sandy` reports the error and exits with status 1
before sending anything to the model.

Omit the prompt with stdin connected to a terminal to start an interactive
conversation. Ctrl-D or Ctrl-C exits. Piped input produces one response for the entire
input, rather than a conversation turn for each line. Stdin input works with tools,
`--plain`, `--verbose`, `--json`, and `--schema`.

With `--verbose`, startup diagnostics on stderr list the tools available to the
model. When sandbox tools are enabled, these diagnostics also show the selected
image and the host directories mapped to `/work`, `/tmp`, and optional read-only
`/data`. The `/tmp` directory belongs to the chat and is removed on exit.
Before each interactive `You:` or `Answer:` prompt, pending terminal input and
buffered keystrokes are discarded, including keys typed while the model was working.

Use `--plain SYSTEM_PROMPT` for a conversation with default tools disabled and a
replacement system prompt. It also skips workspace `AGENTS.md` loading and the
startup sandbox check, so Docker and an existing workspace are unnecessary.
The system prompt must be non-empty. Configuration is still loaded for the model
connection. Omit the positional question with stdin connected to a terminal to
start an interactive plain conversation:

```sh
sandy --plain 'You are a concise translator.' 'Translate hello into German.'
sandy --plain 'You are a concise translator.'
```

`--plain` can be combined with `--questions`, `--verbose`, `--json`, or `--schema`.

Add `--questions` to let the model call `ask_user(question)` when it needs information
or clarification. Each call displays the free-form question and waits for a free-form
text answer; press Enter to submit. The answer is returned verbatim as the tool result,
and the agent continues the same turn. Questions and answer prompts go to stderr,
leaving stdout for the final response. Stdin must be connected to a terminal;
Ctrl-D or Ctrl-C exits. The tool is available in both single-turn and interactive
conversations, including with `--plain`, `--json`, or `--schema`. It is disabled by default.

```sh
sandy --questions 'Ask which file to analyze, then summarize it.'
```

Use `--reasoning=high` to set the API's `reasoning_effort` for every model request,
including tool calls and structured-output formatting. It overrides
`llm.reasoning_effort` in the configuration file; Python callers can use
`LLMConfig(reasoning_effort='high')`. Accepted values are `none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, and `max`, with support depending on the model/server.
The default is `null` (`None` in Python), which omits the API parameter and leaves
the server default in effect. The string `none` is sent explicitly.

Set `llm.max_tokens` to limit generated tokens per model request and
`llm.reasoning_budget` to limit reasoning tokens on a supporting backend:

```json5
{
  llm: {
    max_tokens: 8192,
    reasoning_budget: 4096,
  },
}
```

Both default to `null` (`None` in Python), which omits the corresponding request
parameters and leaves server defaults in effect. `max_tokens` must be a positive
integer; `reasoning_budget` must be a non-negative integer. A zero reasoning budget
is sent explicitly, with its meaning depending on the model/server. Python callers
can use `LLMConfig(max_tokens=8192, reasoning_budget=4096)`.

The limits apply to every model request, including tool follow-ups and
structured-output formatting, with or without streaming. They operate independently
of `reasoning_effort`; support and interactions depend on the model/server.
`reasoning_budget` is sent through `extra_body` as `reasoning_budget_tokens`,
alongside a `reasoning_budget_message` instructing the model to finish reasoning
and provide its final answer. A completion stopped by its generation limit raises
`AgentError`.

Add `-v` / `--verbose` to stream reasoning and assistant text and display injected
prompts, tool names, code, Bash stdin, and tool results as the agent works:

```sh
sandy --verbose --config config.json5 'List the files in /work.'
```

The transcript goes to stderr, including injected prompts, text accompanying tool
calls, draft answers, and final responses. Reasoning is shown when the server supplies
`reasoning_content`; backends that omit it still work. Tool calls are displayed
in full before execution, after their streamed arguments are assembled.
The former `print_intermediate` configuration option has been removed. Python
applications can use `ConsoleRenderer` or supply their own `on_message` callback.
Streaming uses the OpenAI-compatible `delta.content`, `delta.refusal`,
and optional `delta.reasoning_content` fields, including with Gemma 4 26B-A4B
on llama.cpp behind LiteLLM.

For each model response, the CLI accumulates the streamed response text and
compares it exactly with the completed message. A mismatch prints `CORRECTION`
followed by the completed text, on stderr. If no response text was streamed, the
completed text is printed when it arrives. Servers that return
ordinary JSON instead of a stream are handled from the same HTTP response, without
an additional model request. A server that rejects streaming requests still reports
its API error. The SDK normally assembles its completed message from the stream,
so this comparison is against that object, rather than an independent second answer.

The CLI prints the complete returned answer to stdout.
When `--verbose` is enabled and stdout and stderr share a terminal, the CLI
suppresses that final echo because the answer is already visible on stderr. This
applies to single commands and interactive conversations. Redirected stdout always
receives the complete answer, even while the transcript streams to stderr:

```sh
sandy --verbose 'Explain the calculation.' > answer.txt
```

`ChatSession.run()` and `Agent.ask()` always return their final string or parsed
Pydantic instance. They do not write to stdout or stderr. The CLI's callback
renders the verbose transcript. Streamed text may be visible before validation
finishes, and partial output remains visible if a turn fails or is interrupted.

Use `--schema FILE` to load a UTF-8 JSON Schema object for the final response, or
`--json` for an unrestricted JSON object or array. `--schema` implies `--json` and takes
precedence when both are given. The format applies to every turn in interactive mode.

```sh
sandy --json 'List the workspace files as JSON.'
sandy --schema answer.schema.json 'Calculate the total.'
```

The schema file contains the schema itself, such as
`{"type":"object","properties":{"total":{"type":"number"}},"required":["total"]}`.
The CLI sends `response_format: {"type":"json_schema", "json_schema":{"name":"response", "schema":...}}`;
`--json` uses `{"type":["object","array"]}` as the schema, allowing any object
properties or array items. It leaves `strict` unset so open schemas and
backend-specific schema support remain available. Schema enforcement and
supported features depend on the configured model/server; see the
[OpenAI Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat).

```python
from sand_agent import Agent, AgentConfig

with Agent(AgentConfig.from_file('config.json5')) as agent:
    chat = agent.new_chat()
    print(chat.run('Write the first ten Fibonacci numbers to /work/fib.txt.'))
    print(chat.run('Read that file and calculate their sum.'))
    history = chat.messages  # Independent snapshot, including tool calls/results.
    chat.reset()            # Retains the system prompt, workspace files, and temporary files.
    print(agent.ask('What is 2 + 2?'))  # A fresh, single-turn conversation.
```

`agent.new_chat(system_prompt='...')` creates an independent history with a custom
system prompt. Chats from the same agent share the configured workspace. Calls
on a chat must not overlap. Configuration can also be constructed directly with
`AgentConfig`, `LLMConfig`, and `SandboxConfig`. An injected `OpenAI` client remains
owned by its caller; a client constructed by `Agent` is closed by its context
manager or `close()`.

Each chat has its own host `TemporaryDirectory`, created on first use and mounted
read/write at `/tmp` for both sandbox tools. Files there survive tool calls,
turns, failed turns, and `reset()`. Use `with agent.new_chat() as chat:` or
`chat.close()` to remove it when the session ends; closing the agent also closes
its live chats. Discarded chats release their temporary directories automatically,
and `agent.ask()` removes its temporary files when the single-turn session ends.
`chat.tmpdir` exposes the host path. Direct `SandboxRunner` calls and
`Agent.dispatch()` use a fresh temporary directory per call unless a caller-owned
`tmpdir=Path(...)` is supplied; the caller then controls its lifetime.

To display a turn the same way as `sandy`, install the `cli` extra and use
`ConsoleRenderer` with `chat.run()`.

```python
from sand_agent import Agent, AgentConfig
from sand_agent.console import ConsoleRenderer

with Agent(AgentConfig.from_file()) as agent, agent.new_chat() as chat:
    with ConsoleRenderer(verbose=True) as renderer:
        answer = chat.run('What is 2 + 2?', on_message=renderer.callback)
    renderer.print_answer(answer, refusal=chat.last_refusal)
```

By default, `ConsoleRenderer()` streams the transcript to stderr. With
`verbose=False`, `renderer.callback` is `None`, so the agent skips the transcript
and leaves streaming off unless you pass `stream=True`. The context manager ends
any partial line if the turn is interrupted. After a successful turn,
`print_answer()` writes the returned string to stdout, skipping a duplicate
when the verbose transcript appears on the same terminal. Redirected stdout
always receives the full answer without color codes.

To observe a turn yourself, supply an `on_message` callback to `chat.run()` or
`agent.ask()`.

```python
from sand_agent import MessageEvent

events :list[MessageEvent] = []
answer = chat.run('Calculate a total.', on_message=events.append)
# Events contain exact text and structured data, without headings or ANSI codes.
for event in events:
    print(event.category, event.kind, event.response_index, event.phase, event.text)
```

Callbacks belong to that invocation and are never shared with other chats or
later turns. They run synchronously in order on the calling thread. Callback
exceptions propagate, close active response streams, and leave history and
`chat.last_refusal` unchanged. Completed tool side effects persist.

`stream=None`, the default, enables streaming when a callback is supplied.
Pass `stream=False` to receive completed messages and tool events without
requesting a stream, or `stream=True` to request streaming without a callback.
The final return type and history semantics are the same in all modes.

Each `MessageEvent` has these fields:

| Field | Meaning |
| --- | --- |
| `category` | `prompt`, `reasoning`, `assistant`, `refusal`, `tool_call`, or `tool_result` |
| `kind` | `delta` for streamed text; `complete` for authoritative full text or a complete prompt/tool event |
| `text` | Exact text; raw JSON arguments for tool calls, or the exact content sent to the model for tool results |
| `response_index` | Zero-based model-response index within this turn; injected prompts refer to the upcoming response |
| `phase` | `generation` or `formatting`, including prompts injected before final JSON formatting |
| `tool_name`, `call_id` | Tool identity on call/result events, otherwise `None` |
| `is_default_tool` | `True` for calls and results from the built-in Python and Bash tools. Custom tools with the same names and all other events have `False`. |
| `result` | An independent snapshot of a Pydantic tool result, otherwise `None`; strings are available in `text` |

`prompt` events report injected schema hints and formatting instructions. Tool
calls are emitted after the call batch is assembled and checked, before dispatch;
results follow execution. Failures such as `ToolError` or sandbox exit flags remain
structured tool results. `model_dump_json()` serializes events including those
result fields. Event fields are frozen; nested result snapshots can be modified
without changing the tool's original result or conversation history.

Accumulate deltas per response and category. Reasoning has its own text; assistant
and refusal deltas share the response's answer text. A completed assistant/refusal
event supplies the authoritative answer text and category, including when a server
returns JSON or no text deltas. Completed reasoning is supplied when available.
Use completion events to reconcile a display rather than appending the full text
again. Response boundaries and category changes allow renderers to generate headings.
A completed message can still precede a validation failure, more tool calls, or
final formatting: the turn succeeds only when `run()` or `ask()` returns.

`chat.last_refusal` reports the last successful turn's refusal, or `None` after an
ordinary answer or `reset()`, without requiring access to the SDK-shaped history.
For a web backend, run synchronous turns in a worker and forward events through
an application-managed queue. Callbacks can raise to abort a turn; cancellation
while blocked in a model request or tool handler requires separate coordination.
Use separate agents/workspaces when conversations should have isolated files.

Set `AgentConfig(no_default_tools=True)` to disable the default Python and Bash
tools, workspace instructions, and the CLI's sandbox check. The option defaults to
`False` and can also be set in JSON5. Explicitly supplied application tools remain
available. When no tools are registered, unexpected model tool calls raise
`AgentError` before execution. Tool availability and prompt selection are
independent: `no_default_tools` leaves the configured system prompt intact, and
`new_chat(system_prompt='...')` overrides that prompt for an individual chat. Supply
a suitable system prompt for custom-only or tool-free conversations; the default
prompt describes the sandboxed Python and Bash environment.

Pass `tools` to `Agent` to register application function tools. Each `FunctionTool`
has a name, description, Pydantic argument model, and synchronous handler. The
handler receives a validated instance of the argument model and returns a string
or Pydantic model. Strings become tool-message content directly; models are
serialized as JSON. Return `ToolError(error='...')` for a recoverable error the
model can act on. Argument validation follows the supplied model's configuration;
use `ConfigDict(extra='forbid', strict=True)` to reject extra arguments and coercions.

```python
from pydantic import BaseModel, ConfigDict
from sand_agent import Agent, AgentConfig, FunctionTool, ToolError

class LookupArgs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    item_id :str

def lookup_item(args :LookupArgs) -> str|ToolError:
    if args.item_id == 'ABC':
        return 'Item ABC is available.'
    return ToolError(error='Unknown item ID')

with Agent(
    AgentConfig(no_default_tools=True, system_prompt='Answer inventory questions using the lookup tool.'),
    tools=[FunctionTool(
        name='lookup',
        description='Look up an inventory item by ID.',
        arguments=LookupArgs,
        handler=lookup_item,
    )],
) as agent:
    print(agent.ask('Is item ABC available?'))
```

With `no_default_tools=False`, supplied tools are available alongside Python and
Bash. With `no_default_tools=True`, only supplied tools are available. Tool names
must contain 1 to 64 ASCII letters, digits, underscores, or dashes. Duplicate names,
including collisions with enabled defaults, raise `ValueError` during agent
construction. A supplied tool can use the name `python` or `bash` when the defaults
are disabled. `agent.tools` returns a tuple of the registered tools in registration
order; changing the original input collection does not change the registry. All
chats from an agent share the registered tools and their handlers.

Application handlers execute in the host process with the application's access
and permissions. They manage their own resource limits; sandbox execution limits
apply to calls through `SandboxRunner`. The agent's `max_steps` and `max_tool_calls`
budgets apply to all registered tools. Uncaught handler exceptions propagate and
leave conversation history unchanged. Completed tool side effects persist across
failed turns and `reset()`.

`chat.run(prompt, response_format=...)` and `agent.ask(prompt, response_format=...)`
accept a Pydantic model class or the SDK's `ResponseFormat` dictionaries (`text`,
`json_object`, or `json_schema`). A Pydantic class returns a validated instance of
that class, with the return type inferred by type checkers. Dictionaries and an
omitted format return text; use `json.loads()` to parse JSON text. Each call chooses
its own format, so successive turns can return different types.

For JSON and Pydantic output with tools enabled, the agent first completes the task
and tool loop without a response-format constraint. Specific schemas are supplied as prompt
context so the agent can gather the required information; generic JSON object
output needs no schema hint. Once it has an answer,
one additional request formats it with the requested schema and tools disabled.
This supports backends such as llama.cpp's Gemma 4 parser, where response schemas
take precedence over tool-call generation. Both streaming modes use this process.
Ordinary text responses use the normal tool loop without an extra formatting request.
The extra request counts toward `max_steps`.

When no tools are registered (`no_default_tools=True` with no supplied tools), the
requested format is sent on the first request. JSON and Pydantic responses use one
model request per turn, without a schema hint or a separate formatting request, in
both streaming modes. Custom-only agents use the same tool loop and final
formatting request as agents with default tools.

```python
from pydantic import BaseModel

class Total(BaseModel):
    total :float

result = chat.run('Calculate the total.', response_format=Total)  # Inferred as Total.
print(result.total)
text = chat.run('Explain the calculation.')                    # Inferred as str.
json_text = agent.ask('Return a JSON object.', response_format={'type': 'json_object'})
```

Pydantic calls use the SDK's parsing helpers and, when tools are enabled, strict
function schemas for all registered tools. The SDK generates strict schemas from
the Pydantic argument models, making fields with defaults required in the schema.
Strict Bash tool calls include `stdin`, using `""` when no input is needed. Other
response formats use non-strict tool schemas, retaining defaults such as optional
Bash stdin. The configured model/server must support these schemas.

For Pydantic calls, refusals and missing parsed output raise `AgentError`; SDK
parsing and validation errors propagate. Strict tool-argument parsing can fail
before the dispatcher returns a `ToolError`. For text/dictionary formats, refusals
are returned as text. Failed turns leave history uncommitted, while completed
workspace writes persist. History contains response text and backend metadata;
SDK parsing fields and parsed model instances are excluded. History also retains
any schema hint, the draft answer, and formatting instruction used for structured turns.

The default tools are `python(code)` and `bash(code, stdin='')`.
For compatibility, Bash also accepts exactly `{"command":"..."}` as `{"code":"..."}`;
this form cannot include `stdin` or any other fields and is omitted from the tool schema and description.
Bash runs the supplied code with `bash -c` in `/work`; the agent can run saved
scripts with `bash scriptname.sh`, list files with `ls`, or read them with `cat`.
For literal file contents, it can call Bash with `code: 'cat >x.txt'` and those
contents in `stdin`. Input is UTF-8, without an added newline, followed by EOF;
omitted or empty input provides immediate EOF. `sandbox.stdin_limit` bounds its
UTF-8 size separately from `code_limit` and defaults to 65536 bytes.
The Bash description recommends `set -euo pipefail` for substantial scripts;
these options are enabled by the script itself. Both tools share resource limits,
the workspace, the chat's temporary storage, and tool-call budgets. The runner also exposes `run_bash(code, stdin='')`.

When default tools are enabled and the configured workspace contains a non-empty UTF-8
`AGENTS.md`, each new chat loads it as a separate user message before the task,
headed `Workspace instructions for /work` and enclosed in `<INSTRUCTIONS>` tags.
The system prompt remains separate. The instructions apply to `/work` and remain
in that chat across turns and `reset()`; start a new chat to pick up edits to the
file. Only the workspace root is checked; `AGENTS.md` must be a regular file, and
symlinks are rejected. An injected `SandboxRunner` supplies the workspace when one
is provided.

Pass `agent.new_chat(workspace_instructions='...')` to supply instructions directly
and bypass filesystem discovery, including with default tools disabled. An empty
string explicitly disables workspace instructions. `None`, the default, retains
automatic loading when default tools are enabled. Explicit instructions use the
same `/work` wrapper and survive `reset()`.

Backend metadata, including `reasoning_content` and tool-call thought signatures,
is retained in history and sent back on subsequent requests, regardless of the
streaming and callback choices. SDK parsing fields and streaming call indices are omitted.

Configuration uses JSON5 (comments and trailing commas are supported) and Pydantic.
Unknown options, duplicate keys, invalid types, and out-of-range limits are rejected.
Paths loaded from a file are relative to that file, and `~` is expanded. Relative
paths supplied directly through `SandboxConfig` are relative to the working
directory at execution time. API keys are masked in configuration representations.
The example lists every configuration option with its default value.

`max_steps` limits model requests per user turn, including the final response.
`max_tool_calls` independently limits tool calls, including invalid calls. A batch
that would exceed the budget is rejected before any of its tools execute. Code
and output limits count UTF-8 bytes. `SandboxRunner.run_py()` and `run_bash()` return a Pydantic
`SandboxResult` with attribute access (`result.output`, `result.exit_code`) and
timeout, output overflow, and OOM flags. `output` combines the container's stdout
and stderr under the same output limit. `Agent.dispatch()` invokes a registered
tool and returns its string or Pydantic result. Unknown tools and invalid arguments
return a `ToolError` with an `error` message before execution; sandbox code/stdin
validation failures also return `ToolError`. Uncaught sandboxed Python exceptions
appear in `output` with a nonzero `exit_code`. Docker/transport
failures, incomplete model responses, and exhausted budgets raise exceptions. Failed turns leave conversation
history unchanged, but completed workspace writes persist. Output is captured through
a direct attachment established before execution, independently of Docker log rotation.
A background reader drains it during Docker status requests and closes it on output overflow.

The main sandboxing goal is data protection: limit which host files generated code
can read or modify, and block direct network access from that code. Containers
have no external network, a read-only root filesystem, dropped
capabilities, no privilege escalation, bounded resources/logs, and a writable
workspace plus temporary storage. The workspace is writable by model-generated
code, so choose a directory whose contents the agent may modify. Containers are
removed after success and failure. Standard Docker isolation uses the host kernel;
configure `sandbox.runtime: 'runsc'` to use gVisor where available.

Without gVisor, code shares the Docker host's Linux kernel, so kernel or container
runtime vulnerabilities may permit escape despite these restrictions. gVisor adds
a userspace kernel that reduces exposure to the host kernel; it still depends on
host security and resource controls, and does not eliminate escape risks or protect
against hardware side channels. See the [gVisor security model](https://gvisor.dev/docs/architecture_guide/security/).
Neither mode protects files exposed in `/work` from reads, overwrites, or deletion.
The optional `/data` mount permits reads and prevents writes through that mount.
The workspace and host temporary storage have no disk quota, so disk exhaustion
remains possible. `/tmp` is a host bind mount and no longer uses a size-limited,
non-executable tmpfs.

Only expose data the agent may access through `/work` and `/data`. Tool results are sent by the
harness to the configured LLM endpoint, and reasoning, code, and results may appear
in verbose terminal output. Sandboxing therefore does not keep exposed data
private from that endpoint or from anyone who can read the terminal output.

Arbitrary third-party code may be deliberately hostile. For benign tasks with
trusted inputs, LLM-generated code is less likely to be intentionally malicious;
this is a threat-model assumption, not a security guarantee. The default prompt
assumes trusted workspace content. Unexpected instructions inside files can still
misdirect the model or lead to unwanted changes within `/work`; sandboxing does
not prevent changes to that writable workspace. Both third-party and model-generated
code are treated as untrusted at the execution boundary.

[gVisor's `runsc`](https://gvisor.dev/docs/user_guide/quick_start/docker/)
is [currently](https://github.com/diogovalada/gvisor-docker-desktop-windows)
not natively supported in Docker Desktop with WSL.

Development checks require a reachable Docker daemon and the sandbox image. Run
them as a non-root Linux or WSL user with Docker access; no AI host is required:

```sh
make installdeps
docker pull python:3.14-trixie
make test PYTHON3BIN=.venv3.14/bin/python
```

`make test`, `make unittest`, and `make coverage` all discover the Docker sandbox
tests alongside the mocked unit tests. They check actual TCP/UDP network isolation,
host-file isolation, read-only filesystems, user identity and capabilities, and
trigger the memory, output, process, and file descriptor limits. They also verify
read-only `/data` access and the persistence, isolation, and cleanup of chat
temporary storage. Timeout handling is tested with a mocked clock instead of
waiting for real sandbox timeouts.

`make unittest-core` runs all library tests, including Docker integration, without
requiring the `cli` extra. To check a core-only installation in a separate environment:

```sh
python -m venv .venv-core
.venv-core/bin/python -m pip install .
.venv-core/bin/python dev/patch_lib.py  # Existing Docker SDK fix for strict encoding warnings.
make unittest-core PYTHON3BIN=.venv-core/bin/python
```


The tool loop retains assistant tool calls before adding their corresponding tool
results, following the [OpenAI function calling flow](https://developers.openai.com/api/docs/guides/function-calling).
`basic_test.sh` demonstrates the underlying Docker restrictions directly.


<!-- spell: ignore LOCALAPPDATA Matplotlib Pandoc docstrings installdeps openpyxl pydoc pyproject scriptname userspace -->
