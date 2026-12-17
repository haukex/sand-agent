"""A synchronous, stateful Chat Completions agent with sandboxed and application tools."""

from collections.abc import Callable, Iterable
from contextvars import ContextVar
from copy import deepcopy
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Self, overload
from weakref import WeakSet, finalize

from openai import ContentFilterFinishReasonError, LengthFinishReasonError, Omit, OpenAI, omit
from openai.lib._parsing import parse_chat_completion, type_to_response_format_param
from openai.lib.streaming.chat import ChatCompletionStream
from openai.types.chat import (
    ChatCompletion, ChatCompletionAssistantMessageParam, ChatCompletionMessage, ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
)
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from .config import AgentConfig
from .messages import MessageCallback, MessageCategory, MessageEvent, MessageKind, MessagePhase
from .sandbox_runner import SandboxResult, SandboxRunner
from .tools import FunctionTool, ToolError

# spell: ignore NONBLOCK RDONLY finalizer fstat

ResponseFormatInput = ResponseFormat|type[BaseModel]|Omit


class PythonArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    code :str


class BashArguments(PythonArguments):
    stdin :str = ''

    @model_validator(mode='before')
    @classmethod
    def accept_command(cls, data :JsonValue) -> JsonValue:
        # Tolerate this exact alternate form without including it in the advertised schema.
        if isinstance(data, dict) and data.keys() == {'command'}:
            return {'code': data['command']}
        return data


class AgentError(RuntimeError):
    """The model refused, returned an incomplete response, or failed to finish a usable turn."""


def _schema_hint(response_format :ResponseFormatInput) -> str|None:
    if isinstance(response_format, type):
        schema = response_format.model_json_schema()
    elif isinstance(response_format, dict) and response_format['type'] == 'json_schema':
        schema = response_format['json_schema'].get('schema', {'type': 'object'})
    else:
        return None
    if schema in ({'type': 'object'}, {'type': ['object', 'array']}):
        return None
    return 'For this turn, complete the task using tools as needed for the following final-answer schema. Formatting happens afterwards:\n' + \
        json.dumps(schema, ensure_ascii=False)


class _MessageEmitter:
    """Associate independent event snapshots with the current model response."""

    def __init__(self, callback :MessageCallback|None):
        self.callback = callback
        self.response_index = 0
        self.phase :MessagePhase = 'generation'
        self.reasoning :list[str] = []

    def emit(self, category :MessageCategory, text :str, *, kind :MessageKind = 'complete',
            tool_name :str|None = None, call_id :str|None = None, is_default_tool :bool = False, result :BaseModel|None = None) -> None:
        if self.callback is not None:
            self.callback(MessageEvent(category=category, text=text, response_index=self.response_index, phase=self.phase,
                kind=kind, tool_name=tool_name, call_id=call_id, is_default_tool=is_default_tool,
                result=result.model_copy(deep=True) if result is not None else None))

    def delta(self, category :MessageCategory, text :object) -> None:
        if isinstance(text, str) and text:
            if category == 'reasoning':
                self.reasoning.append(text)
            self.emit(category, text, kind='delta')

    def complete(self, message :ChatCompletionMessage) -> None:
        reasoning = getattr(message, 'reasoning_content', None)
        if not isinstance(reasoning, str):
            reasoning = ''.join(self.reasoning)
        if reasoning or self.reasoning:
            self.emit('reasoning', reasoning)
        self.emit('refusal' if message.refusal else 'assistant', message.content or message.refusal or '')


class Agent:
    """Share a client and workspace between independent conversations.

    Use as a context manager or call ``close()``. An injected OpenAI client remains
    owned by the caller. Docker connections are opened and closed for each sandbox
    tool call. Additional tools run their handlers in the application process.
    """

    def __init__(self, config :AgentConfig, *, client :OpenAI|None = None, sandbox :SandboxRunner|None = None,
            tools :Iterable[FunctionTool] = ()):
        self.config = config
        self.sandbox = sandbox if sandbox is not None else SandboxRunner(config.sandbox)
        self._tmpdir = ContextVar[Path|None]('sandbox_tmpdir', default=None)
        self._chats :WeakSet[ChatSession] = WeakSet()
        self._tools :dict[str, FunctionTool] = {} if config.no_default_tools else {
            tool.name: tool for tool in (
                FunctionTool(name='python', arguments=PythonArguments, handler=self._run_code,
                    description='Run Python code in /work. Each call uses a fresh sandbox; only files in /work and /tmp persist across calls. '
                        '/tmp is temporary storage for this chat session only. '
                        'The sole argument, "code", is passed to `python -c`. No external network; CPU and memory resources are restricted. '
                        'Use `print()` for output. The "output" field will contain combined stdout and stderr.'),
                FunctionTool(name='bash', arguments=BashArguments, handler=self._run_code,
                    description='Run Bash code in /work. Each call uses a fresh sandbox; only files in /work and /tmp persist across calls. '
                        '/tmp is temporary storage for this chat session only. '
                        'Arguments are "code" and "stdin". "code" is passed to `bash -c`. "stdin" is sent verbatim and the stream closes '
                        'automatically afterward; use an empty string for no input. Use `set -euo pipefail` for substantial scripts. '
                        'No external network; CPU and memory resources are restricted. The "output" field will contain combined stdout and stderr.'),
            )
        }
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool
        self._owns_client = client is None
        self._closed = False
        self.client = client if client is not None else OpenAI(
            base_url=str(config.llm.base_url),
            api_key=os.environ[config.llm.api_key_env] if config.llm.api_key_env else config.llm.api_key.get_secret_value(),
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )

    @property
    def tools(self) -> tuple[FunctionTool, ...]:
        """The registered tools, including enabled defaults, in registration order."""
        return tuple(self._tools.values())

    @property
    def closed(self) -> bool:
        return self._closed

    def new_chat(self, *, system_prompt :str|None = None, workspace_instructions :str|None = None) -> ChatSession:
        """Create a conversation; explicit workspace instructions bypass filesystem discovery."""
        if self.closed:
            raise RuntimeError('Agent is closed')
        chat = ChatSession(client=self, system_prompt=self.config.system_prompt if system_prompt is None else system_prompt,
            workspace_instructions=workspace_instructions)
        self._chats.add(chat)
        return chat

    @overload
    def ask[ResponseT :BaseModel](self, prompt :str, *, response_format :type[ResponseT],
            on_message :MessageCallback|None = None, stream :bool|None = None) -> ResponseT: ...

    @overload
    def ask(self, prompt :str, *, response_format :ResponseFormat|Omit = omit,
            on_message :MessageCallback|None = None, stream :bool|None = None) -> str: ...

    def ask(self, prompt :str, *, response_format :ResponseFormatInput = omit,
            on_message :MessageCallback|None = None, stream :bool|None = None) -> str|BaseModel:
        """Run a single turn in a fresh conversation."""
        with self.new_chat() as chat:
            return chat.run(prompt, response_format=response_format, on_message=on_message, stream=stream)

    def dispatch(self, call :ChatCompletionMessageFunctionToolCall, *, tmpdir :Path|None = None) -> str|BaseModel:
        """Validate model-supplied arguments and invoke a registered tool."""
        if (tool := self._tools.get(call.function.name)) is None:
            return ToolError(error='Unknown tool')
        # Bind the default handlers to this invocation without sharing state between concurrent chats.
        token = self._tmpdir.set(tmpdir)
        try:
            return tool.invoke(call.function.arguments)
        finally:
            self._tmpdir.reset(token)

    def _run_code(self, args :PythonArguments) -> SandboxResult|ToolError:
        try:
            self.sandbox.validate_code(args.code)
            if isinstance(args, BashArguments):
                self.sandbox.validate_stdin(args.stdin)
        except ValueError as ex:
            return ToolError(error=str(ex))
        return self.sandbox.run_bash(args.code, args.stdin, tmpdir=self._tmpdir.get()) if isinstance(args, BashArguments) \
            else self.sandbox.run_py(args.code, tmpdir=self._tmpdir.get())

    def close(self) -> None:
        if not self._closed:
            try:
                for chat in tuple(self._chats):
                    chat.close()
            finally:
                if self._owns_client:
                    self.client.close()
                self._closed = True

    def __enter__(self) -> Self:
        if self.closed:
            raise RuntimeError('Agent is closed')
        return self

    def __exit__(self, _exc_type :type[BaseException]|None, _exc_value :BaseException|None, _traceback :TracebackType|None) -> None:
        self.close()


class ChatSession:
    """An independent message history. Calls are synchronous and must not overlap.

    Failed turns leave history unchanged. Completed tool side effects, including
    workspace and temporary files, survive both failed turns and ``reset()``.
    Use as a context manager or call ``close()`` to release temporary storage.
    """

    def __init__(self, *, client :Agent, system_prompt :str, workspace_instructions :str|None = None):
        self.client = client
        self.system_prompt = system_prompt
        self._workspace_instructions = workspace_instructions or ''
        if workspace_instructions is None and not client.config.no_default_tools:
            try:
                # Do not follow workspace symlinks into host files or block on special files such as FIFOs.
                fd = os.open(client.sandbox.config.workdir.expanduser() / 'AGENTS.md', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    os.close(fd)
                    raise ValueError('Workspace AGENTS.md must be a regular file')
                with os.fdopen(fd, 'r', encoding='utf-8') as fh:
                    self._workspace_instructions = fh.read()
        self._messages :list[ChatCompletionMessageParam] = []
        self._tmpdir :Path|None = None
        self._cleanup :Callable[[], None]|None = None
        self._closed = False
        self.reset()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def tmpdir(self) -> Path:
        """Host temporary directory mounted at /tmp, created on first use."""
        if self.closed or self.client.closed:
            raise RuntimeError('Chat session or agent is closed')
        if self._tmpdir is None:
            # The session and its finalizer own cleanup because this directory must outlive the property access.
            directory = TemporaryDirectory(prefix='sandy-chat-')  # pylint: disable=consider-using-with
            self._tmpdir = Path(directory.name)
            # Explicit cleanup also runs when a session is discarded without close(), before TemporaryDirectory warns.
            self._cleanup = finalize(self, directory.cleanup)
        return self._tmpdir

    def close(self) -> None:
        """End this session and remove its temporary storage; workspace files remain."""
        if self._cleanup is not None:
            self._cleanup()
        self._closed = True

    def __enter__(self) -> Self:
        if self.closed or self.client.closed:
            raise RuntimeError('Chat session or agent is closed')
        return self

    def __exit__(self, _exc_type :type[BaseException]|None, _exc_value :BaseException|None, _traceback :TracebackType|None) -> None:
        self.close()

    @property
    def messages(self) -> list[ChatCompletionMessageParam]:
        """Return a snapshot so callers cannot corrupt the live conversation."""
        return deepcopy(self._messages)

    @property
    def last_refusal(self) -> str|None:
        """The last successful turn's refusal, or None after an ordinary answer or reset."""
        return self._last_refusal

    def reset(self) -> None:
        """Clear conversation history, retaining the system prompt and workspace instructions."""
        self._last_refusal :str|None = None
        self._messages = [{'role': 'system', 'content': self.system_prompt}]
        if self._workspace_instructions.strip():
            self._messages.append({
                'role': 'user',
                'content': f"# Workspace instructions for /work\n\n<INSTRUCTIONS>\n{self._workspace_instructions}\n</INSTRUCTIONS>",
            })

    def _complete(self, messages :list[ChatCompletionMessageParam], response_format :ResponseFormatInput,
            output :_MessageEmitter, *, stream :bool) -> ChatCompletion:
        tools_disabled = output.phase == 'formatting' or not self.client.tools
        tools = omit if tools_disabled else [tool.schema(strict=isinstance(response_format, type)) for tool in self.client.tools]
        include_format = tools_disabled or (isinstance(response_format, dict) and response_format['type'] == 'text')
        extra_body = None if self.client.config.llm.reasoning_budget is None else {
            'reasoning_budget_tokens': self.client.config.llm.reasoning_budget,
            # End reasoning explicitly so it does not continue in the answer channel after the budget is exhausted.
            'reasoning_budget_message': '\nI have checked enough. I will now provide only the requested final answer.\n',
        }
        output.reasoning.clear()
        response :ChatCompletion
        try:
            if not stream:
                if isinstance(response_format, type):
                    response = self.client.client.chat.completions.parse(
                        model=self.client.config.llm.model, messages=messages, tools=tools,
                        reasoning_effort=self.client.config.llm.reasoning_effort or omit,
                        max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                        response_format=response_format if include_format else omit, tool_choice='none' if tools_disabled else omit,
                    )
                else:
                    response = self.client.client.chat.completions.create(
                        model=self.client.config.llm.model, messages=messages, tools=tools,
                        reasoning_effort=self.client.config.llm.reasoning_effort or omit,
                        max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                        response_format=response_format if include_format else omit, tool_choice='none' if tools_disabled else omit,
                    )
            else:
                with self.client.client.chat.completions.create(
                    model=self.client.config.llm.model, messages=messages, tools=tools,
                    reasoning_effort=self.client.config.llm.reasoning_effort or omit, stream=True,
                    max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                    response_format=type_to_response_format_param(response_format) if include_format else omit,
                    tool_choice='none' if tools_disabled else omit,
                ) as raw_stream:
                    if raw_stream.response.headers.get('content-type', '').split(';')[0].strip().lower() == 'application/json':
                        # Some compatible servers ignore stream=True. Parse the same response, without issuing another request.
                        response = parse_chat_completion(
                            chat_completion=ChatCompletion.model_validate_json(raw_stream.response.read()),
                            response_format=response_format if include_format else omit, input_tools=tools,
                        )
                    else:
                        completion_stream = ChatCompletionStream(
                            raw_stream=raw_stream, response_format=response_format if include_format else omit, input_tools=tools,
                        )
                        for event in completion_stream:
                            if event.type == 'chunk':
                                for choice in event.chunk.choices:
                                    if not choice.index:
                                        # This extension is used by llama.cpp/LiteLLM and is absent on other backends.
                                        output.delta('reasoning', getattr(choice.delta, 'reasoning_content', None))
                                        output.delta('assistant', choice.delta.content)
                                        output.delta('refusal', choice.delta.refusal)
                        response = completion_stream.get_final_completion()
            if len(response.choices) == 1:
                output.complete(response.choices[0].message)
            return response
        except LengthFinishReasonError as ex:
            raise AgentError('Incomplete completion: length') from ex
        except ContentFilterFinishReasonError as ex:
            raise AgentError('Incomplete completion: content_filter') from ex

    @overload
    def run[ResponseT :BaseModel](self, prompt :str, *, response_format :type[ResponseT],
            on_message :MessageCallback|None = None, stream :bool|None = None) -> ResponseT: ...

    @overload
    def run(self, prompt :str, *, response_format :ResponseFormat|Omit = omit,
            on_message :MessageCallback|None = None, stream :bool|None = None) -> str: ...

    # Keep turn validation, history updates, and tool dispatch together despite their combined local-variable count.
    def run(self, prompt :str, *, response_format :ResponseFormatInput = omit,  # pylint: disable=too-many-locals
            on_message :MessageCallback|None = None, stream :bool|None = None) -> str|BaseModel:
        """Run a turn; return a parsed Pydantic instance or text, without console output.

        Callbacks run synchronously and in order. Their exceptions propagate and
        leave history unchanged; completed tool side effects persist. Streaming
        defaults to whether a callback was supplied and can be overridden explicitly.
        Progress may be emitted before the turn is validated and committed.
        """
        if self.client.closed:
            raise RuntimeError('Agent is closed')
        if self.closed:
            raise RuntimeError('Chat session is closed')
        stream = on_message is not None if stream is None else stream
        messages = self.messages
        messages.append({'role': 'user', 'content': prompt})
        calls_used = 0
        formatting = False
        output = _MessageEmitter(on_message)
        needs_formatting = bool(self.client.tools) and not isinstance(response_format, Omit) and not (
            isinstance(response_format, dict) and response_format['type'] == 'text')
        if schema_hint := (_schema_hint(response_format) if self.client.tools else None):
            messages.append({'role': 'user', 'content': schema_hint})
            output.emit('prompt', schema_hint)

        for step in range(self.client.config.max_steps):
            output.response_index = step
            output.phase = 'formatting' if formatting else 'generation'
            response = self._complete(messages, response_format, output, stream=stream)
            if len(response.choices) != 1:
                raise AgentError('Expected exactly one completion choice')
            choice = response.choices[0]
            message = choice.message
            if choice.finish_reason not in ('stop', 'tool_calls'):
                raise AgentError(f"Incomplete completion: {choice.finish_reason}")
            # Preserve backend metadata while excluding response-only and SDK streaming fields.
            # The SDK's request TypedDict cannot describe arbitrary backend extensions.
            assistant :ChatCompletionAssistantMessageParam = message.model_dump(  # type: ignore[assignment]
                exclude={
                    'annotations': True, 'audio': True, 'function_call': True, 'parsed': True,
                    'tool_calls': {'__all__': {'index': True, 'function': {'parsed_arguments'}}},
                },
                exclude_unset=True,
            )
            if not message.tool_calls:
                if choice.finish_reason != 'stop':
                    raise AgentError('Completion requested tools but supplied no tool calls')
                assistant.pop('tool_calls', None)
                content = message.content or message.refusal or ''
                assistant['content'] = content
                if needs_formatting and not formatting and not message.refusal:
                    messages.append(assistant)
                    formatting_prompt = 'Convert the completed answer to the requested JSON format without changing its meaning.' if schema_hint \
                        else 'Convert the completed answer to JSON format without changing its meaning.'
                    messages.append({'role': 'user', 'content': formatting_prompt})
                    output.response_index = step + 1
                    output.phase = 'formatting'
                    output.emit('prompt', formatting_prompt)
                    formatting = True
                    continue
                if isinstance(response_format, type):
                    if message.refusal:
                        raise AgentError(f"Model refused: {message.refusal}")
                    parsed = getattr(message, 'parsed', None)
                    if not isinstance(parsed, response_format):
                        raise AgentError('Model did not return a parsed response')
                else:
                    parsed = content
                messages.append(assistant)
                self._messages = messages
                self._last_refusal = message.refusal
                return parsed

            if not self.client.tools or formatting:
                raise AgentError('Model requested tools while tools are disabled' if not self.client.tools
                    else 'Model requested tools during final formatting')
            # Validate the entire batch before executing any call in it.
            if calls_used + len(message.tool_calls) > self.client.config.max_tool_calls:
                raise AgentError('Tool-call budget exhausted')
            calls :list[ChatCompletionMessageFunctionToolCall] = []
            for call in message.tool_calls:
                if call.type != 'function':
                    raise AgentError(f"Unsupported tool call type: {call.type}")
                calls.append(call)
            if any(not call.id for call in calls) or len({call.id for call in calls}) != len(calls):
                raise AgentError('Tool calls must have distinct, nonempty IDs')
            messages.append(assistant)
            for call in calls:
                calls_used += 1
                is_default_tool = not self.client.config.no_default_tools and call.function.name in {'python', 'bash'}
                output.emit('tool_call', call.function.arguments, tool_name=call.function.name, call_id=call.id, is_default_tool=is_default_tool)
                result = self.client.dispatch(call, tmpdir=self.tmpdir if is_default_tool else None)
                content = result if isinstance(result, str) else result.model_dump_json()
                output.emit('tool_result', content, tool_name=call.function.name, call_id=call.id, is_default_tool=is_default_tool,
                    result=None if isinstance(result, str) else result)
                messages.append({
                    'role': 'tool', 'tool_call_id': call.id,
                    'content': content,
                })

        raise AgentError('Agent did not finish within the step limit')
