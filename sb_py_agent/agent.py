"""A synchronous, stateful Chat Completions agent with sandboxed Python and Bash tools."""

from copy import deepcopy
import json
import os
import stat
import sys
from types import TracebackType
from typing import Self, overload

from openai import ContentFilterFinishReasonError, LengthFinishReasonError, Omit, OpenAI, omit, pydantic_function_tool
from openai.lib._parsing import parse_chat_completion, type_to_response_format_param
from openai.lib.streaming.chat import ChatCompletionStream
from openai.types.chat import (
    ChatCompletion, ChatCompletionAssistantMessageParam, ChatCompletionMessage, ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam, ChatCompletionToolParam, ChatCompletionUserMessageParam,
)
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ConfigDict, ValidationError

from ._output import cprint
from .config import AgentConfig
from .sandbox_runner import SandboxResult, SandboxRunner

# spell: ignore NONBLOCK RDONLY cprint fstat

ResponseFormatInput = ResponseFormat|type[BaseModel]|Omit


class PythonArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    code :str


class BashArguments(PythonArguments):
    stdin :str = ''


PYTHON_TOOL :ChatCompletionToolParam = {
    'type': 'function',
    'function': {
        'name': 'python',
        'description': 'Run Python in /work. Files there persist; variables and imports reset each call. '
            'Use print() for output. No external network.',
        'parameters': PythonArguments.model_json_schema(),
    },
}

BASH_TOOL :ChatCompletionToolParam = {
    'type': 'function',
    'function': {
        'name': 'bash',
        'description': 'Run Bash code in /work. Files persist; shell state resets each call. '
            'Stdin is literal text followed by EOF; use an empty string for none. '
            'Use `set -euo pipefail` for substantial scripts. No external network.',
        'parameters': BashArguments.model_json_schema(),
    },
}

STRICT_PYTHON_TOOL = pydantic_function_tool(PythonArguments, name='python', description=PYTHON_TOOL['function'].get('description'))
STRICT_BASH_TOOL = pydantic_function_tool(BashArguments, name='bash', description=BASH_TOOL['function'].get('description'))


class ToolError(BaseModel):
    """A rejected tool call; no sandbox process was started."""

    model_config = ConfigDict(extra='forbid', strict=True)

    error :str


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


class _CompletionOutput:
    """Display a completion on stderr, retaining response deltas for an exact comparison."""

    def __init__(self) -> None:
        self._parts :list[str] = []
        self._section :str|None = None
        self._line_open = False

    def end_line(self) -> None:
        if self._line_open:
            print(file=sys.stderr, flush=True)
            self._line_open = False

    def write(self, text :object, *, reasoning :bool = False, refusal :bool = False) -> None:
        if not isinstance(text, str) or not text:
            return
        section = 'Reasoning' if reasoning else 'Assistant'
        # termcolor names standard ANSI white 'light_grey'; its 'white' is bright white.
        color = 'light_grey' if reasoning else 'light_green'
        if self._section != section:
            self.end_line()
            cprint(f"### {section}", color, attrs=['bold'])
            self._section = section
        cprint(text, 'red' if refusal else color, end='')
        self._line_open = not text.endswith('\n')
        if not reasoning:
            self._parts.append(text)

    def finish(self, message :ChatCompletionMessage) -> None:
        text = message.content or message.refusal or ''
        self.end_line()
        if not self._parts:
            # A backend can supply the completed text without any response deltas.
            self.write(text, refusal=bool(message.refusal))
            self.end_line()
        elif ''.join(self._parts) != text:
            cprint('CORRECTION', 'light_red')
            cprint(text, 'red' if message.refusal else 'light_yellow', end='' if text.endswith('\n') else '\n')


def _print_tool_result(call_id :str, result :SandboxResult|ToolError) -> None:
    cprint(f"### Tool result: {call_id}", 'cyan', attrs=['bold'])
    if isinstance(result, ToolError):
        cprint(result.model_dump_json(), 'light_yellow')
    elif result.output:
        cprint(result.output,
            'red' if result.exit_code or result.timed_out or result.output_limit_exceeded or result.oom_killed else 'cyan',
            end='' if result.output.endswith('\n') else '\n')
    for field, value in result.model_dump(exclude={'output', 'error'}).items():
        if value:
            cprint(f"{field}: {value}", 'red')


class Agent:
    """Share a client and workspace between independent conversations.

    Use as a context manager or call ``close()``. An injected OpenAI client remains
    owned by the caller. Docker connections are opened and closed for each tool call.
    """

    def __init__(self, config :AgentConfig, *, client :OpenAI|None = None, sandbox :SandboxRunner|None = None):
        self.config = config
        self._owns_client = client is None
        self._closed = False
        self.client = client if client is not None else OpenAI(
            base_url=str(config.llm.base_url),
            api_key=os.environ[config.llm.api_key_env] if config.llm.api_key_env else config.llm.api_key.get_secret_value(),
            timeout=config.llm.timeout,
            max_retries=config.llm.max_retries,
        )
        self.sandbox = sandbox if sandbox is not None else SandboxRunner(config.sandbox)

    @property
    def closed(self) -> bool:
        return self._closed

    def new_chat(self, *, system_prompt :str|None = None) -> ChatSession:
        return ChatSession(client=self, system_prompt=self.config.system_prompt if system_prompt is None else system_prompt)

    @overload
    def ask[ResponseT :BaseModel](self, prompt :str, *, response_format :type[ResponseT]) -> ResponseT: ...

    @overload
    def ask(self, prompt :str, *, response_format :ResponseFormat|Omit = omit) -> str: ...

    def ask(self, prompt :str, *, response_format :ResponseFormatInput = omit) -> str|BaseModel:
        """Run a single turn in a fresh conversation."""
        return self.new_chat().run(prompt, response_format=response_format)

    def dispatch(self, call :ChatCompletionMessageFunctionToolCall) -> SandboxResult|ToolError:
        """Validate model-supplied arguments before crossing the sandbox boundary."""
        if call.function.name not in {'python', 'bash'}:
            return ToolError(error='Unknown tool')
        try:
            args = (BashArguments if call.function.name == 'bash' else PythonArguments).model_validate_json(call.function.arguments)
        except ValidationError:
            return ToolError(error='Expected valid JSON with string code and optional string stdin; no extra arguments'
                if call.function.name == 'bash' else 'Expected valid JSON with exactly one string argument: code')
        try:
            self.sandbox.validate_code(args.code)
            if isinstance(args, BashArguments):
                self.sandbox.validate_stdin(args.stdin)
        except ValueError as ex:
            return ToolError(error=str(ex))
        return self.sandbox.run_bash(args.code, args.stdin) if isinstance(args, BashArguments) else self.sandbox.run_py(args.code)

    def close(self) -> None:
        if not self._closed:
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

    Failed turns leave history unchanged. Workspace writes already made by a tool
    survive both failed turns and ``reset()``.
    """

    def __init__(self, *, client :Agent, system_prompt :str):
        self.client = client
        self.system_prompt = system_prompt
        self._workspace_instructions = ''
        if not client.config.no_tools:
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
        self.reset()

    @property
    def messages(self) -> list[ChatCompletionMessageParam]:
        """Return a snapshot so callers cannot corrupt the live conversation."""
        return deepcopy(self._messages)

    def reset(self) -> None:
        """Clear conversation history, retaining the system prompt and workspace instructions."""
        self._messages = [{'role': 'system', 'content': self.system_prompt}]
        if self._workspace_instructions.strip():
            self._messages.append({
                'role': 'user',
                'content': f"# AGENTS.md instructions for /work\n\n<INSTRUCTIONS>\n{self._workspace_instructions}\n</INSTRUCTIONS>",
            })

    def _append_intermediate(self, messages :list[ChatCompletionMessageParam],
            *new_messages :ChatCompletionUserMessageParam|ChatCompletionAssistantMessageParam) -> None:
        for message in new_messages:
            messages.append(message)
            content = message.get('content')
            if self.client.config.print_intermediate and message['role'] == 'user' and isinstance(content, str) and content:
                cprint('### Prompt', 'cyan', attrs=['bold'])
                cprint(content, 'cyan', end='' if content.endswith('\n') else '\n')

    def _complete(self, messages :list[ChatCompletionMessageParam], response_format :ResponseFormatInput,
            *, formatting :bool = False) -> ChatCompletion:
        no_tools = formatting or self.client.config.no_tools
        tools = omit if no_tools else [STRICT_PYTHON_TOOL, STRICT_BASH_TOOL] if isinstance(response_format, type) else [PYTHON_TOOL, BASH_TOOL]
        include_format = no_tools or (isinstance(response_format, dict) and response_format['type'] == 'text')
        extra_body = None if self.client.config.llm.reasoning_budget is None else {
            'reasoning_budget_tokens': self.client.config.llm.reasoning_budget,
            # End reasoning explicitly so it does not continue in the answer channel after the budget is exhausted.
            'reasoning_budget_message': '\nI have checked enough. I will now provide only the requested final answer.\n',
        }
        try:
            if not self.client.config.print_intermediate:
                if isinstance(response_format, type):
                    return self.client.client.chat.completions.parse(
                        model=self.client.config.llm.model, messages=messages, tools=tools,
                        reasoning_effort=self.client.config.llm.reasoning_effort or omit,
                        max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                        response_format=response_format if include_format else omit, tool_choice='none' if no_tools else omit,
                    )
                return self.client.client.chat.completions.create(
                    model=self.client.config.llm.model, messages=messages, tools=tools,
                    reasoning_effort=self.client.config.llm.reasoning_effort or omit,
                    max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                    response_format=response_format if include_format else omit, tool_choice='none' if no_tools else omit,
                )
            output = _CompletionOutput()
            try:
                with self.client.client.chat.completions.create(
                    model=self.client.config.llm.model, messages=messages, tools=tools,
                    reasoning_effort=self.client.config.llm.reasoning_effort or omit, stream=True,
                    max_tokens=self.client.config.llm.max_tokens or omit, extra_body=extra_body,
                    response_format=type_to_response_format_param(response_format) if include_format else omit,
                    tool_choice='none' if no_tools else omit,
                ) as raw_stream:
                    if raw_stream.response.headers.get('content-type', '').split(';')[0].strip().lower() == 'application/json':
                        # Some compatible servers ignore stream=True. Parse the same response, without issuing another request.
                        response = parse_chat_completion(
                            chat_completion=ChatCompletion.model_validate_json(raw_stream.response.read()),
                            response_format=response_format if include_format else omit, input_tools=tools,
                        )
                        if len(response.choices) == 1:
                            output.write(getattr(response.choices[0].message, 'reasoning_content', None), reasoning=True)
                    else:
                        stream = ChatCompletionStream(
                            raw_stream=raw_stream, response_format=response_format if include_format else omit, input_tools=tools,
                        )
                        for event in stream:
                            if event.type == 'chunk':
                                for choice in event.chunk.choices:
                                    if not choice.index:
                                        # This extension is used by llama.cpp/LiteLLM and is absent on other backends.
                                        output.write(getattr(choice.delta, 'reasoning_content', None), reasoning=True)
                                        output.write(choice.delta.content)
                                        output.write(choice.delta.refusal, refusal=True)
                        response = stream.get_final_completion()
                    if len(response.choices) == 1:
                        output.finish(response.choices[0].message)
                    return response
            finally:
                # End the streamed line even when the request fails or is interrupted.
                output.end_line()
        except LengthFinishReasonError as ex:
            raise AgentError('Incomplete completion: length') from ex
        except ContentFilterFinishReasonError as ex:
            raise AgentError('Incomplete completion: content_filter') from ex

    @overload
    def run[ResponseT :BaseModel](self, prompt :str, *, response_format :type[ResponseT]) -> ResponseT: ...

    @overload
    def run(self, prompt :str, *, response_format :ResponseFormat|Omit = omit) -> str: ...

    # Keep turn validation, history updates, and tool dispatch together despite their combined local-variable count.
    def run(self, prompt :str, *, response_format :ResponseFormatInput = omit) -> str|BaseModel:  # pylint: disable=too-many-locals
        """Run a turn; a Pydantic response class returns its parsed instance, otherwise return text."""
        if self.client.closed:
            raise RuntimeError('Agent is closed')
        messages = self.messages
        messages.append({'role': 'user', 'content': prompt})
        calls_used = 0
        formatting = False
        needs_formatting = not self.client.config.no_tools and not isinstance(response_format, Omit) and not (
            isinstance(response_format, dict) and response_format['type'] == 'text')
        if schema_hint := (None if self.client.config.no_tools else _schema_hint(response_format)):
            self._append_intermediate(messages, {'role': 'user', 'content': schema_hint})

        for _ in range(self.client.config.max_steps):
            response = self._complete(messages, response_format, formatting=formatting)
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
                    self._append_intermediate(messages, assistant, {
                        'role': 'user',
                        'content': (
                            'Convert the completed answer to the requested JSON format without changing its meaning.' if schema_hint
                            else 'Convert the completed answer to JSON format without changing its meaning.'
                        ),
                    })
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
                return parsed

            if self.client.config.no_tools or formatting:
                raise AgentError('Model requested tools while tools are disabled' if self.client.config.no_tools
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
            self._append_intermediate(messages, assistant)
            for call in calls:
                calls_used += 1
                if self.client.config.print_intermediate:
                    cprint(f"### Tool call: {call.function.name} ({call.id})", 'light_magenta', attrs=['bold'])
                    try:
                        args = (BashArguments if call.function.name == 'bash' else PythonArguments).model_validate_json(call.function.arguments)
                    except ValidationError:
                        args = None
                    cprint(args.code if args is not None else call.function.arguments, 'light_magenta')
                    if isinstance(args, BashArguments) and args.stdin:
                        cprint('### Stdin', 'light_magenta', attrs=['bold'])
                        cprint(args.stdin, 'light_magenta')
                result = self.client.dispatch(call)
                if self.client.config.print_intermediate:
                    _print_tool_result(call.id, result)
                messages.append({
                    'role': 'tool', 'tool_call_id': call.id,
                    'content': result.model_dump_json(),
                })

        raise AgentError('Agent did not finish within the step limit')
