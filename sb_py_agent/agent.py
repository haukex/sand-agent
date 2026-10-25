"""A synchronous, stateful Chat Completions agent with sandboxed Python and Bash tools."""

from copy import deepcopy
import os
import stat
import sys
from types import TracebackType
from typing import Self

from openai import ContentFilterFinishReasonError, LengthFinishReasonError, OpenAI
from openai.types.chat import (
    ChatCompletion, ChatCompletionAssistantMessageParam, ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam, ChatCompletionToolParam,
)
from pydantic import BaseModel, ConfigDict, ValidationError
from termcolor import cprint

from .config import AgentConfig
from .sandbox_runner import SandboxResult, SandboxRunner

# spell: ignore NONBLOCK RDONLY cprint fstat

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
            'Optional stdin is literal text followed by EOF. Use set -euo pipefail for substantial scripts. No external network.',
        'parameters': BashArguments.model_json_schema(),
    },
}


class ToolError(BaseModel):
    """A rejected tool call; no sandbox process was started."""

    model_config = ConfigDict(extra='forbid', strict=True)

    error :str


class AgentError(RuntimeError):
    """The model returned an incomplete response or exceeded a turn's budget."""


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

    def ask(self, prompt :str) -> str:
        """Run a single turn in a fresh conversation."""
        return self.new_chat().run(prompt)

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
        return SandboxResult.model_validate(self.sandbox.run_bash(args.code, args.stdin) if isinstance(args, BashArguments)
            else self.sandbox.run_py(args.code))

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

    def _complete(self, messages :list[ChatCompletionMessageParam]) -> ChatCompletion:
        if not self.client.config.print_thinking:
            return self.client.client.chat.completions.create(
                model=self.client.config.llm.model, messages=messages, tools=[PYTHON_TOOL, BASH_TOOL],
            )
        reasoning_seen = False
        try:
            with self.client.client.chat.completions.stream(
                model=self.client.config.llm.model, messages=messages, tools=[PYTHON_TOOL, BASH_TOOL],
            ) as stream:
                for event in stream:
                    if event.type == 'chunk':
                        for choice in event.chunk.choices:
                            # Some compatible servers expose this extension; it is absent on other backends.
                            reasoning = getattr(choice.delta, 'reasoning_content', None)
                            if isinstance(reasoning, str) and reasoning:
                                if not reasoning_seen:
                                    cprint('### Reasoning', 'dark_grey', attrs=['bold'], file=sys.stderr, flush=True)
                                    reasoning_seen = True
                                cprint(reasoning, 'dark_grey', end='', file=sys.stderr, flush=True)
                return stream.get_final_completion()
        except LengthFinishReasonError as ex:
            raise AgentError('Incomplete completion: length') from ex
        except ContentFilterFinishReasonError as ex:
            raise AgentError('Incomplete completion: content_filter') from ex
        finally:
            # End the streamed line even when the request fails or is interrupted.
            if reasoning_seen:
                print(file=sys.stderr, flush=True)

    def run(self, prompt :str) -> str:
        """Append a user turn and run tools until the model returns its final text."""
        if self.client.closed:
            raise RuntimeError('Agent is closed')
        messages = self.messages
        messages.append({'role': 'user', 'content': prompt})
        calls_used = 0

        for _ in range(self.client.config.max_steps):
            response = self._complete(messages)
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
                messages.append(assistant)
                self._messages = messages
                return content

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
                if self.client.config.print_tool_calls:
                    cprint(f"### Tool call: {call.function.name} ({call.id})", 'yellow', attrs=['bold'], file=sys.stderr, flush=True)
                    try:
                        args = (BashArguments if call.function.name == 'bash' else PythonArguments).model_validate_json(call.function.arguments)
                    except ValidationError:
                        args = None
                    cprint(args.code if args is not None else call.function.arguments, 'cyan', file=sys.stderr, flush=True)
                    if isinstance(args, BashArguments) and args.stdin:
                        cprint(f"### Stdin\n{args.stdin}", 'cyan', file=sys.stderr, flush=True)
                result = self.client.dispatch(call)
                if self.client.config.print_tool_calls:
                    cprint(f"### Tool result: {call.id}", 'magenta', file=sys.stderr, flush=True)
                    if isinstance(result, ToolError):
                        cprint(result.model_dump_json(), 'magenta', file=sys.stderr, flush=True)
                    elif result.output:
                        cprint(result.output, 'magenta', end='' if result.output.endswith('\n') else '\n', file=sys.stderr, flush=True)
                    for field, value in result.model_dump(exclude={'output', 'error'}).items():
                        if value:
                            cprint(f"{field}: {value}", 'red', file=sys.stderr, flush=True)
                messages.append({
                    'role': 'tool', 'tool_call_id': call.id,
                    'content': result.model_dump_json(),
                })

        raise AgentError('Agent did not finish within the step limit')
