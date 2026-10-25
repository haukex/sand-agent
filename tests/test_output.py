from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, override
import unittest
from unittest.mock import patch

import httpx2
from openai import OpenAI
from termcolor import can_colorize

from sb_py_agent import Agent, AgentConfig, AgentError, SandboxConfig, SandboxResult
from .test_agent import RESULT, completion, tool_call


def stream_response(*deltas :dict[str, object], finish_reason :str = 'stop') -> httpx2.Response:
    choices :list[dict[str, object]] = [
        {'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None},
    ]
    choices.extend({'index': 0, 'delta': delta, 'finish_reason': None} for delta in deltas)
    choices.append({'index': 0, 'delta': {}, 'finish_reason': finish_reason})
    chunks = [{
        'id': 'completion-1', 'created': 0, 'model': 'test-model', 'object': 'chat.completion.chunk', 'choices': [choice],
    } for choice in choices]
    # An empty choices list is legitimate in a final usage chunk.
    chunks.append({'id': 'completion-1', 'created': 0, 'model': 'test-model', 'object': 'chat.completion.chunk', 'choices': []})
    data = ''.join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + 'data: [DONE]\n\n'
    return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=data.encode('utf-8'))


class InterruptedStream(httpx2.SyncByteStream):
    def __init__(self, data :bytes):
        self.data = data
        self.closed = False

    @override
    def __iter__(self) -> Iterator[bytes]:
        yield self.data
        raise RuntimeError('stream failed')

    @override
    def close(self) -> None:
        self.closed = True


class OutputTests(unittest.TestCase):
    """Exercise the real SDK's SSE parsing and request serialization without a server."""

    def setUp(self) -> None:
        # Pylint does not recognize that enterContext registers cleanup for the temporary directory.
        self.workdir = Path(self.enterContext(TemporaryDirectory()))  # pylint: disable=consider-using-with
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.requests :list[httpx2.Request] = []
        self.responses :list[httpx2.Response] = []
        def respond(request :httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            return self.responses.pop(0)
        self.client = OpenAI(api_key='test-key', max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))
        self.addCleanup(self.client.close)
        self.agent = Agent(AgentConfig(
            print_thinking=True, print_tool_calls=True, sandbox=SandboxConfig(workdir=self.workdir),
        ), client=self.client)
        self.run_tool = self.enterContext(patch.object(self.agent.sandbox, 'run_py', return_value=RESULT))

    def test_both_tool_schemas_are_sent(self) -> None:
        for thinking in (False, True):
            with self.subTest(print_thinking=thinking):
                agent = Agent(AgentConfig(print_thinking=thinking), client=self.client, sandbox=self.agent.sandbox)
                self.responses.append(stream_response({'content': 'answer'}) if thinking else
                    httpx2.Response(200, json=completion('answer').model_dump()))
                self.assertEqual(agent.ask('question'), 'answer')
                tools = json.loads(self.requests[-1].content)['tools']
                self.assertEqual([tool['function']['name'] for tool in tools], ['python', 'bash'])
                for tool in tools:
                    self.assertEqual(tool['function']['parameters']['properties']['code']['type'], 'string')
                    self.assertFalse(tool['function']['parameters']['additionalProperties'])
                self.assertEqual(tools[0]['function']['parameters']['required'], ['code'])
                self.assertNotIn('stdin', tools[0]['function']['parameters']['properties'])
                self.assertEqual(tools[1]['function']['parameters']['required'], ['code'])
                self.assertEqual(tools[1]['function']['parameters']['properties']['stdin']['default'], '')
                self.assertIn('set -euo pipefail', tools[1]['function']['description'])

    def test_bash_code_and_stdin_are_printed(self) -> None:
        for stdin in (None, '', 'literal $text\n'):
            with self.subTest(stdin=stdin):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.responses.extend([
                    stream_response({'tool_calls': [{'index': 0, **tool_call('cat >x.txt', name='bash', stdin=stdin).model_dump()}]},
                        finish_reason='tool_calls'), stream_response({'content': 'done'}),
                ])
                with patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT) as run_bash:
                    self.assertEqual(self.agent.ask('write a file'), 'done')
                run_bash.assert_called_once_with('cat >x.txt', stdin or '')
                self.assertIn('### Tool call: bash (call-1)\ncat >x.txt\n', self.stderr.getvalue())
                self.assertEqual('### Stdin\n' in self.stderr.getvalue(), bool(stdin))
                if stdin:
                    self.assertIn(stdin, self.stderr.getvalue())

    def test_workspace_instructions_are_sent_before_the_task(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Keep workspace changes small.\n', encoding='utf-8')
        for thinking in (False, True):
            with self.subTest(print_thinking=thinking):
                self.responses.append(stream_response({'content': 'answer'}) if thinking else
                    httpx2.Response(200, json=completion('answer').model_dump()))
                agent = Agent(AgentConfig(print_thinking=thinking), client=self.client, sandbox=self.agent.sandbox)
                self.assertEqual(agent.ask('question'), 'answer')
                sent = json.loads(self.requests[-1].content)['messages']
                self.assertEqual([message['role'] for message in sent], ['system', 'user', 'user'])
                self.assertIn('AGENTS.md instructions for /work', sent[1]['content'])
                self.assertIn('Keep workspace changes small.\n', sent[1]['content'])
                self.assertEqual(sent[2]['content'], 'question')

    def test_streamed_reasoning_and_fragmented_tool_calls(self) -> None:
        arguments = tool_call().function.arguments
        first_response = stream_response(
            {'reasoning_content': 'I will '}, {'reasoning_content': 'calculate.'},
            {'tool_calls': [{'index': 0, 'id': 'call-1', 'type': 'function', 'function': {
                'name': 'python', 'arguments': arguments[:8],
            }}]},
            {'tool_calls': [{'index': 1, **tool_call('print("é")', call_id='call-2').model_dump()}]},
            {'tool_calls': [{'index': 0, 'function': {'arguments': arguments[8:]}}]},
            finish_reason='tool_calls',
        )
        final_response = stream_response({'reasoning_content': 'Now summarize.'}, {'content': 'The answer '}, {'content': 'is 42.'})
        self.responses.extend([first_response, final_response])
        def execute(code :str) -> SandboxResult:
            # Reasoning and the complete code must be visible before execution begins.
            self.assertIn('I will calculate.', self.stderr.getvalue())
            self.assertIn(f"\n{code}\n", self.stderr.getvalue())
            return RESULT
        self.run_tool.side_effect = execute
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('calculate'), 'The answer is 42.')
        output = self.stderr.getvalue()
        self.assertEqual(output.count('### Reasoning\n'), 2)
        self.assertEqual(output.count('### Tool call:'), 2)
        self.assertEqual(output.count('### Tool result:'), 2)
        self.assertIn('I will calculate.\n### Tool call: python (call-1)\nprint(42)', output)
        self.assertIn('Now summarize.\n', output)
        self.assertIn('### Tool result: call-1\n42\n### Tool call: python (call-2)', output)
        for field in ('exit_code', 'timed_out', 'output_limit_exceeded', 'oom_killed'):
            self.assertNotIn(field, output)
        self.assertNotIn('The answer is 42.', output)
        self.assertEqual(self.stdout.getvalue(), '')
        self.assertEqual(self.run_tool.call_count, 2)
        sent = json.loads(self.requests[1].content)
        self.assertTrue(sent['stream'])
        self.assertEqual(sent['messages'][2]['tool_calls'][0]['function']['arguments'], arguments)
        self.assertEqual([message['role'] for message in sent['messages']], ['system', 'user', 'assistant', 'tool', 'tool'])
        self.assertEqual(json.loads(sent['messages'][3]['content']), RESULT.model_dump())
        self.assertTrue(first_response.is_closed)
        self.assertTrue(final_response.is_closed)

    def test_server_without_reasoning_and_non_string_extensions(self) -> None:
        self.responses.append(stream_response(
            {'reasoning_content': None}, {'reasoning_content': 123}, {'reasoning_content': ''}, {'content': 'answer'},
        ))
        self.assertEqual(self.agent.ask('question'), 'answer')
        self.assertEqual(self.stderr.getvalue(), '')

    def test_reasoning_without_tool_output(self) -> None:
        self.responses.extend([
            stream_response({'reasoning_content': 'Thinking'}, {'tool_calls': [{'index': 0, **tool_call().model_dump()}]},
                finish_reason='tool_calls'),
            stream_response({'content': 'done'}),
        ])
        agent = Agent(AgentConfig(print_thinking=True), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question'), 'done')
        self.assertEqual(self.stderr.getvalue(), '### Reasoning\nThinking\n')
        self.run_tool.assert_called_once_with('print(42)')

    def test_tool_output_without_streaming_and_invalid_arguments(self) -> None:
        call = tool_call()
        call.function.arguments = 'invalid JSON'
        self.responses.extend([
            httpx2.Response(200, json=completion(calls=[call]).model_dump()),
            httpx2.Response(200, json=completion('recovered').model_dump()),
        ])
        agent = Agent(AgentConfig(print_tool_calls=True), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question'), 'recovered')
        output = self.stderr.getvalue()
        self.assertIn('### Tool call: python (call-1)\ninvalid JSON\n', output)
        self.assertIn('### Tool result: call-1\n{"error":', output)
        self.assertNotIn('### Reasoning', output)
        self.assertFalse(json.loads(self.requests[0].content).get('stream', False))
        self.run_tool.assert_not_called()

    def test_tool_output_error_fields_are_red(self) -> None:
        result = SandboxResult(
            output='données\nsecond line\t"quoted"', exit_code=137,
            timed_out=True, output_limit_exceeded=True, oom_killed=True,
        )
        self.run_tool.return_value = result
        self.responses.extend([
            httpx2.Response(200, json=completion(calls=[tool_call()]).model_dump()),
            httpx2.Response(200, json=completion('done').model_dump()),
        ])
        agent = Agent(AgentConfig(print_tool_calls=True), client=self.client, sandbox=self.agent.sandbox)
        # termcolor caches environment detection; restore it after testing forced colors.
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        with patch.dict('os.environ', {'FORCE_COLOR': '1'}, clear=True):
            self.assertEqual(agent.ask('question'), 'done')
        output = self.stderr.getvalue()
        self.assertIn('données\nsecond line\t"quoted"\x1b[0m\n\x1b[31mexit_code: 137\x1b[0m\n', output)
        for field in ('timed_out', 'output_limit_exceeded', 'oom_killed'):
            self.assertIn(f"\x1b[31m{field}: True\x1b[0m\n", output)
        self.assertEqual(json.loads(json.loads(self.requests[1].content)['messages'][3]['content']), result.model_dump())
        self.assertEqual(self.stdout.getvalue(), '')

    def test_empty_tool_output_omits_success_fields(self) -> None:
        self.run_tool.return_value = RESULT.model_copy(update={'output': ''})
        self.responses.extend([
            httpx2.Response(200, json=completion(calls=[tool_call()]).model_dump()),
            httpx2.Response(200, json=completion('done').model_dump()),
        ])
        agent = Agent(AgentConfig(print_tool_calls=True), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question'), 'done')
        self.assertEqual(self.stderr.getvalue(), '### Tool call: python (call-1)\nprint(42)\n### Tool result: call-1\n')

    def test_default_output_is_quiet(self) -> None:
        self.responses.extend([
            httpx2.Response(200, json=completion(calls=[tool_call()]).model_dump()),
            httpx2.Response(200, json=completion('done').model_dump()),
        ])
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question'), 'done')
        self.assertEqual(self.stderr.getvalue(), '')
        self.assertEqual(self.stdout.getvalue(), '')
        self.run_tool.assert_called_once()

    def test_backend_metadata_survives_tool_calls_and_later_turns(self) -> None:
        call = tool_call().model_dump()
        call['extra_content'] = {'google': {'thought_signature': 'opaque:+/='}}
        call['function']['provider_state'] = {'values': [None, True, 42, 'é']}
        assistant = {
            'role': 'assistant', 'content': 'working', 'refusal': None, 'tool_calls': [call],
            'reasoning_content': 'I will calculate.', 'provider_state': {'token': 'opaque'},
        }
        final = {'role': 'assistant', 'content': 'done', 'refusal': None, 'reasoning_content': '', 'provider_state': None}
        for thinking in (False, True):
            with self.subTest(print_thinking=thinking):
                self.responses.clear()
                if thinking:
                    self.responses.extend([
                        stream_response(
                            {'reasoning_content': 'I will '},
                            {'content': 'working', 'reasoning_content': 'calculate.', 'provider_state': {'token': 'opaque'},
                             'tool_calls': [{'index': 0, **call}]},
                            finish_reason='tool_calls',
                        ),
                        stream_response({'content': 'done', 'reasoning_content': '', 'provider_state': None}),
                        stream_response({'content': 'follow-up'}),
                    ])
                else:
                    for message, finish_reason in ((assistant, 'tool_calls'), (final, 'stop')):
                        response = completion().model_dump()
                        response['choices'][0].update(message={**message, 'annotations': []}, finish_reason=finish_reason)
                        self.responses.append(httpx2.Response(200, json=response))
                    self.responses.append(httpx2.Response(200, json=completion('follow-up').model_dump()))
                agent = Agent(AgentConfig(print_thinking=thinking), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                self.assertEqual(chat.run('calculate'), 'done')
                self.assertEqual(json.loads(self.requests[-1].content)['messages'][2], assistant)
                self.assertEqual(chat.messages[2], assistant)
                self.assertEqual(chat.messages[4], final)
                self.assertEqual(chat.run('another question'), 'follow-up')
                sent = json.loads(self.requests[-1].content)['messages']
                self.assertEqual(sent[2], assistant)
                self.assertEqual(sent[4], final)

    def test_incomplete_completions_raise_agent_error_with_or_without_reasoning(self) -> None:
        finish_reason :Literal['length', 'content_filter']
        for finish_reason in ('length', 'content_filter'):
            for thinking in (False, True):
                with self.subTest(finish_reason=finish_reason, print_thinking=thinking):
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    incomplete = completion(calls=[tool_call()])
                    incomplete.choices[0].finish_reason = finish_reason
                    response = stream_response(
                        {'reasoning_content': 'partial'}, {'tool_calls': [{'index': 0, **tool_call().model_dump()}]},
                        finish_reason=finish_reason,
                    ) if thinking else httpx2.Response(200, json=incomplete.model_dump())
                    self.responses.append(response)
                    agent = Agent(AgentConfig(print_thinking=thinking), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    with self.assertRaisesRegex(AgentError, f"^Incomplete completion: {finish_reason}$"):
                        chat.run('question')
                    self.assertEqual(chat.messages, before)
                    self.assertTrue(response.is_closed)
                    self.assertEqual(self.stderr.getvalue(), '### Reasoning\npartial\n' if thinking else '')
        self.run_tool.assert_not_called()

    def test_stream_failure_closes_response_and_ends_reasoning_line(self) -> None:
        stream = InterruptedStream(stream_response({'reasoning_content': 'partial'}).content.removesuffix(b'data: [DONE]\n\n'))
        response = httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=stream)
        self.responses.append(response)
        chat = self.agent.new_chat()
        before = chat.messages
        with self.assertRaisesRegex(RuntimeError, 'stream failed'):
            chat.run('question')
        self.assertEqual(chat.messages, before)
        self.assertEqual(self.stderr.getvalue(), '### Reasoning\npartial\n')
        self.assertTrue(stream.closed)
        self.assertTrue(response.is_closed)
