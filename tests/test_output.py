from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import override
import unittest
from unittest.mock import patch

import httpx2
from openai import OpenAI
from openai.types.chat import ChatCompletion
from openai.types.chat.completion_create_params import ResponseFormat

from sand_agent import Agent, AgentConfig, SandboxConfig
from .test_agent import RESULT, completion, tool_call

# spell: ignore mexit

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


class OutputFixture(unittest.TestCase):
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
            sandbox=SandboxConfig(workdir=self.workdir),
        ), client=self.client)
        self.run_tool = self.enterContext(patch.object(self.agent.sandbox, 'run_py', return_value=RESULT))

    def queue(self, intermediate :bool, *responses :ChatCompletion) -> None:
        for response in responses:
            if intermediate:
                choice = response.choices[0]
                delta = choice.message.model_dump(exclude={'tool_calls', 'role'}, exclude_unset=True)
                if choice.message.tool_calls:
                    delta['tool_calls'] = [
                        {'index': index, **call.model_dump(exclude_unset=True)} for index, call in enumerate(choice.message.tool_calls)
                    ]
                self.responses.append(stream_response(delta, finish_reason=choice.finish_reason))
            else:
                self.responses.append(httpx2.Response(200, json=response.model_dump()))


class OutputTests(OutputFixture):

    def test_both_tool_schemas_are_sent(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                self.responses.append(stream_response({'content': 'answer'}) if intermediate else
                    httpx2.Response(200, json=completion('answer').model_dump()))
                self.assertEqual(agent.ask('question', stream=intermediate), 'answer')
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

    def test_response_format_is_used_only_for_the_final_answer(self) -> None:
        formats :list[tuple[ResponseFormat, bool]] = [
            ({'type': 'text'}, False), ({'type': 'json_object'}, False),
            ({'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': 'object'}}}, False),
            ({'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': ['object', 'array']}}}, False),
            ({'type': 'json_schema', 'json_schema': {
                'name': 'answer', 'strict': True, 'schema': {
                    'type': 'object', 'properties': {'answer': {'type': 'integer'}}, 'required': ['answer'], 'additionalProperties': False,
                },
            }}, True),
        ]
        for intermediate in (False, True):
            for response_format, has_schema_hint in formats:
                with self.subTest(streaming=intermediate, response_format=response_format):
                    self.requests.clear()
                    draft = '{"answer":42}' if response_format['type'] == 'text' else 'The answer is 42.'
                    if intermediate:
                        self.responses.extend([
                            stream_response({'tool_calls': [{'index': 0, **tool_call().model_dump()}]}, finish_reason='tool_calls'),
                            stream_response({'content': draft}),
                        ])
                        if response_format['type'] != 'text':
                            self.responses.append(stream_response({'content': '{"answer":42}'}))
                        self.responses.append(stream_response({'content': 'plain answer'}))
                    else:
                        self.responses.extend(httpx2.Response(200, json=response.model_dump()) for response in (
                            completion(calls=[tool_call()]), completion(draft),
                        ))
                        if response_format['type'] != 'text':
                            self.responses.append(httpx2.Response(200, json=completion('{"answer":42}').model_dump()))
                        self.responses.append(httpx2.Response(200, json=completion('plain answer').model_dump()))
                    agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    self.assertEqual(chat.run('Answer as JSON', response_format=response_format, stream=intermediate), '{"answer":42}')
                    self.assertEqual(len(self.requests), 2 if response_format['type'] == 'text' else 3)
                    first_messages = json.loads(self.requests[0].content)['messages']
                    self.assertEqual(len(first_messages), 3 if has_schema_hint else 2)
                    self.assertEqual(first_messages[1], {'role': 'user', 'content': 'Answer as JSON'})
                    if has_schema_hint:
                        self.assertIn('"answer"', first_messages[2]['content'])
                    for request in self.requests[:2]:
                        body = json.loads(request.content)
                        self.assertIn('tools', body)
                        if response_format['type'] == 'text':
                            self.assertEqual(body['response_format'], response_format)
                        else:
                            self.assertNotIn('response_format', body)
                    final_request = json.loads(self.requests[-1].content)
                    self.assertEqual(final_request['response_format'], response_format)
                    if response_format['type'] != 'text':
                        self.assertNotIn('tools', final_request)
                        self.assertEqual(final_request['tool_choice'], 'none')
                        self.assertEqual(final_request['messages'][-1]['content'],
                            'Convert the completed answer to the requested JSON format without changing its meaning.' if has_schema_hint
                            else 'Convert the completed answer to JSON format without changing its meaning.')
                    self.assertEqual(chat.messages[-1].get('content'), '{"answer":42}')
                    self.assertEqual(chat.run('Now answer normally', stream=intermediate), 'plain answer')
                    self.assertNotIn('response_format', json.loads(self.requests[-1].content))

    def test_ask_forwards_response_format(self) -> None:
        self.responses.append(httpx2.Response(200, json=completion('The answer is 42.').model_dump()))
        self.responses.append(httpx2.Response(200, json=completion('{"answer":42}').model_dump()))
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('Answer as JSON', response_format={'type': 'json_object'}), '{"answer":42}')
        self.assertEqual(json.loads(self.requests[-1].content)['response_format'], {'type': 'json_object'})

    def test_workspace_instructions_are_sent_before_the_task(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Keep workspace changes small.\n', encoding='utf-8')
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.responses.append(stream_response({'content': 'answer'}) if intermediate else
                    httpx2.Response(200, json=completion('answer').model_dump()))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                self.assertEqual(agent.ask('question', stream=intermediate), 'answer')
                sent = json.loads(self.requests[-1].content)['messages']
                self.assertEqual([message['role'] for message in sent], ['system', 'user', 'user'])
                self.assertIn('Workspace instructions for /work', sent[1]['content'])
                self.assertIn('Keep workspace changes small.\n', sent[1]['content'])
                self.assertEqual(sent[2]['content'], 'question')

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
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.responses.clear()
                if intermediate:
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
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                self.assertEqual(chat.run('calculate', stream=intermediate), 'done')
                self.assertEqual(json.loads(self.requests[-1].content)['messages'][2], assistant)
                self.assertEqual(chat.messages[2], assistant)
                self.assertEqual(chat.messages[4], final)
                self.assertEqual(chat.run('another question', stream=intermediate), 'follow-up')
                sent = json.loads(self.requests[-1].content)['messages']
                self.assertEqual(sent[2], assistant)
                self.assertEqual(sent[4], final)
