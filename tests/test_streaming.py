from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import select
from typing import Literal
from unittest.mock import patch

import httpx2
from openai.lib.streaming.chat import ChatCompletionStream
from termcolor import can_colorize

from sand_agent import Agent, AgentError
from sand_agent.cli import main
from .test_agent import RESULT, completion
from .test_console_output import ConsoleOutputFixture
from .test_output import stream_response

# spell: ignore mpartial

class StreamingOutputTests(ConsoleOutputFixture):

    def test_response_is_printed_and_flushed_before_the_next_chunk(self) -> None:
        packets = stream_response({'reasoning_content': 'Thinking'}, {'content': 'The answer '}, {'content': 'is é.\n'}).content.split(b'\n\n')
        def generate() -> Iterator[bytes]:
            yield b'\n\n'.join(packets[:3]) + b'\n\n'
            self.assertEqual(self.stderr.getvalue(), '### Reasoning\nThinking\n### Assistant\nThe answer ')
            self.assertTrue(flush.called)
            self.assertEqual(self.stdout.getvalue(), '')
            yield packets[3] + b'\n\n'
            self.assertEqual(self.stderr.getvalue(), '### Reasoning\nThinking\n### Assistant\nThe answer is é.\n')
            yield b'\n\n'.join(packets[4:])
        response = httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=generate())
        self.responses.append(response)
        with patch.object(self.stderr, 'flush', wraps=self.stderr.flush) as flush:
            self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'The answer is é.\n')
        self.assertEqual(self.stderr.getvalue().count('The answer is é.'), 1)
        self.assertNotIn('CORRECTION', self.stderr.getvalue())
        self.assertTrue(response.is_closed)

    def test_interleaved_sections_preserve_response_whitespace(self) -> None:
        self.responses.append(stream_response(
            {'reasoning_content': 'First thought\n'}, {'content': ' \nA'},
            {'reasoning_content': 'Second thought'}, {'content': 'B\n'},
        ))
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('question', on_message=self.renderer), ' \nAB\n')
        self.assertEqual(chat.messages[-1].get('content'), ' \nAB\n')
        self.assertEqual(self.stderr.getvalue(),
            '### Reasoning\nFirst thought\n### Assistant\n \nA\n### Reasoning\nSecond thought\n### Assistant\nB\n')

    def test_mismatch_prints_bright_red_marker_and_bright_yellow_completed_text(self) -> None:
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        for final in ('corrected\n', '', 'partial '):
            with self.subTest(final=final), patch.dict('os.environ', {'FORCE_COLOR': '1'}, clear=True):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.responses.append(stream_response({'content': 'partial'}))
                chat = self.agent.new_chat()
                with patch.object(ChatCompletionStream, 'get_final_completion', return_value=completion(final)):
                    self.assertEqual(chat.run('question', on_message=self.renderer), final)
                self.assertEqual(chat.messages[-1].get('content'), final)
                self.assertIn('\x1b[92mpartial\x1b[0m\n\x1b[91mCORRECTION\x1b[0m\n', self.stderr.getvalue())
                self.assertTrue(self.stderr.getvalue().endswith(f"\x1b[93m{final}\x1b[0m" + ('' if final.endswith('\n') else '\n')))
                self.assertEqual(self.stdout.getvalue(), '')

    def test_completed_response_without_text_deltas_is_displayed(self) -> None:
        self.responses.append(stream_response({'reasoning_content': 'Thinking'}))
        with patch.object(ChatCompletionStream, 'get_final_completion', return_value=completion('answer')):
            self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'answer')
        self.assertEqual(self.stderr.getvalue(), '### Reasoning\nThinking\n### Assistant\nanswer\n')

    def test_streamed_refusal_is_displayed_once(self) -> None:
        self.responses.append(stream_response({'refusal': 'Cannot '}, {'refusal': 'comply.\n'}))
        self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'Cannot comply.\n')
        self.assertEqual(self.stderr.getvalue(), '### Assistant\nCannot comply.\n')

    def test_empty_response_does_not_print_a_heading(self) -> None:
        self.responses.append(stream_response({'content': None}, {'content': ''}))
        self.assertEqual(self.agent.ask('question', on_message=self.renderer), '')
        self.assertEqual(self.stderr.getvalue(), '')

    def test_json_instead_of_sse_is_displayed_without_another_request(self) -> None:
        response = completion('answer').model_dump()
        response['choices'][0]['message'].update(reasoning_content='Thinking', provider_state={'opaque': 42})
        transport = httpx2.Response(200, headers={'content-type': 'Application/JSON; charset=utf-8'}, json=response)
        self.responses.append(transport)
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('question', on_message=self.renderer), 'answer')
        self.assertEqual(self.stderr.getvalue(), '### Reasoning\nThinking\n### Assistant\nanswer\n')
        self.assertEqual(chat.messages[-1].get('provider_state'), {'opaque': 42})
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(json.loads(self.requests[0].content)['stream'])
        self.assertEqual(self.stdout.getvalue(), '')
        self.assertTrue(transport.is_closed)

    def test_json_fallback_handles_empty_responses_and_refusals(self) -> None:
        for refusal in (None, 'Cannot comply.'):
            with self.subTest(refusal=refusal):
                self.stderr.seek(0)
                self.stderr.truncate()
                response = completion()
                response.choices[0].message.refusal = refusal
                self.responses.append(httpx2.Response(200, json=response.model_dump()))
                self.assertEqual(self.agent.ask('question', on_message=self.renderer), refusal or '')
                self.assertEqual(self.stderr.getvalue(), '### Assistant\nCannot comply.\n' if refusal else '')

    def test_invalid_choice_counts_do_not_commit_history_or_merge_choices(self) -> None:
        for streaming in (False, True):
            for count in (0, 2):
                with self.subTest(streaming=streaming, count=count):
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    response = completion().model_dump()
                    response['choices'] = [
                        {'index': index, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': f"answer {index}"}}
                        for index in range(count)
                    ]
                    if streaming:
                        response.update(object='chat.completion.chunk', choices=[
                            {'index': index, 'finish_reason': 'stop', 'delta': {'role': 'assistant', 'content': f"answer {index}"}}
                            for index in range(count)
                        ])
                        transport = httpx2.Response(200, headers={'content-type': 'text/event-stream'},
                            content=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode('utf-8'))
                    else:
                        transport = httpx2.Response(200, json=response)
                    self.responses.append(transport)
                    chat = self.agent.new_chat()
                    before = chat.messages
                    with self.assertRaisesRegex(AgentError, '^Expected exactly one completion choice$'), self.renderer:
                        chat.run('question', on_message=self.renderer)
                    self.assertEqual(chat.messages, before)
                    self.assertEqual(self.stderr.getvalue(), '### Assistant\nanswer 0\n' if streaming and count else '')
                    self.assertTrue(transport.is_closed)

    def test_incomplete_text_is_terminated_without_committing_history(self) -> None:
        reason :Literal['length', 'content_filter']
        for reason in ('length', 'content_filter'):
            with self.subTest(reason=reason):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.responses.append(stream_response({'content': 'partial'}, finish_reason=reason))
                chat = self.agent.new_chat()
                before = chat.messages
                with self.assertRaisesRegex(AgentError, f"^Incomplete completion: {reason}$"), self.renderer:
                    chat.run('question', on_message=self.renderer)
                self.assertEqual(chat.messages, before)
                self.assertEqual(self.stderr.getvalue(), '### Assistant\npartial\n')

    def test_failure_and_interrupt_close_response_and_end_assistant_line(self) -> None:
        for error in (RuntimeError('stream failed'), KeyboardInterrupt()):
            with self.subTest(error=error):
                self.stderr.seek(0)
                self.stderr.truncate()
                def generate(failure :BaseException) -> Iterator[bytes]:
                    yield stream_response({'content': 'partial'}).content.removesuffix(b'data: [DONE]\n\n')
                    raise failure
                response = httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=generate(error))
                self.responses.append(response)
                chat = self.agent.new_chat()
                before = chat.messages
                with self.assertRaises(type(error)), self.renderer:
                    chat.run('question', on_message=self.renderer)
                self.assertEqual(chat.messages, before)
                self.assertEqual(self.stderr.getvalue(), '### Assistant\npartial\n')
                self.assertTrue(response.is_closed)


class StreamingCLIOutputTests(ConsoleOutputFixture):

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT))

    def test_shared_terminal_displays_streamed_or_fallback_answer_once(self) -> None:
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                self.responses.append(stream_response({'content': 'answer'}) if streaming else
                    httpx2.Response(200, json=completion('answer').model_dump()))
                agent = Agent(self.agent.config, client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                expected = ('Checking sandbox...\r\nSandbox ready.\r\n'
                            f"Sandbox image: {agent.config.sandbox.image}\r\nHost /work: {self.workdir.resolve()}\r\n"
                            f"Host /tmp: {chat.tmpdir.resolve()}\r\nTools: python, bash\r\n### Assistant\r\nanswer\r\n").encode('utf-8')
                master, slave = os.openpty()
                with (
                    os.fdopen(master, 'rb', buffering=0) as reader,
                    os.fdopen(slave, 'w', encoding='utf-8') as terminal,
                    redirect_stdout(terminal), redirect_stderr(terminal),
                    patch.dict('os.environ', {'NO_COLOR': '1'}, clear=True),
                    patch('sand_agent.cli.AgentConfig.from_file', return_value=self.agent.config),
                    patch('sand_agent.cli.Agent', return_value=agent),
                    patch.object(agent, 'new_chat', return_value=chat),
                    patch('sys.argv', ['sandy', '--verbose', 'question']),
                ):
                    main()
                    terminal.flush()
                    received = bytearray()
                    while len(received) < len(expected):
                        self.assertTrue(select.select([reader], [], [], 1)[0], 'Missing terminal output')
                        received.extend(os.read(reader.fileno(), 4096))
                    self.assertEqual(received, expected)

    def test_redirected_stdout_gets_final_answer_while_stderr_streams(self) -> None:
        self.responses.append(stream_response({'reasoning_content': 'Thinking'}, {'content': 'answer'}))
        chat = self.agent.new_chat()
        expected = ('Checking sandbox...\nSandbox ready.\n'
                    f"Sandbox image: {self.agent.config.sandbox.image}\nHost /work: {self.workdir.resolve()}\n"
                    f"Host /tmp: {chat.tmpdir.resolve()}\nTools: python, bash\n### Reasoning\nThinking\n### Assistant\nanswer\n")
        with (
            patch('sand_agent.cli.AgentConfig.from_file', return_value=self.agent.config),
            patch('sand_agent.cli.Agent', return_value=self.agent),
            patch.object(self.agent, 'new_chat', return_value=chat),
            patch('sys.argv', ['sandy', '--verbose', 'question']),
        ):
            main()
        self.assertEqual(self.stdout.getvalue(), 'answer\n')
        self.assertEqual(self.stderr.getvalue(), expected)
