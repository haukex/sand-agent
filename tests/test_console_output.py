import json
from pathlib import Path
from typing import Literal
from unittest.mock import ANY, patch

import httpx2
from openai.types.chat.completion_create_params import ResponseFormat
from termcolor import can_colorize

from sand_agent import Agent, AgentConfig, AgentError, SandboxResult
from sand_agent.console import ConsoleRenderer
from .test_agent import RESULT, completion, tool_call
from .test_output import InterruptedStream, OutputFixture, stream_response

# spell: ignore mexit

class ConsoleOutputFixture(OutputFixture):

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.dict('os.environ', {'NO_COLOR': '1'}))
        self.renderer = ConsoleRenderer()


class ConsoleOutputTests(ConsoleOutputFixture):

    def test_callback_selects_streaming_and_print_answer_works_after_exit(self) -> None:
        chat = self.agent.new_chat()
        self.queue(True, completion('first'))
        with ConsoleRenderer() as renderer:
            self.assertIs(renderer.callback, renderer)
            answer = chat.run('question', on_message=renderer.callback)
        renderer.print_answer(answer, refusal=chat.last_refusal)
        self.assertTrue(json.loads(self.requests[-1].content)['stream'])
        self.assertEqual(self.stderr.getvalue(), '### Assistant\nfirst\n')
        self.assertEqual(self.stdout.getvalue(), 'first\n')

        self.queue(False, completion('second'))
        with ConsoleRenderer(verbose=False) as renderer:
            self.assertIsNone(renderer.callback)
            answer = chat.run('follow-up', on_message=renderer.callback)
        renderer.print_answer(answer)
        self.assertFalse(json.loads(self.requests[-1].content).get('stream', False))
        self.assertEqual(self.stderr.getvalue(), '### Assistant\nfirst\n')
        self.assertEqual(self.stdout.getvalue(), 'first\nsecond\n')

    def test_quiet_renderer_ignores_events_passed_directly(self) -> None:
        self.queue(True, completion('answer'))
        with ConsoleRenderer(verbose=False) as renderer:
            self.assertEqual(self.agent.ask('question', on_message=renderer), 'answer')
        self.assertEqual(self.stderr.getvalue(), '')

    def test_intermediate_messages_follow_callback(self) -> None:
        formats :list[tuple[ResponseFormat, bool]] = [
            ({'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': 'object'}}}, False),
            ({'type': 'json_schema', 'json_schema': {'name': 'response', 'schema': {'type': ['object', 'array']}}}, False),
            ({'type': 'json_schema', 'json_schema': {'name': 'total', 'schema': {
                'type': 'object', 'properties': {'total': {'type': 'integer'}}, 'required': ['total'],
            }}}, True),
        ]
        for intermediate in (False, True):
            for response_format, has_schema_hint in formats:
                with self.subTest(streaming=intermediate, response_format=response_format):
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    if intermediate:
                        self.responses.extend([
                            stream_response({'content': 'I will calculate.', 'tool_calls': [{'index': 0, **tool_call().model_dump()}]},
                                finish_reason='tool_calls'),
                            stream_response({'content': 'The total is '}, {'content': '42.\n'}),
                            stream_response({'content': '{"total":42}'}),
                        ])
                    else:
                        self.responses.extend(httpx2.Response(200, json=value.model_dump()) for value in (
                            completion('I will calculate.', calls=[tool_call()]), completion('The total is 42.\n'), completion('{"total":42}'),
                        ))
                    agent = Agent(AgentConfig(),
                        client=self.client, sandbox=self.agent.sandbox)
                    self.assertEqual(agent.ask('Calculate', response_format=response_format,
                        on_message=self.renderer if intermediate else None), '{"total":42}')
                    output = self.stderr.getvalue()
                    if intermediate:
                        self.assertEqual(output.count('### Assistant\n'), 3)
                        self.assertIn('### Assistant\nI will calculate.\n', output)
                        self.assertIn('### Assistant\nThe total is 42.\n### Prompt\nConvert the completed answer', output)
                        self.assertEqual(output.count('### Prompt\n'), 2 if has_schema_hint else 1)
                        self.assertEqual('following final-answer schema' in output, has_schema_hint)
                        if has_schema_hint:
                            self.assertIn('"total": {"type": "integer"}', output)
                            self.assertLess(output.index('### Prompt\n'), output.index('### Assistant\n'))
                    else:
                        self.assertNotIn('### Prompt', output)
                        self.assertNotIn('### Assistant', output)
                        self.assertNotIn('I will calculate.', output)
                        self.assertNotIn('The total is 42.', output)
                    self.assertEqual('### Tool call:' in output, intermediate)
                    self.assertEqual(output.count('{"total":42}'), int(intermediate))
                    self.assertNotIn('CORRECTION', output)
                    self.assertEqual(self.stdout.getvalue(), '')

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
                    self.assertEqual(self.agent.ask('write a file', on_message=self.renderer), 'done')
                run_bash.assert_called_once_with('cat >x.txt', stdin or '', tmpdir=ANY)
                self.assertIn('### Tool call: bash (call-1)\ncat >x.txt\n', self.stderr.getvalue())
                self.assertEqual('### Stdin\n' in self.stderr.getvalue(), bool(stdin))
                if stdin:
                    self.assertIn(stdin, self.stderr.getvalue())

    def test_streamed_reasoning_and_fragmented_tool_calls(self) -> None:
        arguments = tool_call().function.arguments
        first_response = stream_response(
            {'reasoning_content': 'I will '}, {'reasoning_content': 'calculate.'},
            {'content': 'I will run Python.'},
            {'tool_calls': [{'index': 0, 'id': 'call-1', 'type': 'function', 'function': {
                'name': 'python', 'arguments': arguments[:8],
            }}]},
            {'tool_calls': [{'index': 1, **tool_call('print("é")', call_id='call-2').model_dump()}]},
            {'tool_calls': [{'index': 0, 'function': {'arguments': arguments[8:]}}]},
            finish_reason='tool_calls',
        )
        final_response = stream_response({'reasoning_content': 'Now summarize.'}, {'content': 'The answer '}, {'content': 'is 42.'})
        self.responses.extend([first_response, final_response])
        def execute(code :str, *, tmpdir :Path) -> SandboxResult:
            self.assertTrue(tmpdir.is_dir())
            # Reasoning and the complete code must be visible before execution begins.
            self.assertIn('I will calculate.', self.stderr.getvalue())
            self.assertIn('### Assistant\nI will run Python.\n', self.stderr.getvalue())
            self.assertIn(f"\n{code}\n", self.stderr.getvalue())
            return RESULT
        self.run_tool.side_effect = execute
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('calculate', on_message=self.renderer), 'The answer is 42.')
        output = self.stderr.getvalue()
        self.assertEqual(output.count('### Reasoning\n'), 2)
        self.assertEqual(output.count('### Tool call:'), 2)
        self.assertEqual(output.count('### Tool result:'), 2)
        self.assertIn('I will calculate.\n### Assistant\nI will run Python.\n### Tool call: python (call-1)\nprint(42)', output)
        self.assertIn('Now summarize.\n', output)
        self.assertIn('### Tool result: call-1\n42\n### Tool call: python (call-2)', output)
        for field in ('exit_code', 'timed_out', 'output_limit_exceeded', 'oom_killed'):
            self.assertNotIn(field, output)
        self.assertEqual(output.count('The answer is 42.'), 1)
        self.assertNotIn('CORRECTION', output)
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
        self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'answer')
        self.assertEqual(self.stderr.getvalue(), '### Assistant\nanswer\n')

    def test_intermediate_output_includes_reasoning_and_tools(self) -> None:
        self.responses.extend([
            stream_response({'reasoning_content': 'Thinking'}, {'tool_calls': [{'index': 0, **tool_call().model_dump()}]},
                finish_reason='tool_calls'),
            stream_response({'content': 'done'}),
        ])
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question', on_message=self.renderer), 'done')
        self.assertEqual(self.stderr.getvalue(),
            '### Reasoning\nThinking\n### Tool call: python (call-1)\nprint(42)\n### Tool result: call-1\n42\n### Assistant\ndone\n')
        self.run_tool.assert_called_once_with('print(42)', tmpdir=ANY)

    def test_json_fallback_and_invalid_tool_arguments(self) -> None:
        call = tool_call()
        call.function.arguments = 'invalid JSON'
        self.responses.extend([
            httpx2.Response(200, json=completion(calls=[call]).model_dump()),
            httpx2.Response(200, json=completion('recovered').model_dump()),
        ])
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question', on_message=self.renderer), 'recovered')
        output = self.stderr.getvalue()
        self.assertIn('### Tool call: python (call-1)\ninvalid JSON\n', output)
        self.assertIn('### Tool result: call-1\n{"error":', output)
        self.assertNotIn('### Reasoning', output)
        self.assertTrue(json.loads(self.requests[0].content)['stream'])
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
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        # termcolor caches environment detection; restore it after testing forced colors.
        self.addCleanup(can_colorize.cache_clear)
        can_colorize.cache_clear()
        with patch.dict('os.environ', {'FORCE_COLOR': '1'}, clear=True):
            self.assertEqual(agent.ask('question', on_message=self.renderer), 'done')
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
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.ask('question', on_message=self.renderer), 'done')
        self.assertEqual(self.stderr.getvalue(), '### Tool call: python (call-1)\nprint(42)\n### Tool result: call-1\n### Assistant\ndone\n')

    def test_incomplete_completions_raise_agent_error_with_or_without_reasoning(self) -> None:
        finish_reason :Literal['length', 'content_filter']
        for finish_reason in ('length', 'content_filter'):
            for intermediate in (False, True):
                with self.subTest(finish_reason=finish_reason, streaming=intermediate):
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    incomplete = completion(calls=[tool_call()])
                    incomplete.choices[0].finish_reason = finish_reason
                    response = stream_response(
                        {'reasoning_content': 'partial'}, {'tool_calls': [{'index': 0, **tool_call().model_dump()}]},
                        finish_reason=finish_reason,
                    ) if intermediate else httpx2.Response(200, json=incomplete.model_dump())
                    self.responses.append(response)
                    agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    with self.assertRaisesRegex(AgentError, f"^Incomplete completion: {finish_reason}$"), self.renderer:
                        chat.run('question', on_message=self.renderer if intermediate else None)
                    self.assertEqual(chat.messages, before)
                    self.assertTrue(response.is_closed)
                    self.assertEqual(self.stderr.getvalue(), '### Reasoning\npartial\n' if intermediate else '')
        self.run_tool.assert_not_called()

    def test_stream_failure_closes_response_and_ends_reasoning_line(self) -> None:
        stream = InterruptedStream(stream_response({'reasoning_content': 'partial'}).content.removesuffix(b'data: [DONE]\n\n'))
        response = httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=stream)
        self.responses.append(response)
        chat = self.agent.new_chat()
        before = chat.messages
        with self.assertRaisesRegex(RuntimeError, 'stream failed'), self.renderer:
            chat.run('question', on_message=self.renderer)
        self.assertEqual(chat.messages, before)
        self.assertEqual(self.stderr.getvalue(), '### Reasoning\npartial\n')
        self.assertTrue(stream.closed)
        self.assertTrue(response.is_closed)
