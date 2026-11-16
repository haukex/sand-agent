import json
from unittest.mock import patch

import httpx2
from openai.lib.streaming.chat import ChatCompletionStream

from sand_agent import Agent
from sand_agent.cli import main
from .test_agent import RESULT, completion, tool_call
from .test_cli import CLIFixture
from .test_console_output import ConsoleOutputFixture
from .test_output import stream_response

# spell: ignore mcat mdone mexit minvalid mliteral

class CLIColorTests(CLIFixture):

    def test_final_text_and_json_use_terminal_colors_and_keep_redirected_stdout_plain(self) -> None:
        for flags, answer in (([], 'answer'), (['--json'], '{"answer":42}')):
            for terminal, no_color in ((False, False), (True, False), (True, True)):
                with self.subTest(flags=flags, terminal=terminal, no_color=no_color):
                    self.output.seek(0)
                    self.output.truncate()
                    self.chat.run.return_value = answer
                    with (
                        patch.dict('os.environ', {'FORCE_COLOR': '1', 'NO_COLOR': '1' if no_color else ''}, clear=True),
                        patch.object(self.output, 'isatty', return_value=terminal),
                        patch('sys.argv', ['sandy', *flags, 'question']),
                    ):
                        main()
                    self.assertEqual(self.output.getvalue(),
                        f"\x1b[92m{answer}\x1b[0m\n" if terminal and not no_color else answer + '\n')


class ResponseColorTests(ConsoleOutputFixture):

    def test_streamed_and_json_fallback_output_are_colored_on_redirected_stderr(self) -> None:
        for streaming in (False, True):
            for refusal in (False, True):
                with self.subTest(streaming=streaming, refusal=refusal):
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    if streaming:
                        self.responses.append(stream_response({'reasoning_content': 'Thinking'},
                            {'refusal' if refusal else 'content': 'response'}))
                    else:
                        response = completion().model_dump()
                        response['choices'][0]['message'].update(
                            reasoning_content='Thinking', refusal='response' if refusal else None, content=None if refusal else 'response')
                        self.responses.append(httpx2.Response(200, json=response))
                    with patch.dict('os.environ', {}, clear=True):
                        self.assertFalse(self.stdout.isatty())
                        self.assertFalse(self.stderr.isatty())
                        self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'response')
                    self.assertEqual(self.stderr.getvalue(),
                        '\x1b[1m\x1b[37m### Reasoning\x1b[0m\n\x1b[37mThinking\x1b[0m\n'
                        '\x1b[1m\x1b[92m### Assistant\x1b[0m\n'
                        + ('\x1b[31m' if refusal else '\x1b[92m') + 'response\x1b[0m\n')
                    self.assertEqual(self.stdout.getvalue(), '')

    def test_refusal_status_survives_the_api_return_and_controls_cli_stdout_color(self) -> None:
        response = completion()
        response.choices[0].message.refusal = 'Cannot comply.'
        for intermediate in (False, True):
            for terminal in (False, True):
                with self.subTest(intermediate=intermediate, terminal=terminal):
                    self.stdout.seek(0)
                    self.stdout.truncate()
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    self.responses.append(stream_response({'refusal': 'Cannot comply.'}) if intermediate else
                        httpx2.Response(200, json=response.model_dump()))
                    agent = Agent(self.agent.config.model_copy(update={'no_default_tools': True}),
                        client=self.client, sandbox=self.agent.sandbox)
                    with (
                        patch.dict('os.environ', {}, clear=True),
                        patch.object(self.stdout, 'isatty', return_value=terminal),
                        patch('sand_agent.cli.AgentConfig.from_file', return_value=agent.config),
                        patch('sand_agent.cli.Agent', return_value=agent),
                        patch('sys.argv', ['sandy', *(['--verbose'] if intermediate else []), 'question']),
                    ):
                        main()
                    self.assertEqual(self.stdout.getvalue(),
                        '\x1b[31mCannot comply.\x1b[0m\n' if terminal else 'Cannot comply.\n')
                    if intermediate:
                        self.assertIn('\x1b[31mCannot comply.\x1b[0m', self.stderr.getvalue())
                    else:
                        self.assertEqual(self.stderr.getvalue(), '')

    def test_tool_input_result_and_failure_colors_do_not_enter_history(self) -> None:
        invalid = tool_call(call_id='bad-call')
        invalid.function.arguments = 'invalid JSON'
        calls = [tool_call('cat', name='bash', stdin='literal stdin', call_id='bash-call'), tool_call(), invalid]
        self.responses.extend([
            stream_response({'tool_calls': [{'index': index, **value.model_dump()} for index, value in enumerate(calls)]},
                finish_reason='tool_calls'),
            stream_response({'content': 'done'}),
        ])
        self.run_tool.return_value = RESULT.model_copy(update={'output': 'Traceback: failed\n', 'exit_code': 1})
        chat = self.agent.new_chat()
        with patch.dict('os.environ', {}, clear=True), patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT):
            self.assertEqual(chat.run('question', on_message=self.renderer), 'done')
        output = self.stderr.getvalue()
        self.assertIn('\x1b[1m\x1b[95m### Tool call: bash (bash-call)\x1b[0m\n', output)
        self.assertIn('\x1b[95mcat\x1b[0m\n', output)
        self.assertIn('\x1b[1m\x1b[95m### Stdin\x1b[0m\n\x1b[95mliteral stdin\x1b[0m\n', output)
        self.assertIn('\x1b[1m\x1b[36m### Tool result: bash-call\x1b[0m\n\x1b[36m42\n\x1b[0m', output)
        self.assertIn('\x1b[31mTraceback: failed\n\x1b[0m\x1b[31mexit_code: 1\x1b[0m\n', output)
        self.assertIn('\x1b[95minvalid JSON\x1b[0m', output)
        self.assertIn('\x1b[93m{"error":', output)
        self.assertIn('\x1b[92mdone\x1b[0m', output)
        self.run_tool.assert_called_once_with('print(42)', tmpdir=chat.tmpdir)
        for message in chat.messages:
            self.assertNotIn('\x1b', json.dumps(message))

    def test_correction_preserves_refusal_error_color(self) -> None:
        response = completion()
        response.choices[0].message.refusal = 'Cannot comply.'
        self.responses.append(stream_response({'content': 'draft'}))
        with (
            patch.dict('os.environ', {}, clear=True),
            patch.object(ChatCompletionStream, 'get_final_completion', return_value=response),
        ):
            self.assertEqual(self.agent.ask('question', on_message=self.renderer), 'Cannot comply.')
        self.assertTrue(self.stderr.getvalue().endswith('\x1b[91mCORRECTION\x1b[0m\n\x1b[31mCannot comply.\x1b[0m\n'))
