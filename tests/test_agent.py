from collections.abc import Sequence
import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageCustomToolCall, ChatCompletionMessageFunctionToolCall
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCallUnion
from pydantic import ValidationError

from sb_py_agent import Agent, AgentConfig, AgentError, SandboxConfig, SandboxResult, SandboxRunner
from sb_py_agent.agent import ToolError

# spell: ignore ELOOP mkfifo

def tool_call(code :str = 'print(42)', *, call_id :str = 'call-1', name :str = 'python',
        stdin :str|None = None) -> ChatCompletionMessageFunctionToolCall:
    return ChatCompletionMessageFunctionToolCall.model_validate({
        'id': call_id, 'type': 'function',
        'function': {'name': name, 'arguments': json.dumps({'code': code, **({'stdin': stdin} if stdin is not None else {})})},
    })


def completion(content :str|None = None, *, calls :Sequence[ChatCompletionMessageToolCallUnion]|None = None) -> ChatCompletion:
    return ChatCompletion.model_validate({
        'id': 'completion-1', 'created': 0, 'model': 'test-model', 'object': 'chat.completion',
        'choices': [{
            'index': 0, 'finish_reason': 'tool_calls' if calls else 'stop',
            'message': {'role': 'assistant', 'content': content, 'tool_calls': calls},
        }],
    })


RESULT = SandboxResult(output='42\n', exit_code=0, timed_out=False, output_limit_exceeded=False, oom_killed=False)


class AgentFixture(unittest.TestCase):

    def setUp(self) -> None:
        # Pylint does not recognize that enterContext registers cleanup for the temporary directory.
        self.workdir = Path(self.enterContext(TemporaryDirectory()))  # pylint: disable=consider-using-with
        self.client = OpenAI(api_key='test-key')
        self.addCleanup(self.client.close)
        self.create = self.enterContext(patch.object(self.client.chat.completions, 'create'))
        self.agent = Agent(AgentConfig(sandbox=SandboxConfig(workdir=self.workdir)), client=self.client)
        self.run_tool = self.enterContext(patch.object(self.agent.sandbox, 'run_py', return_value=RESULT))
        self.run_bash = self.enterContext(patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT))


class AgentTests(AgentFixture):

    def test_multi_turn_history_and_reset(self) -> None:
        self.create.side_effect = [completion('first answer'), completion('second answer')]
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('first question'), 'first answer')
        self.assertEqual(chat.run('second question'), 'second answer')
        self.assertEqual([message['role'] for message in chat.messages], ['system', 'user', 'assistant', 'user', 'assistant'])
        self.assertEqual(chat.messages[2].get('content'), 'first answer')
        sent = self.create.call_args.kwargs
        self.assertEqual(sent['messages'][2]['content'], 'first answer')
        self.assertEqual(sent['model'], self.agent.config.llm.model)
        self.assertEqual(sent['tools'][0]['function']['name'], 'python')
        snapshot = chat.messages
        snapshot[0]['content'] = 'mutated'
        snapshot.clear()
        self.assertEqual(len(chat.messages), 5)
        self.assertEqual(chat.messages[0].get('content'), self.agent.config.system_prompt)
        chat.reset()
        self.assertEqual(chat.messages, [{'role': 'system', 'content': self.agent.config.system_prompt}])

    def test_chat_isolation_and_single_turn_ask(self) -> None:
        self.create.side_effect = [completion('one'), completion('two'), completion('three')]
        first = self.agent.new_chat(system_prompt='custom')
        second = self.agent.new_chat()
        self.assertEqual(first.run('a'), 'one')
        self.assertEqual(second.messages, [{'role': 'system', 'content': self.agent.config.system_prompt}])
        self.assertEqual(first.messages[0].get('content'), 'custom')
        self.assertEqual(self.agent.ask('b'), 'two')
        self.assertEqual(self.agent.ask('c'), 'three')
        self.assertTrue(all(len(call.kwargs['messages']) == 3 for call in self.create.call_args_list))

    def test_tool_round_trip_and_history(self) -> None:
        calls = [tool_call(), tool_call('print("é")', call_id='call-2')]
        self.create.side_effect = [completion('working', calls=calls), completion('done'), completion('follow-up')]
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('calculate'), 'done')
        self.assertEqual(self.run_tool.call_count, 2)
        self.assertEqual(self.run_tool.call_args.args, ('print("é")',))
        messages = chat.messages
        self.assertEqual([message['role'] for message in messages], ['system', 'user', 'assistant', 'tool', 'tool', 'assistant'])
        assistant = messages[2]
        self.assertEqual(assistant.get('content'), 'working')
        self.assertEqual(messages[3], {'role': 'tool', 'tool_call_id': 'call-1', 'content': RESULT.model_dump_json()})
        self.assertEqual(messages[4]['role'], 'tool')
        self.assertEqual(chat.run('and then?'), 'follow-up')
        self.assertEqual(self.create.call_args.kwargs['messages'][2], assistant)

    def test_empty_and_refused_responses(self) -> None:
        refused = completion()
        refused.choices[0].message.refusal = 'Cannot do that'
        self.create.side_effect = [completion(), refused]
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('empty'), '')
        self.assertEqual(chat.messages[-1].get('content'), '')
        self.assertEqual(self.agent.ask('refusal'), 'Cannot do that')

    def test_invalid_tool_arguments(self) -> None:
        for arguments in ('{', 'null', '[]', '{}', '{"code":1}', '{"code":"x","extra":0}', '{"code":true}'):
            with self.subTest(arguments=arguments):
                call = tool_call()
                call.function.arguments = arguments
                self.assertEqual(self.agent.dispatch(call), ToolError(error='Expected valid JSON with exactly one string argument: code'))
        self.assertEqual(self.agent.dispatch(tool_call(name='shell')), ToolError(error='Unknown tool'))
        self.assertEqual(self.agent.dispatch(tool_call('\x00')), ToolError(error='Code must not contain NUL characters'))
        self.assertEqual(self.agent.dispatch(tool_call('é' * 25_001)), ToolError(error='Code exceeds the size limit in UTF-8 bytes'))
        self.run_tool.assert_not_called()

    def test_tool_error_can_be_corrected(self) -> None:
        call = tool_call()
        call.function.arguments = '{}'
        self.create.side_effect = [completion(calls=[call]), completion(calls=[tool_call()]), completion('fixed')]
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('try'), 'fixed')
        self.assertIn('error', json.loads(str(chat.messages[3].get('content'))))
        self.run_tool.assert_called_once_with('print(42)')

    def test_step_budget_and_history_rollback(self) -> None:
        agent = Agent(AgentConfig(max_steps=1), client=self.client, sandbox=self.agent.sandbox)
        chat = agent.new_chat()
        self.create.return_value = completion('previous')
        chat.run('successful')
        before = chat.messages
        self.create.return_value = completion(calls=[tool_call()])
        with self.assertRaisesRegex(AgentError, 'step limit'):
            chat.run('loop')
        self.assertEqual(chat.messages, before)
        self.run_tool.assert_called_once()
        self.create.return_value = completion('recovered')
        self.assertEqual(chat.run('retry'), 'recovered')

    def test_tool_budget_is_checked_before_batch_execution(self) -> None:
        agent = Agent(AgentConfig(max_tool_calls=1), client=self.client, sandbox=self.agent.sandbox)
        chat = agent.new_chat()
        self.create.return_value = completion(calls=[tool_call(), tool_call('true', name='bash', call_id='call-2')])
        with self.assertRaisesRegex(AgentError, 'Tool-call budget'):
            chat.run('too many')
        self.run_tool.assert_not_called()
        self.run_bash.assert_not_called()
        self.assertEqual(len(chat.messages), 1)

    def test_tool_budget_is_cumulative_and_resets_per_turn(self) -> None:
        agent = Agent(AgentConfig(max_tool_calls=1), client=self.client, sandbox=self.agent.sandbox)
        chat = agent.new_chat()
        self.create.side_effect = [completion(calls=[tool_call()]), completion(calls=[tool_call(call_id='call-2')])]
        with self.assertRaisesRegex(AgentError, 'Tool-call budget'):
            chat.run('loop')
        self.assertEqual(self.run_tool.call_count, 1)
        self.create.side_effect = [completion(calls=[tool_call()]), completion('ok'), completion(calls=[tool_call()]), completion('ok')]
        self.assertEqual(chat.run('one'), 'ok')
        self.assertEqual(chat.run('two'), 'ok')

    def test_bad_responses_do_not_execute_tools_or_change_history(self) -> None:
        no_choices = completion()
        no_choices.choices = []
        many_choices = completion()
        many_choices.choices *= 2
        truncated = completion(calls=[tool_call()])
        truncated.choices[0].finish_reason = 'length'
        missing_calls = completion()
        missing_calls.choices[0].finish_reason = 'tool_calls'
        custom = completion(calls=[ChatCompletionMessageCustomToolCall.model_validate({
            'id': 'x', 'type': 'custom', 'custom': {'name': 'shell', 'input': 'ls'},
        })])
        for response in (no_choices, many_choices, truncated, missing_calls, custom,
                         completion(calls=[tool_call(call_id='')]), completion(calls=[tool_call(), tool_call()])):
            with self.subTest(response=response):
                chat = self.agent.new_chat()
                self.create.return_value = response
                with self.assertRaises(AgentError):
                    chat.run('invalid')
                self.assertEqual(len(chat.messages), 1)
        self.run_tool.assert_not_called()

    def test_transport_and_sandbox_errors_propagate(self) -> None:
        chat = self.agent.new_chat()
        self.create.side_effect = RuntimeError('offline')
        with self.assertRaisesRegex(RuntimeError, 'offline'):
            chat.run('a')
        self.create.side_effect = None
        self.create.return_value = completion(calls=[tool_call()])
        self.run_tool.side_effect = RuntimeError('Docker failed')
        with self.assertRaisesRegex(RuntimeError, 'Docker failed'):
            chat.run('b')
        self.assertEqual(len(chat.messages), 1)

    def test_owned_client_configuration_and_cleanup(self) -> None:
        config = AgentConfig.model_validate({'llm': {'base_url': 'http://example.test/v1', 'api_key': 'secret', 'timeout': 5}})
        with patch('sb_py_agent.agent.OpenAI') as constructor:
            with Agent(config) as agent:
                constructor.assert_called_once_with(base_url='http://example.test/v1', api_key='secret', timeout=5.0, max_retries=0)
                self.assertFalse(agent.closed)
            agent.close()
            self.assertTrue(agent.closed)
            constructor.return_value.close.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                self.enterContext(agent)

    def test_environment_key_and_borrowed_client(self) -> None:
        config = AgentConfig.model_validate({'llm': {'api_key_env': 'SB_AGENT_TEST_KEY'}, 'sandbox': {'workdir': str(self.workdir)}})
        with patch.dict(os.environ, {'SB_AGENT_TEST_KEY': 'env-secret'}), patch('sb_py_agent.agent.OpenAI') as constructor:
            with Agent(config):
                self.assertEqual(constructor.call_args.kwargs['api_key'], 'env-secret')
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(KeyError):
            Agent(config)
        with patch.object(self.client, 'close') as close:
            with Agent(config, client=self.client) as agent:
                chat = agent.new_chat()
            close.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                chat.run('late')

    def test_sandbox_injection(self) -> None:
        sandbox = SandboxRunner(SandboxConfig(code_limit=4))
        agent = Agent(AgentConfig(), client=self.client, sandbox=sandbox)
        self.assertEqual(agent.dispatch(tool_call('12345')), ToolError(error='Code exceeds the size limit in UTF-8 bytes'))

    def test_injected_sandbox_result_is_validated(self) -> None:
        self.run_tool.return_value = RESULT.model_dump()
        self.assertEqual(self.agent.dispatch(tool_call()), RESULT)
        for result in ({**RESULT.model_dump(), 'extra': 'unexpected'}, {**RESULT.model_dump(), 'timed_out': 'false'}, {'output': '42\n'}):
            with self.subTest(result=result), self.assertRaises(ValidationError):
                self.run_tool.return_value = result
                self.agent.dispatch(tool_call())


class WorkspaceInstructionTests(AgentFixture):

    def test_no_tools_skips_workspace_instructions_and_keeps_prompt_independent(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Workspace instructions', encoding='utf-8')
        agent = Agent(AgentConfig(no_tools=True), client=self.client, sandbox=self.agent.sandbox)
        self.assertEqual(agent.config.system_prompt, AgentConfig().system_prompt)
        self.create.return_value = completion('answer')
        with patch('sb_py_agent.agent.os.open', side_effect=AssertionError('Workspace must not be read')) as open_file:
            chat = agent.new_chat(system_prompt='Custom system instructions')
            self.assertEqual(chat.run('question'), 'answer')
            self.assertEqual(chat.messages[:2], [
                {'role': 'system', 'content': 'Custom system instructions'}, {'role': 'user', 'content': 'question'},
            ])
            chat.reset()
            self.assertEqual(chat.messages, [{'role': 'system', 'content': 'Custom system instructions'}])
            self.assertEqual(agent.ask('fresh question'), 'answer')
            self.assertEqual(self.create.call_args.kwargs['messages'][:2], [
                {'role': 'system', 'content': agent.config.system_prompt}, {'role': 'user', 'content': 'fresh question'},
            ])
        open_file.assert_not_called()
        self.run_tool.assert_not_called()
        self.run_bash.assert_not_called()

    def test_instruction_snapshot_and_reset(self) -> None:
        path = self.workdir / 'AGENTS.md'
        path.write_text('Use single quotes.\nKeep données intact.\n', encoding='utf-8')
        chat = self.agent.new_chat(system_prompt='Custom system instructions')
        initial = chat.messages
        self.assertEqual(initial, [
            {'role': 'system', 'content': 'Custom system instructions'},
            {'role': 'user', 'content': '# AGENTS.md instructions for /work\n\n<INSTRUCTIONS>\n'
                'Use single quotes.\nKeep données intact.\n\n</INSTRUCTIONS>'},
        ])
        self.create.return_value = completion('answer')
        self.assertEqual(chat.run('first question'), 'answer')
        self.assertEqual(self.create.call_args.kwargs['messages'][:3], [*initial, {'role': 'user', 'content': 'first question'}])
        path.write_text('Updated workspace instructions', encoding='utf-8')
        self.assertEqual(chat.run('second question'), 'answer')
        self.assertEqual(chat.messages[:2], initial)
        self.assertEqual(len(chat.messages), 6)
        chat.reset()
        self.assertEqual(chat.messages, initial)
        self.assertIn('Updated workspace instructions', str(self.agent.new_chat().messages[1].get('content')))
        self.assertEqual(self.agent.ask('fresh question'), 'answer')
        self.assertIn('Updated workspace instructions', self.create.call_args.kwargs['messages'][1]['content'])
        self.run_tool.assert_not_called()

    def test_missing_empty_and_non_file_instructions(self) -> None:
        self.assertEqual(self.agent.new_chat().messages, [{'role': 'system', 'content': self.agent.config.system_prompt}])
        path = self.workdir / 'AGENTS.md'
        for content in ('', ' \n\t'):
            with self.subTest(content=content):
                path.write_text(content, encoding='utf-8')
                self.assertEqual(len(self.agent.new_chat().messages), 1)
        path.unlink()
        path.mkdir()
        with self.assertRaisesRegex(ValueError, 'regular file'):
            self.agent.new_chat()
        path.rmdir()
        os.mkfifo(path)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            self.agent.new_chat()

    def test_only_workspace_root_is_discovered(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Parent instructions', encoding='utf-8')
        workspace = self.workdir / 'workspace'
        workspace.mkdir()
        (workspace / 'nested').mkdir()
        (workspace / 'nested' / 'AGENTS.md').write_text('Nested instructions', encoding='utf-8')
        agent = Agent(AgentConfig(sandbox=SandboxConfig(workdir=workspace)), client=self.client)
        self.assertEqual(agent.new_chat().messages, [{'role': 'system', 'content': agent.config.system_prompt}])

    def test_injected_sandbox_supplies_instruction_directory(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Workspace instructions', encoding='utf-8')
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
        self.assertIn('Workspace instructions', str(agent.new_chat().messages[1].get('content')))

    def test_symlink_scope(self) -> None:
        (self.workdir / 'rules.md').write_text('Local instructions', encoding='utf-8')
        path = self.workdir / 'AGENTS.md'
        path.symlink_to('rules.md')
        with self.assertRaises(OSError) as error:
            self.agent.new_chat()
        self.assertEqual(error.exception.errno, errno.ELOOP)
        path.unlink()
        with TemporaryDirectory() as private:
            outside = Path(private) / 'private.md'
            outside.write_text('Private host data', encoding='utf-8')
            path.symlink_to(outside)
            with self.assertRaises(OSError) as error:
                self.agent.new_chat()
            self.assertEqual(error.exception.errno, errno.ELOOP)
        self.create.assert_not_called()

    def test_instruction_read_failures_propagate(self) -> None:
        path = self.workdir / 'AGENTS.md'
        path.write_bytes(b'\xff')
        with self.assertRaises(UnicodeDecodeError):
            self.agent.new_chat()
        with patch('sb_py_agent.agent.os.open', side_effect=PermissionError('Cannot read AGENTS.md')):
            with self.assertRaises(PermissionError):
                self.agent.new_chat()
        self.create.assert_not_called()
