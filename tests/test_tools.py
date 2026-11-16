from itertools import product
import json
from typing import assert_type
import unittest
from unittest.mock import Mock, patch

from openai import Omit
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sand_agent import Agent, AgentConfig, AgentError, FunctionTool, ToolError
from .test_agent import RESULT, AgentFixture, completion, tool_call


class LookupArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    key :str = Field(min_length=1)
    suffix :str = ''


class LookupResult(BaseModel):
    value :str


LOOKUP_TOOL = FunctionTool(name='lookup', description='Look up a value.', arguments=LookupArguments,
    handler=lambda args: f"{args.key}{args.suffix}")


def lookup_call(*, name :str = 'lookup', arguments :str = '{"key":"clé","suffix":""}',
        call_id :str = 'lookup-1') -> ChatCompletionMessageFunctionToolCall:
    call = tool_call(name=name, call_id=call_id)
    call.function.arguments = arguments
    return call


class FunctionToolTests(unittest.TestCase):

    def test_validated_arguments_and_defaults_reach_the_handler(self) -> None:
        seen :list[LookupArguments] = []
        def lookup(args :LookupArguments) -> str:
            seen.append(assert_type(args, LookupArguments))
            return f"{args.key}{args.suffix}"
        tool = FunctionTool(name='lookup', description='Look up a value.', arguments=LookupArguments, handler=lookup)
        self.assertEqual(tool.invoke('{"key":"clé"}'), 'clé')
        self.assertEqual(tool.invoke('{"key":"clé","suffix":"!"}'), 'clé!')
        self.assertEqual(seen, [LookupArguments(key='clé'), LookupArguments(key='clé', suffix='!')])

    def test_invalid_arguments_do_not_invoke_the_handler(self) -> None:
        handler = Mock(return_value='unused')
        tool = FunctionTool(name='lookup', description='Look up a value.', arguments=LookupArguments, handler=handler)
        for arguments in ('{', 'null', '[]', '{}', '{"key":1}', '{"key":true}', '{"key":""}',
                '{"key":"x","suffix":null}', '{"key":"x","extra":0}'):
            with self.subTest(arguments=arguments):
                self.assertEqual(tool.invoke(arguments), ToolError(
                    error='Invalid arguments for tool lookup; expected JSON matching its schema'))
        handler.assert_not_called()

    def test_schemas_follow_the_argument_model_and_strict_conversion(self) -> None:
        regular = LOOKUP_TOOL.schema()['function']
        strict = LOOKUP_TOOL.schema(strict=True)['function']
        self.assertEqual(regular['name'], 'lookup')
        self.assertEqual(regular.get('description'), 'Look up a value.')
        self.assertNotIn('strict', regular)
        regular_parameters = regular.get('parameters')
        strict_parameters = strict.get('parameters')
        assert regular_parameters is not None and strict_parameters is not None
        self.assertEqual(regular_parameters, LookupArguments.model_json_schema())
        self.assertEqual(regular_parameters['required'], ['key'])
        self.assertTrue(strict.get('strict'))
        self.assertEqual(strict_parameters['required'], ['key', 'suffix'])
        self.assertFalse(strict_parameters['additionalProperties'])
        regular['name'] = 'changed'
        self.assertEqual(LOOKUP_TOOL.name, 'lookup')
        self.assertEqual(LOOKUP_TOOL.schema()['function']['name'], 'lookup')

    def test_tool_names(self) -> None:
        for name in ('', 'x' * 65, 'has space', 'has.dot', 'é', 'newline\n'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Tool names'):
                FunctionTool(name=name, description='', arguments=LookupArguments, handler=lambda args: args.key)
        for name in ('x', 'UPPER_lower-123', 'x' * 64):
            with self.subTest(name=name):
                tool = FunctionTool(name=name, description='', arguments=LookupArguments, handler=lambda args: args.key)
                self.assertEqual(tool.name, name)

    def test_handler_validation_errors_propagate(self) -> None:
        tool = FunctionTool(name='lookup', description='', arguments=LookupArguments,
            handler=lambda args: LookupResult.model_validate({'value': 1}))
        with self.assertRaises(ValidationError):
            tool.invoke('{"key":"clé"}')


class CustomToolAgentTests(AgentFixture):

    def test_registration_matrix_and_input_snapshot(self) -> None:
        self.create.return_value = completion('answer')
        for no_default_tools, custom in product((False, True), (False, True)):
            with self.subTest(no_default_tools=no_default_tools, custom=custom):
                supplied = [LOOKUP_TOOL] if custom else []
                agent = Agent(AgentConfig(no_default_tools=no_default_tools), client=self.client,
                    sandbox=self.agent.sandbox, tools=supplied)
                supplied.clear()
                expected = ([] if no_default_tools else ['python', 'bash']) + (['lookup'] if custom else [])
                self.assertIsInstance(agent.tools, tuple)
                self.assertEqual([tool.name for tool in agent.tools], expected)
                self.assertEqual(agent.ask('question'), 'answer')
                sent = self.create.call_args.kwargs
                if expected:
                    self.assertEqual([tool['function']['name'] for tool in sent['tools']], expected)
                else:
                    self.assertIsInstance(sent['tools'], Omit)
                    self.assertEqual(sent['tool_choice'], 'none')

    def test_duplicate_names_are_rejected_before_client_creation(self) -> None:
        for no_default_tools, names in ((False, ('python',)), (False, ('bash',)),
                (False, ('lookup', 'lookup')), (True, ('lookup', 'lookup'))):
            with self.subTest(no_default_tools=no_default_tools, names=names), patch('sand_agent.agent.OpenAI') as client:
                with self.assertRaisesRegex(ValueError, f"Duplicate tool name: {names[-1]}"):
                    Agent(AgentConfig(no_default_tools=no_default_tools), tools=(
                        FunctionTool(name=name, description='', arguments=LookupArguments, handler=lambda args: args.key)
                        for name in names))
                client.assert_not_called()

    def test_mixed_batch_and_followup_keep_tool_results_in_history(self) -> None:
        self.create.side_effect = [completion(calls=[
            tool_call(), tool_call('cat file', name='bash', call_id='call-2'), lookup_call(),
        ]), completion('done'), completion('follow-up')]
        agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox, tools=[LOOKUP_TOOL])
        chat = agent.new_chat()
        self.assertEqual(chat.run('use all tools'), 'done')
        self.assertEqual([message['role'] for message in chat.messages],
            ['system', 'user', 'assistant', 'tool', 'tool', 'tool', 'assistant'])
        self.assertEqual([message.get('content') for message in chat.messages[3:6]],
            [RESULT.model_dump_json(), RESULT.model_dump_json(), 'clé'])
        self.run_tool.assert_called_once_with('print(42)', tmpdir=chat.tmpdir)
        self.run_bash.assert_called_once_with('cat file', '', tmpdir=chat.tmpdir)
        before = chat.messages
        self.assertEqual(chat.run('continue'), 'follow-up')
        self.assertEqual(self.create.call_args.kwargs['messages'][:len(before)], before)

    def test_disabled_defaults_cannot_be_dispatched(self) -> None:
        self.create.side_effect = [completion(calls=[
            tool_call(), tool_call(name='bash', call_id='call-2'), lookup_call(),
        ]), completion('done')]
        agent = Agent(AgentConfig(no_default_tools=True), client=self.client, sandbox=self.agent.sandbox, tools=[LOOKUP_TOOL])
        self.assertEqual(agent.dispatch(tool_call()), ToolError(error='Unknown tool'))
        self.assertEqual(agent.dispatch(tool_call(name='bash')), ToolError(error='Unknown tool'))
        chat = agent.new_chat()
        self.assertEqual(chat.run('question'), 'done')
        self.assertEqual([message.get('content') for message in chat.messages[3:6]],
            ['{"error":"Unknown tool"}', '{"error":"Unknown tool"}', 'clé'])
        self.run_tool.assert_not_called()
        self.run_bash.assert_not_called()

    def test_custom_only_chats_skip_workspace_instructions(self) -> None:
        (self.workdir / 'AGENTS.md').write_text('Workspace instructions', encoding='utf-8')
        agent = Agent(AgentConfig(no_default_tools=True), client=self.client, sandbox=self.agent.sandbox, tools=[LOOKUP_TOOL])
        self.create.side_effect = [completion(calls=[lookup_call()]), completion('done')]
        with patch('sand_agent.agent.os.open', side_effect=AssertionError('Workspace must not be read')) as open_file:
            chat = agent.new_chat()
            self.assertEqual(chat.messages, [{'role': 'system', 'content': AgentConfig().system_prompt}])
            self.assertEqual(chat.run('question'), 'done')
            chat.reset()
            self.assertEqual(len(chat.messages), 1)
        open_file.assert_not_called()
        self.run_tool.assert_not_called()
        self.run_bash.assert_not_called()

    def test_argument_errors_can_be_corrected(self) -> None:
        handler = Mock(return_value='value')
        agent = Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
            FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler),
        ])
        self.create.side_effect = [completion(calls=[lookup_call(arguments='{"key":1}')]),
            completion(calls=[lookup_call(call_id='lookup-2')]), completion('done')]
        chat = agent.new_chat()
        self.assertEqual(chat.run('question'), 'done')
        self.assertIn('error', json.loads(str(chat.messages[3].get('content'))))
        handler.assert_called_once_with(LookupArguments(key='clé'))

    def test_callback_failure_preserves_history_and_completed_side_effects(self) -> None:
        effects :list[str] = []
        def fail(args :LookupArguments) -> str:
            effects.append(args.key)
            raise RuntimeError('Lookup failed')
        agent = Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
            FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=fail),
        ])
        chat = agent.new_chat()
        self.create.return_value = completion('previous')
        chat.run('first question')
        before = chat.messages
        self.create.return_value = completion(calls=[lookup_call()])
        with self.assertRaisesRegex(RuntimeError, 'Lookup failed'):
            chat.run('second question')
        self.assertEqual(chat.messages, before)
        chat.reset()
        self.assertEqual(effects, ['clé'])

    def test_custom_calls_share_step_and_tool_budgets(self) -> None:
        for max_steps, max_calls, batches, error, executed in (
                (1, 12, [[lookup_call()]], 'step limit', 1),
                (12, 1, [[lookup_call(), lookup_call(call_id='lookup-2')]], 'Tool-call budget', 0),
                (12, 1, [[lookup_call()], [lookup_call(call_id='lookup-2')]], 'Tool-call budget', 1),
                (12, 1, [[lookup_call(name='missing')], [lookup_call()]], 'Tool-call budget', 0)):
            with self.subTest(max_steps=max_steps, max_calls=max_calls, batches=batches):
                handler = Mock(return_value='value')
                agent = Agent(AgentConfig(no_default_tools=True, max_steps=max_steps, max_tool_calls=max_calls),
                    client=self.client, tools=[FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler)])
                self.create.side_effect = [completion(calls=batch) for batch in batches]
                chat = agent.new_chat()
                before = chat.messages
                with self.assertRaisesRegex(AgentError, error):
                    chat.run('question')
                self.assertEqual(handler.call_count, executed)
                self.assertEqual(chat.messages, before)
