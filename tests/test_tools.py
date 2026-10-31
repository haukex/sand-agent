from itertools import product
import json
from typing import assert_type
import unittest
from unittest.mock import Mock, patch

from openai import Omit, omit
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sb_py_agent import Agent, AgentConfig, AgentError, FunctionTool, ToolError
from sb_py_agent.agent import PythonArguments
from .test_agent import RESULT, AgentFixture, completion, tool_call
from .test_output import OutputFixture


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
            with self.subTest(no_default_tools=no_default_tools, names=names), patch('sb_py_agent.agent.OpenAI') as client:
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
        self.run_tool.assert_called_once_with('print(42)')
        self.run_bash.assert_called_once_with('cat file', '')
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
        with patch('sb_py_agent.agent.os.open', side_effect=AssertionError('Workspace must not be read')) as open_file:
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


class CustomToolOutputTests(OutputFixture):

    def test_custom_tools_support_all_response_formats_and_output_modes(self) -> None:
        formats :tuple[ResponseFormat|type[LookupResult]|Omit, ...] = (
            omit, {'type': 'text'}, {'type': 'json_object'},
            {'type': 'json_schema', 'json_schema': {'name': 'lookup_result', 'schema': LookupResult.model_json_schema()}}, LookupResult,
        )
        for no_default_tools, (intermediate, json_fallback), response_format in product(
                (False, True), ((False, False), (True, False), (True, True)), formats):
            with self.subTest(no_default_tools=no_default_tools, intermediate=intermediate,
                    json_fallback=json_fallback, response_format=response_format):
                self.requests.clear()
                self.stderr.seek(0)
                self.stderr.truncate()
                formatted = not isinstance(response_format, Omit) and response_format != {'type': 'text'}
                self.queue(intermediate and not json_fallback, completion(calls=[lookup_call()]))
                if formatted:
                    self.queue(intermediate and not json_fallback, completion('The value is clé.'))
                self.queue(intermediate and not json_fallback, completion('{"value":"clé"}' if formatted else 'answer'))
                agent = Agent(AgentConfig(no_default_tools=no_default_tools, print_intermediate=intermediate),
                    client=self.client, sandbox=self.agent.sandbox, tools=[LOOKUP_TOOL])
                chat = agent.new_chat()
                self.assertEqual(chat.run('question', response_format=response_format), LookupResult(value='clé')
                    if isinstance(response_format, type) else '{"value":"clé"}' if formatted else 'answer')
                sent = [json.loads(request.content) for request in self.requests]
                self.assertEqual(len(sent), 3 if formatted else 2)
                for request in sent[:-1] if formatted else sent:
                    self.assertEqual([tool['function']['name'] for tool in request['tools']],
                        ([] if no_default_tools else ['python', 'bash']) + ['lookup'])
                    function = request['tools'][-1]['function']
                    if isinstance(response_format, type):
                        self.assertTrue(function['strict'])
                        self.assertEqual(function['parameters']['required'], ['key', 'suffix'])
                    else:
                        self.assertNotIn('strict', function)
                        self.assertEqual(function['parameters']['required'], ['key'])
                    if response_format == {'type': 'text'}:
                        self.assertEqual(request['response_format'], response_format)
                    else:
                        self.assertNotIn('response_format', request)
                if formatted:
                    self.assertNotIn('tools', sent[-1])
                    self.assertEqual(sent[-1]['tool_choice'], 'none')
                    self.assertIn('response_format', sent[-1])
                for request in sent:
                    self.assertEqual(request.get('stream', False), intermediate)
                call_message = next(message for message in chat.messages if message['role'] == 'assistant')
                self.assertNotIn('parsed_arguments', str(call_message))
                self.assertEqual('### Tool call: lookup' in self.stderr.getvalue(), intermediate)
                self.assertEqual(self.stdout.getvalue(), '')
        self.run_tool.assert_not_called()

    def test_results_and_replaced_default_names_use_generic_output(self) -> None:
        results :tuple[str|BaseModel, ...] = ('', 'text', 'données\n', LookupResult(value='clé'), ToolError(error='Missing entry'))
        for (intermediate, json_fallback), result in product(((False, False), (True, False), (True, True)), results):
            with self.subTest(intermediate=intermediate, json_fallback=json_fallback, result=result):
                self.requests.clear()
                self.stderr.seek(0)
                self.stderr.truncate()
                handler = Mock(return_value=result)
                agent = Agent(AgentConfig(no_default_tools=True, print_intermediate=intermediate), client=self.client, tools=[
                    FunctionTool(name='python', description='Application callback.', arguments=PythonArguments, handler=handler),
                ])
                call = tool_call()
                self.queue(intermediate and not json_fallback, completion(calls=[call]), completion('done'))
                chat = agent.new_chat()
                self.assertEqual(chat.run('question'), 'done')
                handler.assert_called_once_with(PythonArguments(code='print(42)'))
                content = result if isinstance(result, str) else result.model_dump_json()
                self.assertEqual(chat.messages[3].get('content'), content)
                self.assertEqual(json.loads(self.requests[-1].content)['messages'][3]['content'], content)
                if intermediate:
                    self.assertIn(f"### Tool call: python (call-1)\n{call.function.arguments}\n", self.stderr.getvalue())
                    self.assertIn(f"### Tool result: call-1\n{content}" + ('' if content.endswith('\n') else '\n'), self.stderr.getvalue())
                else:
                    self.assertEqual(self.stderr.getvalue(), '')
                self.assertEqual(self.stdout.getvalue(), '')
        self.run_tool.assert_not_called()

    def test_strict_argument_failures_happen_before_dispatch(self) -> None:
        for intermediate, json_fallback in ((False, False), (True, False), (True, True)):
            with self.subTest(intermediate=intermediate, json_fallback=json_fallback):
                handler = Mock(return_value='unused')
                agent = Agent(AgentConfig(no_default_tools=True, print_intermediate=intermediate), client=self.client, tools=[
                    FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler),
                ])
                chat = agent.new_chat()
                before = chat.messages
                self.queue(intermediate and not json_fallback, completion(calls=[lookup_call(arguments='{"key":1,"suffix":""}')]))
                with patch.object(agent, 'dispatch', wraps=agent.dispatch) as dispatch:
                    with self.assertRaises(ValidationError):
                        chat.run('question', response_format=LookupResult)
                dispatch.assert_not_called()
                handler.assert_not_called()
                self.assertEqual(chat.messages, before)

    def test_final_formatting_rejects_custom_calls(self) -> None:
        for intermediate, json_fallback in ((False, False), (True, False), (True, True)):
            with self.subTest(intermediate=intermediate, json_fallback=json_fallback):
                handler = Mock(return_value='value')
                agent = Agent(AgentConfig(no_default_tools=True, print_intermediate=intermediate), client=self.client, tools=[
                    FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler),
                ])
                self.queue(intermediate and not json_fallback, completion(calls=[lookup_call()]), completion('The value is clé.'),
                    completion(calls=[lookup_call(call_id='unexpected')]))
                chat = agent.new_chat()
                before = chat.messages
                with self.assertRaisesRegex(AgentError, 'during final formatting'):
                    chat.run('question', response_format=LookupResult)
                handler.assert_called_once_with(LookupArguments(key='clé'))
                self.assertEqual(chat.messages, before)
