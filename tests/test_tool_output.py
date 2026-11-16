from itertools import product
import json
from unittest.mock import Mock, patch

from openai import Omit, omit
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ValidationError

from sand_agent import Agent, AgentConfig, AgentError, FunctionTool, ToolError
from sand_agent.agent import PythonArguments
from sand_agent.cli import ConsoleRenderer
from .test_agent import completion, tool_call
from .test_console_output import ConsoleOutputFixture
from .test_tools import LOOKUP_TOOL, LookupArguments, LookupResult, lookup_call


class CustomToolOutputTests(ConsoleOutputFixture):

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
                agent = Agent(AgentConfig(no_default_tools=no_default_tools),
                    client=self.client, sandbox=self.agent.sandbox, tools=[LOOKUP_TOOL])
                chat = agent.new_chat()
                self.assertEqual(chat.run('question', response_format=response_format, on_message=self.renderer if intermediate else None),
                    LookupResult(value='clé')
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
        self.renderer = ConsoleRenderer(default_tools=False)
        results :tuple[str|BaseModel, ...] = ('', 'text', 'données\n', LookupResult(value='clé'), ToolError(error='Missing entry'))
        for (intermediate, json_fallback), result in product(((False, False), (True, False), (True, True)), results):
            with self.subTest(intermediate=intermediate, json_fallback=json_fallback, result=result):
                self.requests.clear()
                self.stderr.seek(0)
                self.stderr.truncate()
                handler = Mock(return_value=result)
                agent = Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
                    FunctionTool(name='python', description='Application callback.', arguments=PythonArguments, handler=handler),
                ])
                call = tool_call()
                self.queue(intermediate and not json_fallback, completion(calls=[call]), completion('done'))
                chat = agent.new_chat()
                self.assertEqual(chat.run('question', on_message=self.renderer if intermediate else None), 'done')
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
                agent = Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
                    FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler),
                ])
                chat = agent.new_chat()
                before = chat.messages
                self.queue(intermediate and not json_fallback, completion(calls=[lookup_call(arguments='{"key":1,"suffix":""}')]))
                with patch.object(agent, 'dispatch', wraps=agent.dispatch) as dispatch:
                    with self.assertRaises(ValidationError):
                        chat.run('question', response_format=LookupResult, on_message=self.renderer if intermediate else None)
                dispatch.assert_not_called()
                handler.assert_not_called()
                self.assertEqual(chat.messages, before)

    def test_final_formatting_rejects_custom_calls(self) -> None:
        for intermediate, json_fallback in ((False, False), (True, False), (True, True)):
            with self.subTest(intermediate=intermediate, json_fallback=json_fallback):
                handler = Mock(return_value='value')
                agent = Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
                    FunctionTool(name='lookup', description='', arguments=LookupArguments, handler=handler),
                ])
                self.queue(intermediate and not json_fallback, completion(calls=[lookup_call()]), completion('The value is clé.'),
                    completion(calls=[lookup_call(call_id='unexpected')]))
                chat = agent.new_chat()
                before = chat.messages
                with self.assertRaisesRegex(AgentError, 'during final formatting'):
                    chat.run('question', response_format=LookupResult, on_message=self.renderer if intermediate else None)
                handler.assert_called_once_with(LookupArguments(key='clé'))
                self.assertEqual(chat.messages, before)
