import json
from itertools import product
from typing import assert_type
from unittest.mock import ANY, patch

import httpx2
from openai import Omit, OpenAI, omit
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel

from sand_agent import Agent, AgentConfig, AgentError, LLMConfig, MessageEvent
from .test_agent import RESULT, completion, tool_call
from .test_output import OutputFixture


class Total(BaseModel):
    total :int


class Label(BaseModel):
    label :str


class PydanticOutputTests(OutputFixture):

    def test_generation_options_are_sent_on_every_request(self) -> None:
        formats :tuple[ResponseFormat|type[Total]|Omit, ...] = (omit, {'type': 'json_object'}, Total)
        for intermediate, no_default_tools, effort, max_tokens, reasoning_budget in product(
                (False, True), (False, True), (None, 'none', 'high'), (None, 8192), (None, 0, 4096)):
            for response_format in formats:
                with self.subTest(streaming=intermediate, no_default_tools=no_default_tools, effort=effort, response_format=response_format,
                        max_tokens=max_tokens, reasoning_budget=reasoning_budget):
                    self.requests.clear()
                    if not no_default_tools:
                        self.queue(intermediate, completion(calls=[tool_call()]))
                        if not isinstance(response_format, Omit):
                            self.queue(intermediate, completion('The total is 42.'))
                    self.queue(intermediate, completion('{"total":42}'))
                    agent = Agent(AgentConfig(llm=LLMConfig.model_validate({
                        'reasoning_effort': effort, 'max_tokens': max_tokens, 'reasoning_budget': reasoning_budget,
                    }),
                        no_default_tools=no_default_tools), client=self.client, sandbox=self.agent.sandbox)
                    self.assertEqual(agent.ask('Calculate a total', response_format=response_format, stream=intermediate),
                        Total(total=42) if isinstance(response_format, type) else '{"total":42}')
                    self.assertEqual(len(self.requests), 1 if no_default_tools else 2 if isinstance(response_format, Omit) else 3)
                    for request in self.requests:
                        sent = json.loads(request.content)
                        if effort is None:
                            self.assertNotIn('reasoning_effort', sent)
                        else:
                            self.assertEqual(sent['reasoning_effort'], effort)
                        if max_tokens is None:
                            self.assertNotIn('max_tokens', sent)
                        else:
                            self.assertEqual(sent['max_tokens'], max_tokens)
                        if reasoning_budget is None:
                            self.assertNotIn('reasoning_budget_tokens', sent)
                            self.assertNotIn('reasoning_budget_message', sent)
                        else:
                            self.assertEqual(sent['reasoning_budget_tokens'], reasoning_budget)
                            self.assertEqual(sent['reasoning_budget_message'],
                                '\nI have checked enough. I will now provide only the requested final answer.\n')

    def test_no_default_tools_returns_each_format_in_one_request(self) -> None:
        formats :tuple[ResponseFormat|type[Total]|Omit, ...] = (
            omit, {'type': 'text'}, {'type': 'json_object'},
            {'type': 'json_schema', 'json_schema': {'name': 'total', 'schema': {
                'type': 'object', 'properties': {'total': {'type': 'integer'}}, 'required': ['total'],
            }}}, Total,
        )
        for intermediate in (False, True):
            for response_format in formats:
                with self.subTest(streaming=intermediate, response_format=response_format):
                    self.requests.clear()
                    self.queue(intermediate, completion('{"total":42}'))
                    agent = Agent(AgentConfig(no_default_tools=True, max_steps=1, system_prompt='Custom prompt'),
                        client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    self.assertEqual(chat.run('Answer', response_format=response_format, stream=intermediate),
                        Total(total=42) if isinstance(response_format, type) else '{"total":42}')
                    self.assertEqual(len(self.requests), 1)
                    sent = json.loads(self.requests[0].content)
                    self.assertNotIn('tools', sent)
                    self.assertEqual(sent['tool_choice'], 'none')
                    self.assertEqual(sent['messages'], [
                        {'role': 'system', 'content': 'Custom prompt'}, {'role': 'user', 'content': 'Answer'},
                    ])
                    if isinstance(response_format, Omit):
                        self.assertNotIn('response_format', sent)
                    elif isinstance(response_format, type):
                        self.assertEqual(sent['response_format']['json_schema']['name'], 'Total')
                        self.assertTrue(sent['response_format']['json_schema']['strict'])
                    else:
                        self.assertEqual(sent['response_format'], response_format)
                    self.assertEqual(len(chat.messages), 3)
                    self.assertEqual(chat.messages[-1].get('content'), '{"total":42}')
                    self.assertNotIn('parsed', chat.messages[-1])
        self.run_tool.assert_not_called()

    def test_json_fallback_preserves_pydantic_parsing_and_tool_loop(self) -> None:
        for no_default_tools in (False, True):
            with self.subTest(no_default_tools=no_default_tools):
                self.requests.clear()
                events :list[MessageEvent] = []
                if not no_default_tools:
                    self.queue(False, completion(calls=[tool_call()]), completion('The total is 42.'))
                self.queue(False, completion('{"total":42}'))
                agent = Agent(AgentConfig(no_default_tools=no_default_tools), client=self.client, sandbox=self.agent.sandbox)
                self.assertEqual(agent.ask('Calculate', response_format=Total, on_message=events.append), Total(total=42))
                self.assertEqual(len(self.requests), 1 if no_default_tools else 3)
                for request in self.requests:
                    self.assertTrue(json.loads(request.content)['stream'])
                self.assertEqual([event.text for event in events if event.category == 'assistant' and event.text == '{"total":42}'],
                    ['{"total":42}'])
                self.assertEqual(self.stderr.getvalue(), '')
        self.run_tool.assert_called_once_with('print(42)', tmpdir=ANY)

    def test_no_default_tools_rejects_calls_without_changing_history(self) -> None:
        formats :tuple[ResponseFormat|type[Total]|Omit, ...] = (omit, {'type': 'json_object'}, Total)
        for intermediate in (False, True):
            for response_format in formats:
                for reason in ('stop', 'tool_calls'):
                    with self.subTest(streaming=intermediate, response_format=response_format, finish_reason=reason):
                        response = completion(calls=[tool_call(), tool_call(name='bash', call_id='call-2')])
                        response.choices[0].finish_reason = reason
                        self.queue(intermediate, response)
                        agent = Agent(AgentConfig(no_default_tools=True),
                            client=self.client, sandbox=self.agent.sandbox)
                        chat = agent.new_chat()
                        before = chat.messages
                        with patch.object(agent, 'dispatch') as dispatch:
                            with self.assertRaisesRegex(AgentError, 'requested tools while tools are disabled'):
                                chat.run('Answer', response_format=response_format, stream=intermediate)
                        dispatch.assert_not_called()
                        self.assertEqual(chat.messages, before)
        self.run_tool.assert_not_called()

    def test_return_type_and_strictness_can_change_each_turn(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.requests.clear()
                self.queue(intermediate, completion('The total is 42.'), completion('{"total":42}'),
                    completion('The label is done.'), completion('{"label":"done"}'),
                    completion('Some arbitrary data.'), completion('{"arbitrary":[true,1]}'), completion('plain text'))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                total = assert_type(chat.run('Calculate a total', response_format=Total, stream=intermediate), Total)
                self.assertEqual(total.total, 42)
                label = assert_type(chat.run('Give it a label', response_format=Label, stream=intermediate), Label)
                self.assertEqual(label.label, 'done')
                text = assert_type(chat.run('Answer as JSON', response_format={
                    'type': 'json_schema', 'json_schema': {'name': 'anything', 'schema': {'type': 'object'}},
                }, stream=intermediate), str)
                self.assertEqual(text, '{"arbitrary":[true,1]}')
                self.assertEqual(assert_type(chat.run('Now answer normally', stream=intermediate), str), 'plain text')
                sent = [json.loads(request.content) for request in self.requests]
                self.assertEqual(len(sent), 7)
                self.assertEqual([sent[index]['response_format']['json_schema']['name'] for index in (1, 3)], ['Total', 'Label'])
                for request in (sent[1], sent[3]):
                    self.assertTrue(request['response_format']['json_schema']['strict'])
                    self.assertFalse(request['response_format']['json_schema']['schema']['additionalProperties'])
                for request in (sent[0], sent[2]):
                    self.assertTrue(all(tool['function']['strict'] for tool in request['tools']))
                    self.assertEqual(request['tools'][1]['function']['parameters']['required'], ['code', 'stdin'])
                for request in (sent[4], sent[6]):
                    self.assertTrue(all('strict' not in tool['function'] for tool in request['tools']))
                    self.assertEqual(request['tools'][1]['function']['parameters']['required'], ['code'])
                for index in (0, 2, 4, 6):
                    self.assertNotIn('response_format', sent[index])
                for index in (1, 3, 5):
                    self.assertNotIn('tools', sent[index])
                    self.assertEqual(sent[index]['tool_choice'], 'none')
                self.assertNotIn('response_format', sent[-1])
                self.assertEqual(chat.messages[5].get('content'), '{"total":42}')
                self.assertEqual(chat.messages[10].get('content'), '{"label":"done"}')
                self.assertTrue(all('parsed' not in message for message in chat.messages))

    def test_ask_returns_the_model(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.queue(intermediate, completion('The total is 42.'), completion('{"total":42}'))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                result = assert_type(agent.ask('Calculate a total', response_format=Total, stream=intermediate), Total)
                self.assertEqual(result.total, 42)

    def test_strict_tools_preserve_metadata_and_clean_history(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.requests.clear()
                response = completion(calls=[tool_call(), tool_call('cat >x.txt', name='bash', stdin='42', call_id='call-2')])
                response.choices[0].message = ChatCompletionMessage.model_validate({
                    **response.choices[0].message.model_dump(),
                    'reasoning_content': 'Thinking', 'provider_state': {'token': 'opaque'},
                })
                draft = completion('The total is 42.')
                draft.choices[0].message = ChatCompletionMessage.model_validate({
                    **draft.choices[0].message.model_dump(), 'provider_state': {'draft': 'opaque'},
                })
                self.queue(intermediate, response, draft, completion('{"total":42}'), completion('follow-up'))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                with patch.object(agent.sandbox, 'run_bash', return_value=RESULT) as run_bash:
                    self.assertEqual(chat.run('Use both tools', response_format=Total, stream=intermediate), Total(total=42))
                run_bash.assert_called_once_with('cat >x.txt', '42', tmpdir=chat.tmpdir)
                self.assertEqual(len(self.requests), 3)
                for request in self.requests[:2]:
                    self.assertTrue(all(tool['function']['strict'] for tool in json.loads(request.content)['tools']))
                    self.assertNotIn('response_format', json.loads(request.content))
                self.assertNotIn('tools', json.loads(self.requests[-1].content))
                assistant = chat.messages[3]
                self.assertEqual(assistant.get('reasoning_content'), 'Thinking')
                self.assertEqual(assistant.get('provider_state'), {'token': 'opaque'})
                sent_assistant = json.loads(self.requests[-1].content)['messages'][3]
                for tool in sent_assistant['tool_calls']:
                    self.assertNotIn('parsed_arguments', tool['function'])
                self.assertNotIn('parsed', sent_assistant)
                self.assertIn('"total"', json.loads(self.requests[0].content)['messages'][2]['content'])
                self.assertEqual(chat.run('Continue normally', stream=intermediate), 'follow-up')
                self.assertEqual(json.loads(self.requests[-1].content)['messages'][3], assistant)
                self.assertEqual(json.loads(self.requests[-1].content)['messages'][6]['provider_state'], {'draft': 'opaque'})

    def test_bash_command_alias_is_accepted_without_advertising(self) -> None:
        for intermediate, strict in product((False, True), (False, True)):
            with self.subTest(streaming=intermediate, strict=strict):
                self.requests.clear()
                call = tool_call(name='bash')
                call.function.arguments = '{"command":"printf 42"}'
                self.queue(intermediate, completion(calls=[call]), completion('42'))
                if strict:
                    self.queue(intermediate, completion('{"total":42}'))
                chat = self.agent.new_chat()
                with patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT) as run_bash:
                    self.assertEqual(chat.run('Calculate', response_format=Total if strict else omit, stream=intermediate),
                        Total(total=42) if strict else '42')
                run_bash.assert_called_once_with('printf 42', '', tmpdir=chat.tmpdir)
                schema = json.loads(self.requests[0].content)['tools'][1]['function']
                self.assertEqual(set(schema['parameters']['properties']), {'code', 'stdin'})
                self.assertEqual(schema['parameters']['required'], ['code', 'stdin'] if strict else ['code'])
                self.assertNotIn('command', schema['description'])
                self.assertEqual(json.loads(self.requests[1].content)['messages'][-2]['tool_calls'][0]['function']['arguments'],
                    call.function.arguments)
        self.run_tool.assert_not_called()

    def test_refusal_and_missing_parsed_response_leave_history_unchanged(self) -> None:
        refused = completion()
        refused.choices[0].message.refusal = 'Cannot answer'
        for intermediate in (False, True):
            for response, error in ((refused, 'Model refused: Cannot answer'), (completion(''), 'did not return a parsed response')):
                with self.subTest(streaming=intermediate, error=error):
                    self.queue(intermediate, completion('Finished.'), response)
                    agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    with self.assertRaisesRegex(AgentError, error):
                        chat.run('Answer', response_format=Total, stream=intermediate)
                    self.assertEqual(chat.messages, before)

    def test_invalid_model_responses_and_tool_arguments_propagate(self) -> None:
        invalid_call = tool_call()
        invalid_call.function.arguments = '{'
        for intermediate in (False, True):
            for response in (completion('{'), completion('{"total":"invalid"}'), completion(calls=[invalid_call])):
                with self.subTest(streaming=intermediate, response=response):
                    if response.choices[0].message.tool_calls:
                        self.queue(intermediate, response)
                    else:
                        self.queue(intermediate, completion('Finished.'), response)
                    agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    with self.assertRaises(ValueError):
                        chat.run('Answer', response_format=Total, stream=intermediate)
                    self.assertEqual(chat.messages, before)
        self.run_tool.assert_not_called()

    def test_code_validation_can_still_return_a_recoverable_tool_error(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.queue(intermediate, completion(calls=[tool_call('bad\x00code')]), completion('The total is zero.'), completion('{"total":0}'))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                self.assertEqual(chat.run('Answer', response_format=Total, stream=intermediate), Total(total=0))
                self.assertIn('NUL', str(chat.messages[4].get('content')))
        self.run_tool.assert_not_called()

    def test_incomplete_responses_raise_agent_error_with_token_limits(self) -> None:
        formats :tuple[Omit|type[Total], ...] = (omit, Total)
        for intermediate, response_format in product((False, True), formats):
            for reason in ('length', 'content_filter'):
                with self.subTest(streaming=intermediate, response_format=response_format, reason=reason):
                    response = completion('{"total":42}')
                    response.choices[0].finish_reason = reason
                    self.queue(intermediate, response)
                    agent = Agent(AgentConfig(llm=LLMConfig(max_tokens=1, reasoning_budget=0)),
                        client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    with self.assertRaisesRegex(AgentError, f"Incomplete completion: {reason}"):
                        chat.run('Answer', response_format=response_format, stream=intermediate)
                    self.assertEqual(chat.messages, before)

    def test_llama_cpp_schema_precedence_does_not_disable_tools(self) -> None:
        response_format :ResponseFormat = {
            'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': {'type': 'object'}},
        }
        def respond(request :httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            body = json.loads(request.content)
            # Emulate Gemma 4's JSON grammar taking precedence over native tool calls.
            if body.get('tools') and body.get('response_format', {}).get('type') in {'json_schema', 'json_object'}:
                response = completion('{"action":"python","action_input":"print(42)"}')
            elif body.get('tools'):
                response = completion('The answer is 42.') if body['messages'][-1]['role'] == 'tool' else completion(calls=[tool_call()])
            else:
                self.assertIn('response_format', body)
                response = completion('{"answer":42}')
            return httpx2.Response(200, json=response.model_dump())
        with OpenAI(api_key='test-key', http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            # Establish that sending both fields reproduces the reported failure.
            control = client.chat.completions.create(
                model='test-model', messages=[{'role': 'user', 'content': 'Calculate'}],
                tools=[self.agent.tools[0].schema()], response_format=response_format,
            )
            self.assertFalse(control.choices[0].message.tool_calls)
            self.assertIn('action_input', control.choices[0].message.content or '')
            agent = Agent(AgentConfig(), client=client, sandbox=self.agent.sandbox)
            self.assertEqual(agent.ask('Calculate', response_format=response_format), '{"answer":42}')
        self.run_tool.assert_called_once_with('print(42)', tmpdir=ANY)
        self.assertEqual(len(self.requests), 4)

    def test_final_formatting_consumes_step_budget(self) -> None:
        for intermediate in (False, True):
            for limit in (2, 3):
                with self.subTest(streaming=intermediate, max_steps=limit):
                    self.requests.clear()
                    self.run_tool.reset_mock()
                    self.queue(intermediate, completion(calls=[tool_call()]), completion('The total is 42.'))
                    if limit == 3:
                        self.queue(intermediate, completion('{"total":42}'))
                    agent = Agent(AgentConfig(max_steps=limit, max_tool_calls=1),
                        client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    before = chat.messages
                    if limit == 2:
                        with self.assertRaisesRegex(AgentError, 'step limit'):
                            chat.run('Calculate', response_format=Total, stream=intermediate)
                        self.assertEqual(chat.messages, before)
                    else:
                        self.assertEqual(chat.run('Calculate', response_format=Total, stream=intermediate), Total(total=42))
                    self.run_tool.assert_called_once()
                    self.assertEqual(len(self.requests), limit)

    def test_preliminary_refusal_is_not_reformatted(self) -> None:
        formats :tuple[type[Total], ResponseFormat] = (Total, {'type': 'json_object'})
        refused = completion()
        refused.choices[0].message.refusal = 'Cannot answer'
        for intermediate in (False, True):
            for response_format in formats:
                with self.subTest(streaming=intermediate, response_format=response_format):
                    self.requests.clear()
                    self.queue(intermediate, refused)
                    agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                    chat = agent.new_chat()
                    if isinstance(response_format, type):
                        with self.assertRaisesRegex(AgentError, 'Model refused: Cannot answer'):
                            chat.run('Answer', response_format=response_format, stream=intermediate)
                    else:
                        self.assertEqual(chat.run('Answer', response_format=response_format, stream=intermediate), 'Cannot answer')
                    self.assertEqual(len(self.requests), 1)

    def test_final_formatting_cannot_execute_tools(self) -> None:
        for intermediate in (False, True):
            with self.subTest(streaming=intermediate):
                self.queue(intermediate, completion('The total is 42.'), completion(calls=[tool_call()]))
                agent = Agent(AgentConfig(), client=self.client, sandbox=self.agent.sandbox)
                chat = agent.new_chat()
                before = chat.messages
                with self.assertRaisesRegex(AgentError, 'requested tools during final formatting'):
                    chat.run('Calculate', response_format=Total, stream=intermediate)
                self.assertEqual(chat.messages, before)
                self.assertNotIn('tools', json.loads(self.requests[-1].content))
                self.assertEqual(json.loads(self.requests[-1].content)['tool_choice'], 'none')
        self.run_tool.assert_not_called()
