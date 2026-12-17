from functools import partial
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from openai.lib.streaming.chat import ChatCompletionStream
from pydantic import BaseModel, ValidationError

from sand_agent import Agent, AgentConfig, AgentError, FunctionTool, MessageEvent, SandboxResult
from sand_agent.agent import PythonArguments
from .test_agent import RESULT, AgentFixture, completion, tool_call
from .test_output import OutputFixture, stream_response


class Answer(BaseModel):
    total :int


class MessageTests(OutputFixture):

    def test_callbacks_and_streaming_can_be_selected_independently(self) -> None:
        for single_turn, observe, stream in product((False, True), (False, True), (None, False, True)):
            with self.subTest(single_turn=single_turn, observe=observe, stream=stream):
                events :list[MessageEvent] = []
                streaming = observe if stream is None else stream
                self.queue(streaming, completion(' \né.\n'))
                if single_turn:
                    answer = self.agent.ask('question', on_message=events.append if observe else None, stream=stream)
                else:
                    answer = self.agent.new_chat().run('question', on_message=events.append if observe else None, stream=stream)
                self.assertEqual(answer, ' \né.\n')
                self.assertEqual(json.loads(self.requests[-1].content).get('stream', False), streaming)
                self.assertEqual([(event.category, event.kind, event.text) for event in events],
                    ([('assistant', 'delta', answer)] if streaming else []) + [('assistant', 'complete', answer)] if observe else [])
                self.assertTrue(all(not event.response_index and event.phase == 'generation' for event in events))
                self.assertEqual(self.stdout.getvalue(), '')
                self.assertEqual(self.stderr.getvalue(), '')

    def test_reasoning_and_refusal_have_distinct_categories_and_exact_text(self) -> None:
        events :list[MessageEvent] = []
        self.responses.append(stream_response({'reasoning_content': '  Thinking\n'}, {'refusal': 'Cannot '}, {'refusal': 'comply.\n'}))
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('question', on_message=events.append), 'Cannot comply.\n')
        self.assertEqual([(event.category, event.kind, event.text) for event in events], [
            ('reasoning', 'delta', '  Thinking\n'), ('refusal', 'delta', 'Cannot '), ('refusal', 'delta', 'comply.\n'),
            ('reasoning', 'complete', '  Thinking\n'), ('refusal', 'complete', 'Cannot comply.\n'),
        ])
        self.assertEqual(chat.last_refusal, 'Cannot comply.\n')
        self.assertEqual(self.stderr.getvalue(), '')

    def test_completed_text_is_authoritative_even_without_matching_deltas(self) -> None:
        for deltas, final in ((True, 'corrected\n'), (True, ''), (False, 'answer')):
            with self.subTest(deltas=deltas, final=final):
                events :list[MessageEvent] = []
                self.responses.append(stream_response({'content': 'partial'} if deltas else {'reasoning_content': 'Thinking'}))
                with patch.object(ChatCompletionStream, 'get_final_completion', return_value=completion(final)):
                    self.assertEqual(self.agent.ask('question', on_message=events.append), final)
                self.assertEqual(events[-1].kind, 'complete')
                self.assertEqual(events[-1].category, 'assistant')
                self.assertEqual(events[-1].text, final)
                self.assertEqual(self.stderr.getvalue(), '')

    def test_tool_messages_and_formatting_include_context_and_independent_results(self) -> None:
        events :list[MessageEvent] = []
        self.queue(True, completion('Working.', calls=[tool_call()]), completion('The total is 42.'), completion('{"total":42}'))
        def execute(_code :str, *, tmpdir :Path) -> SandboxResult:
            self.assertTrue(tmpdir.is_dir())
            self.assertEqual(events[-1].category, 'tool_call')
            self.assertEqual(events[-1].call_id, 'call-1')
            return RESULT
        self.run_tool.side_effect = execute
        chat = self.agent.new_chat()
        self.assertEqual(chat.run('Calculate', response_format=Answer, on_message=events.append), Answer(total=42))
        self.assertEqual([(event.category, event.kind, event.response_index, event.phase) for event in events], [
            ('prompt', 'complete', 0, 'generation'),
            ('assistant', 'delta', 0, 'generation'), ('assistant', 'complete', 0, 'generation'),
            ('tool_call', 'complete', 0, 'generation'), ('tool_result', 'complete', 0, 'generation'),
            ('assistant', 'delta', 1, 'generation'), ('assistant', 'complete', 1, 'generation'),
            ('prompt', 'complete', 2, 'formatting'),
            ('assistant', 'delta', 2, 'formatting'), ('assistant', 'complete', 2, 'formatting'),
        ])
        self.assertEqual([event.category for event in events if event.is_default_tool], ['tool_call', 'tool_result'])
        call_event = events[3]
        self.assertEqual(call_event.tool_name, 'python')
        self.assertEqual(call_event.text, tool_call().function.arguments)
        result_event = events[4]
        self.assertEqual(result_event.call_id, 'call-1')
        self.assertEqual(result_event.tool_name, 'python')
        self.assertEqual(result_event.text, RESULT.model_dump_json())
        self.assertEqual(json.loads(result_event.model_dump_json())['result'], RESULT.model_dump())
        result = result_event.result
        assert isinstance(result, SandboxResult)
        result.output = 'changed by observer'
        self.assertEqual(RESULT.output, '42\n')
        self.assertEqual(chat.messages[4].get('content'), RESULT.model_dump_json())
        with self.assertRaises(ValidationError):
            result_event.text = 'changed'
        self.assertEqual(self.stdout.getvalue(), '')
        self.assertEqual(self.stderr.getvalue(), '')

    def test_replacements_are_not_default_tools(self) -> None:
        events :list[MessageEvent] = []
        with Agent(AgentConfig(no_default_tools=True), client=self.client, tools=[
                FunctionTool(name=name, description='Echo code.', arguments=PythonArguments, handler=lambda args: args.code)
                for name in ('python', 'bash')]) as agent:
            self.queue(False, completion(calls=[tool_call(), tool_call(name='bash', call_id='call-2')]), completion('done'))
            agent.ask('question', on_message=events.append, stream=False)
        self.assertEqual([event.tool_name for event in events if event.tool_name], ['python', 'python', 'bash', 'bash'])
        self.assertFalse(any(event.is_default_tool for event in events))

    def test_callback_failures_close_streams_and_preserve_history_and_completed_effects(self) -> None:
        def execute(effect :Path, _code :str, *, tmpdir :Path) -> SandboxResult:
            self.assertTrue(tmpdir.is_dir())
            effect.write_text('completed', encoding='utf-8')
            return RESULT
        def observe(seen :list[MessageEvent], failure :str, error :BaseException, event :MessageEvent) -> None:
            seen.append(event)
            if event.category == failure or event.category == 'assistant' and event.kind == failure:
                raise error
        for failure, error in product(('delta', 'complete', 'tool_call', 'tool_result'), (RuntimeError('observer failed'), KeyboardInterrupt())):
            with self.subTest(failure=failure, error=error):
                self.run_tool.reset_mock()
                effect = self.workdir / f"{failure}-{type(error).__name__}.txt"
                self.run_tool.side_effect = partial(execute, effect)
                chat = self.agent.new_chat()
                previous = completion()
                previous.choices[0].message.refusal = 'Previous refusal'
                self.queue(False, previous)
                chat.run('previous')
                before = chat.messages
                response = stream_response({'tool_calls': [{'index': 0, **tool_call().model_dump()}]}, finish_reason='tool_calls') \
                    if failure.startswith('tool_') else stream_response({'content': 'partial'})
                self.responses.append(response)
                seen :list[MessageEvent] = []
                with self.assertRaises(type(error)) as raised:
                    chat.run('question', on_message=partial(observe, seen, failure, error))
                self.assertIs(raised.exception, error)
                self.assertTrue(response.is_closed)
                self.assertEqual(chat.messages, before)
                self.assertEqual(chat.last_refusal, 'Previous refusal')
                self.assertEqual(self.run_tool.call_count, int(failure == 'tool_result'))
                chat.reset()
                self.assertEqual(effect.exists(), failure == 'tool_result')
                self.assertEqual(seen[-1].text, RESULT.model_dump_json() if failure == 'tool_result'
                    else tool_call().function.arguments if failure == 'tool_call' else 'partial')
                self.assertEqual(self.stderr.getvalue(), '')

    def test_injected_prompt_callback_failure_precedes_the_request(self) -> None:
        chat = self.agent.new_chat()
        before = chat.messages
        def observe(event :MessageEvent) -> None:
            self.assertEqual(event.category, 'prompt')
            raise RuntimeError('prompt observer failed')
        with self.assertRaisesRegex(RuntimeError, 'prompt observer failed'):
            chat.run('question', response_format=Answer, on_message=observe)
        self.assertEqual(chat.messages, before)
        self.assertEqual(self.requests, [])

    def test_incomplete_streams_emit_only_provisional_text(self) -> None:
        events :list[MessageEvent] = []
        self.responses.append(stream_response({'content': 'partial'}, finish_reason='length'))
        chat = self.agent.new_chat()
        before = chat.messages
        with self.assertRaisesRegex(AgentError, 'Incomplete completion: length'):
            chat.run('question', on_message=events.append)
        self.assertEqual([(event.kind, event.text) for event in events], [('delta', 'partial')])
        self.assertEqual(chat.messages, before)
        self.assertEqual(self.stderr.getvalue(), '')

    def test_callbacks_are_independent_between_chats_and_turns(self) -> None:
        first = self.agent.new_chat()
        second = self.agent.new_chat()
        first_events :list[MessageEvent] = []
        second_events :list[MessageEvent] = []
        self.queue(False, completion('one'), completion('two'), completion('three'), completion('four'))
        first.run('first', on_message=first_events.append, stream=False)
        second.run('second', on_message=second_events.append, stream=False)
        first.run('third')
        first.run('fourth', on_message=second_events.append, stream=False)
        self.assertEqual([event.text for event in first_events], ['one'])
        self.assertEqual([event.text for event in second_events], ['two', 'four'])
        self.assertTrue(all(not event.response_index for event in first_events + second_events))
        self.assertEqual(len(first.messages), 7)
        self.assertEqual(len(second.messages), 3)

    def test_last_refusal_changes_only_on_success_or_reset(self) -> None:
        chat = self.agent.new_chat()
        self.assertIsNone(chat.last_refusal)
        refused = completion()
        refused.choices[0].message.refusal = 'Cannot comply.'
        self.queue(False, refused, completion('answer'), refused)
        chat.run('first')
        self.assertEqual(chat.last_refusal, 'Cannot comply.')
        chat.run('second')
        self.assertIsNone(chat.last_refusal)
        chat.run('third')
        chat.reset()
        self.assertIsNone(chat.last_refusal)

    def test_importing_the_library_does_not_import_terminal_packages(self) -> None:
        subprocess.run([sys.executable, '-c',
            "import sand_agent, sys; assert not {'termcolor', 'prompt_toolkit'} & sys.modules.keys()"],
            check=True, capture_output=True)


class WorkspaceInstructionTests(AgentFixture):

    def test_explicit_instructions_bypass_discovery_and_survive_reset(self) -> None:
        for no_default_tools, instructions in product((False, True), ('', 'Keep données in /work.\n')):
            with self.subTest(no_default_tools=no_default_tools, instructions=instructions):
                agent = Agent(AgentConfig(no_default_tools=no_default_tools), client=self.client, sandbox=self.agent.sandbox)
                self.create.return_value = completion('answer')
                with patch('sand_agent.agent.os.open', side_effect=AssertionError('Filesystem discovery must be bypassed')):
                    chat = agent.new_chat(system_prompt='Custom prompt', workspace_instructions=instructions)
                    initial = chat.messages
                    self.assertEqual(len(initial), 2 if instructions else 1)
                    if instructions:
                        self.assertIn(instructions, str(initial[1].get('content')))
                    self.assertEqual(chat.run('question'), 'answer')
                    chat.reset()
                    self.assertEqual(chat.messages, initial)
