from functools import partial
from io import StringIO
import json
from unittest.mock import patch

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.input.typeahead import store_typeahead
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import create_output

from sand_agent import Agent, FunctionTool, ToolError
from sand_agent.cli import main
from .test_agent import RESULT, completion, tool_call
from .test_cli import CLIFixture
from .test_output import OutputFixture

# spell: ignore firt Quel fichier

class QuestionsCLITests(CLIFixture):

    def test_invalid_arguments_do_not_prompt(self) -> None:
        self.chat.run.return_value = 'done'
        with patch('sys.argv', ['sandy', '--questions', 'task']):
            main()
        tools = self.agent_factory.call_args.kwargs['tools']
        self.assertEqual(len(tools), 1)
        self.assertIsInstance(tools[0], FunctionTool)
        for arguments in ('{', '{}', '{"question":1}', '{"question":""}', '{"question":"x","choices":[]}'):
            with self.subTest(arguments=arguments):
                self.assertEqual(tools[0].invoke(arguments), ToolError(
                    error='Invalid arguments for tool ask_user; expected JSON matching its schema'))
        self.session.prompt.assert_not_called()
        self.assertEqual(self.stderr.getvalue(), '')

    def test_questions_require_terminal_stdin_before_startup(self) -> None:
        for prompt_args in ([], ['task']):
            with self.subTest(prompt_args=prompt_args), patch('sys.stdin', StringIO('task')) as stdin:
                with patch('sys.argv', ['sandy', '--questions', *prompt_args]), self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(stdin.tell(), 0)
        self.assertIn('--questions requires stdin to be connected to a terminal', self.stderr.getvalue())
        self.load.assert_not_called()
        self.agent_factory.assert_not_called()
        self.session.prompt.assert_not_called()
        self.assertEqual(self.output.getvalue(), '')

    def test_canceling_a_question_exits_and_closes_the_agent(self) -> None:
        def run(_prompt :str, **_kwargs :object) -> None:
            self.agent_factory.call_args.kwargs['tools'][0].invoke('{"question":"Which file?"}')
        self.chat.run.side_effect = run
        for prompt_args in (['task'], []):
            for error in (EOFError, KeyboardInterrupt):
                with self.subTest(prompt_args=prompt_args, error=error), patch('sys.argv', ['sandy', '--questions', *prompt_args]):
                    self.agent_factory.reset_mock()
                    self.session.prompt.side_effect = [error] if prompt_args else ['task', error]
                    main()
                    self.agent_factory.return_value.__exit__.assert_called_once()
                    self.chat.run.assert_called_once()
        self.assertEqual(self.output.getvalue(), '\n' * 4)
        self.assertEqual(self.stderr.getvalue().count('### Question\nWhich file?\n'), 4)


class QuestionRoundTripTests(OutputFixture):

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.dict('os.environ', {'NO_COLOR': '1'}))
        self.enterContext(patch('sand_agent.cli.sys.stdin.isatty', return_value=True))
        self.enterContext(patch('sand_agent.cli.AgentConfig.from_file', return_value=self.agent.config))
        self.enterContext(patch.object(self.agent.sandbox, 'run_bash', return_value=RESULT))
        self.enterContext(patch('sand_agent.cli.Agent', side_effect=partial(Agent, client=self.client, sandbox=self.agent.sandbox)))

    def test_questions_and_answers_round_trip_in_cli_modes(self) -> None:
        question = 'Quel fichier ?\nInclude the full path.'
        answer = ' \tDonnées $text "quoted"\nsecond line\n'
        call = tool_call(name='ask_user')
        call.function.arguments = json.dumps({'question': question})
        for flags in ([], ['--verbose'], ['--plain', 'Ask questions.'], ['--json'], ['--plain', 'Ask questions.', '--verbose', '--json']):
            for prompt_args in (['task'], []):
                with self.subTest(flags=flags, prompt_args=prompt_args):
                    self.stdout.seek(0)
                    self.stdout.truncate()
                    self.stderr.seek(0)
                    self.stderr.truncate()
                    request_index = len(self.requests)
                    self.queue('--verbose' in flags, completion(calls=[call]), completion('done'))
                    if '--json' in flags:
                        self.queue('--verbose' in flags, completion('{"answer":"done"}'))
                    with (
                        patch('sys.argv', ['sandy', '--questions', *flags, *prompt_args]),
                        patch('sand_agent.cli.PromptSession') as factory,
                        patch('sand_agent.cli.create_output', wraps=create_output) as output_factory,
                    ):
                        factory.return_value.app.input.fileno.return_value = -1
                        factory.return_value.prompt.side_effect = [answer] if prompt_args else ['task', answer, EOFError]
                        main()
                        output_factory.assert_called_once_with(stdout=self.stderr)
                    expected = '{"answer":"done"}' if '--json' in flags else 'done'
                    self.assertEqual(self.stdout.getvalue(), expected + '\n' + ('' if prompt_args else '\n'))
                    self.assertIn(f"### Question\n{question}\n", self.stderr.getvalue())
                    first = json.loads(self.requests[request_index].content)
                    names = [tool['function']['name'] for tool in first['tools']]
                    self.assertEqual(names, ['ask_user'] if '--plain' in flags else ['python', 'bash', 'ask_user'])
                    self.assertEqual([line for line in self.stderr.getvalue().splitlines() if line.startswith('Tools: ')],
                        [f"Tools: {', '.join(names)}"] if '--verbose' in flags else [])
                    parameters = first['tools'][-1]['function']['parameters']
                    self.assertEqual(parameters['required'], ['question'])
                    self.assertEqual(list(parameters['properties']), ['question'])
                    self.assertEqual(parameters['properties']['question']['type'], 'string')
                    self.assertFalse(parameters['additionalProperties'])
                    followup = json.loads(self.requests[request_index + 1].content)
                    self.assertEqual(followup['messages'][3], {'role': 'tool', 'tool_call_id': call.id, 'content': answer})
        self.run_tool.assert_not_called()

    def test_terminal_answer_editing_and_stderr_prompt(self) -> None:
        call = tool_call(name='ask_user')
        call.function.arguments = '{"question":"Which file?"}'
        self.queue(False, completion(calls=[call]), completion('done'))
        with create_pipe_input() as pipe, create_app_session(input=pipe):
            with patch('sys.argv', ['sandy', '--questions', 'task']):
                store_typeahead(pipe, [KeyPress('x'), KeyPress(Keys.ControlM)])
                # Insert the missing 's' before submitting the edited answer.
                pipe.send_text('firt\x1b[Ds\n')
                main()
        self.assertEqual(json.loads(self.requests[1].content)['messages'][3]['content'], 'first')
        self.assertIn('### Question\nWhich file?\n', self.stderr.getvalue())
        self.assertIn('Answer:', self.stderr.getvalue())
        self.assertEqual(self.stdout.getvalue(), 'done\n')
