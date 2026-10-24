from contextlib import redirect_stdout
from io import StringIO
import runpy
import unittest
from unittest.mock import patch

from sb_py_agent import AgentConfig
from sb_py_agent.cli import main


class CLITests(unittest.TestCase):

    def setUp(self) -> None:
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.load = self.enterContext(patch('sb_py_agent.cli.AgentConfig.from_file', return_value=AgentConfig()))
        self.agent_factory = self.enterContext(patch('sb_py_agent.cli.Agent'))
        self.agent = self.agent_factory.return_value.__enter__.return_value
        self.chat = self.agent.new_chat.return_value

    def test_single_turn(self) -> None:
        self.chat.run.return_value = 'answer'
        with patch('sys.argv', ['sb-py-agent', '--config', 'custom.json5', 'question']):
            main()
        self.load.assert_called_once_with('custom.json5')
        self.agent_factory.assert_called_once_with(self.load.return_value)
        self.chat.run.assert_called_once_with('question')
        self.assertEqual(self.output.getvalue(), 'answer\n')
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_verbose_enables_both_diagnostics(self) -> None:
        self.chat.run.return_value = 'answer'
        for flag in ('-v', '--verbose'):
            with self.subTest(flag=flag), patch('sys.argv', ['sb-py-agent', flag, 'question']):
                main()
                config = self.agent_factory.call_args.args[0]
                self.assertTrue(config.print_thinking)
                self.assertTrue(config.print_tool_calls)
                self.assertEqual(config.llm, self.load.return_value.llm)
        self.assertFalse(self.load.return_value.print_thinking)
        self.assertFalse(self.load.return_value.print_tool_calls)

    def test_interactive_conversation(self) -> None:
        self.chat.run.side_effect = ['one', 'two']
        with patch('sys.argv', ['sb-py-agent']), patch('builtins.input', side_effect=[' ', 'first', 'second', EOFError]):
            main()
        self.load.assert_called_once_with('config.json5')
        self.assertEqual([call.args for call in self.chat.run.call_args_list], [('first',), ('second',)])
        self.agent.new_chat.assert_called_once()
        self.assertEqual(self.output.getvalue(), 'one\ntwo\n\n')

    def test_interrupt(self) -> None:
        with patch('sys.argv', ['sb-py-agent']), patch('builtins.input', side_effect=KeyboardInterrupt):
            main()
        self.agent_factory.return_value.__exit__.assert_called_once()

    def test_module_entrypoint(self) -> None:
        with patch('sb_py_agent.cli.main') as entrypoint:
            runpy.run_module('sb_py_agent')
            entrypoint.assert_not_called()
            runpy.run_module('sb_py_agent', run_name='__main__')
        entrypoint.assert_called_once()
