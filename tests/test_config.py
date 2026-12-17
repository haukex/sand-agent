from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from sand_agent import AgentConfig, LLMConfig, SandboxConfig


class ConfigTests(unittest.TestCase):

    def test_defaults_are_independent_and_immutable(self) -> None:
        first = AgentConfig()
        second = AgentConfig()
        self.assertIsNot(first.llm, second.llm)
        self.assertIsNot(first.sandbox, second.sandbox)
        self.assertFalse(first.no_default_tools)
        # Pylint infers Pydantic's FieldInfo instead of the nested model produced by its default factory.
        self.assertEqual(first.llm.model, 'gemma-4-26b-a4b')
        # Pylint infers Pydantic's FieldInfo instead of the nested model produced by its default factory.
        self.assertEqual(first.sandbox.workdir, Path.home() / 'llm-work')
        self.assertIsNone(first.sandbox.ro_data)
        with self.assertRaises(ValidationError):
            first.max_steps = 2

    def test_example(self) -> None:
        path = Path(__file__).resolve().parent.parent / 'config.example.json5'
        config = AgentConfig.from_file(path)
        self.assertEqual(config, AgentConfig())

    def test_default_config_file(self) -> None:
        with TemporaryDirectory() as directory, patch('sand_agent.config.user_config_path', return_value=Path(directory)):
            with self.assertRaises(FileNotFoundError):
                AgentConfig.from_file()
            (Path(directory) / 'sandy.config.json5').write_text("{sandbox: {workdir: './work'}}", encoding='utf-8')
            self.assertEqual(AgentConfig.from_file().sandbox.workdir, Path(directory).resolve() / 'work')

    def test_reasoning_effort(self) -> None:
        self.assertIsNone(LLMConfig().reasoning_effort)
        for effort in (None, 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'):
            with self.subTest(effort=effort):
                self.assertEqual(LLMConfig.model_validate({'reasoning_effort': effort}).reasoning_effort, effort)

    def test_token_limits(self) -> None:
        self.assertIsNone(LLMConfig().max_tokens)
        self.assertIsNone(LLMConfig().reasoning_budget)
        for max_tokens, reasoning_budget in ((None, None), (8192, None), (None, 4096), (8192, 4096), (1, 0), (1, 4096)):
            with self.subTest(max_tokens=max_tokens, reasoning_budget=reasoning_budget):
                config = LLMConfig.model_validate({'max_tokens': max_tokens, 'reasoning_budget': reasoning_budget})
                self.assertEqual(config.max_tokens, max_tokens)
                self.assertEqual(config.reasoning_budget, reasoning_budget)

    def test_json5_and_paths(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json5'
            path.write_text(
                "{ // A comment\n sandbox: {workdir: './données', ro_data: './read only', runtime: 'runsc',},}", encoding='utf-8')
            config = AgentConfig.from_file(str(path))
            self.assertEqual(config.sandbox.workdir, Path(directory) / 'données')
            self.assertEqual(config.sandbox.ro_data, Path(directory) / 'read only')
            self.assertEqual(config.sandbox.runtime, 'runsc')
            path.write_text("{sandbox: {workdir: '~/my-work', ro_data: '~/my-data'}}", encoding='utf-8')
            self.assertEqual(AgentConfig.from_file(path).sandbox.workdir, Path.home() / 'my-work')
            self.assertEqual(AgentConfig.from_file(path).sandbox.ro_data, Path.home() / 'my-data')
            path.write_text('{}', encoding='utf-8')
            self.assertEqual(AgentConfig.from_file(path).sandbox.workdir, Path.home() / 'llm-work')
            self.assertIsNone(AgentConfig.from_file(path).sandbox.ro_data)
            path.write_text("{sandbox: {ro_data: '/absolute/data'}}", encoding='utf-8')
            self.assertEqual(AgentConfig.from_file(path).sandbox.ro_data, Path('/absolute/data'))

    def test_reject_invalid_documents(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json5'
            for document in ('{', '{} trailing', '[]', '{max_steps: 1, max_steps: 2}', '{llm: {model: "a", model: "b"}}'):
                with self.subTest(document=document):
                    path.write_text(document, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        AgentConfig.from_file(path)
            with self.assertRaises(FileNotFoundError):
                AgentConfig.from_file(Path(directory) / 'missing.json5')

    def test_reject_invalid_configuration(self) -> None:
        invalid :list[dict[str, object]] = [
            {'extra': True}, {'max_steps': 0}, {'max_tool_calls': -1}, {'max_steps': True}, {'max_steps': '2'},
            {'print_intermediate': False}, {'print_intermediate': True}, {'no_default_tools': 'yes'}, {'no_default_tools': 1},
            {'sandbox': {'stdin_limit': 0}}, {'sandbox': {'stdin_limit': True}},
            {'system_prompt': ''}, {'llm': {'timeout': float('inf')}}, {'llm': {'timeout': float('nan')}},
            {'llm': {'base_url': 'file:///tmp/foo'}}, {'llm': {'base_url': 'not a URL'}}, {'llm': {'max_retries': -1}},
            {'llm': {'timeout': 0}}, {'llm': {'model': ''}}, {'llm': {'model': 4}}, {'llm': {'api_key_env': ''}},
            {'llm': {'reasoning_effort': ''}}, {'llm': {'reasoning_effort': 'auto'}}, {'llm': {'reasoning_effort': 'HIGH'}},
            {'llm': {'reasoning_effort': 1}}, {'llm': {'reasoning_effort': True}},
            {'llm': {'max_tokens': 0}}, {'llm': {'max_tokens': -1}}, {'llm': {'max_tokens': True}}, {'llm': {'max_tokens': False}},
            {'llm': {'max_tokens': '8192'}}, {'llm': {'max_tokens': 8192.0}},
            {'llm': {'reasoning_budget': -1}}, {'llm': {'reasoning_budget': True}}, {'llm': {'reasoning_budget': False}},
            {'llm': {'reasoning_budget': '4096'}}, {'llm': {'reasoning_budget': 4096.0}},
            {'llm': {'typo': 3}}, {'sandbox': {'typo': 3}}, {'sandbox': {'runtime': ''}}, {'sandbox': {'image': ''}},
            {'sandbox': {'workdir': 123}}, {'sandbox': {'output_limit': '100'}}, {'sandbox': {'code_limit': True}},
            {'sandbox': {'ro_data': 123}}, {'sandbox': {'ro_data': True}}, {'sandbox': {'ro_data': []}},
            {'sandbox': {'time_limit': float('nan')}}, {'sandbox': {'docker_timeout': 0}}, {'sandbox': {'memory_limit': 0}},
            {'sandbox': {'pids_limit': 0}}, {'sandbox': {'nano_cpus': -1}}, {'sandbox': {'output_limit': 0}},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValidationError):
                AgentConfig.model_validate(value)

    def test_secrets(self) -> None:
        config = LLMConfig.model_validate({'api_key': 'sensitive-test-value'})
        self.assertNotIn('sensitive-test-value', repr(config))
        self.assertNotIn('sensitive-test-value', config.model_dump_json())
        self.assertEqual(config.api_key.get_secret_value(), 'sensitive-test-value')
        with self.assertRaises(ValidationError) as error:
            LLMConfig.model_validate({'api_key': ['sensitive-test-value']})
        self.assertNotIn('sensitive-test-value', str(error.exception))

    def test_construct_nested_configuration(self) -> None:
        config = AgentConfig(llm=LLMConfig(model='test-model'), sandbox=SandboxConfig(workdir=Path('/tmp/example')))
        # Pylint infers Pydantic's FieldInfo instead of the supplied nested model.
        self.assertEqual(config.llm.model, 'test-model')
        # Pylint infers Pydantic's FieldInfo instead of the supplied nested model.
        self.assertEqual(config.sandbox.workdir, Path('/tmp/example'))
