from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from sb_py_agent import AgentConfig, LLMConfig, SandboxConfig

# spell: ignore données

class ConfigTests(unittest.TestCase):

    def test_defaults_are_independent_and_immutable(self) -> None:
        first = AgentConfig()
        second = AgentConfig()
        self.assertIsNot(first.llm, second.llm)
        self.assertIsNot(first.sandbox, second.sandbox)
        # Pylint infers Pydantic's FieldInfo instead of the nested model produced by its default factory.
        self.assertEqual(first.llm.model, 'gemma-4-26b-a4b')  # pylint: disable=no-member
        # Pylint infers Pydantic's FieldInfo instead of the nested model produced by its default factory.
        self.assertEqual(first.sandbox.workdir, Path.home() / 'llm-work')  # pylint: disable=no-member
        with self.assertRaises(ValidationError):
            first.max_steps = 2

    def test_example(self) -> None:
        path = Path(__file__).resolve().parent.parent / 'config.example.json5'
        config = AgentConfig.from_file(path)
        self.assertEqual(config, AgentConfig())

    def test_json5_and_paths(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json5'
            path.write_text(
                "{ // A comment\n sandbox: {workdir: './données', runtime: 'runsc',},"
                "python_tool_description: 'Custom Python description',}", encoding='utf-8')
            config = AgentConfig.from_file(str(path))
            self.assertEqual(config.sandbox.workdir, Path(directory) / 'données')
            self.assertEqual(config.sandbox.runtime, 'runsc')
            self.assertEqual(config.python_tool_description, 'Custom Python description')
            path.write_text("{sandbox: {workdir: '~/my-work'}}", encoding='utf-8')
            self.assertEqual(AgentConfig.from_file(path).sandbox.workdir, Path.home() / 'my-work')
            path.write_text('{}', encoding='utf-8')
            self.assertEqual(AgentConfig.from_file(path).sandbox.workdir, Path.home() / 'llm-work')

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
            {'print_thinking': 'yes'}, {'print_tool_calls': 1},
            {'python_tool_description': ''}, {'python_tool_description': None}, {'python_tool_description': 123},
            {'system_prompt': ''}, {'llm': {'timeout': float('inf')}}, {'llm': {'timeout': float('nan')}},
            {'llm': {'base_url': 'file:///tmp/foo'}}, {'llm': {'base_url': 'not a URL'}}, {'llm': {'max_retries': -1}},
            {'llm': {'timeout': 0}}, {'llm': {'model': ''}}, {'llm': {'model': 4}}, {'llm': {'api_key_env': ''}},
            {'llm': {'typo': 3}}, {'sandbox': {'typo': 3}}, {'sandbox': {'runtime': ''}}, {'sandbox': {'image': ''}},
            {'sandbox': {'workdir': 123}}, {'sandbox': {'output_limit': '100'}}, {'sandbox': {'code_limit': True}},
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
        self.assertEqual(config.llm.model, 'test-model')  # pylint: disable=no-member
        # Pylint infers Pydantic's FieldInfo instead of the supplied nested model.
        self.assertEqual(config.sandbox.workdir, Path('/tmp/example'))  # pylint: disable=no-member
