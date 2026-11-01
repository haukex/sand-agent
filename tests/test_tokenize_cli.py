from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx2
from openai import APIStatusError, OpenAI

from sand_agent.tokenize_cli import main

# spell: ignore appauthor

class TokenizeCLITests(unittest.TestCase):

    def test_stdin_and_default_config(self) -> None:
        with TemporaryDirectory() as directory:
            (Path(directory) / 'sandy.config.json5').write_text('{}', encoding='utf-8')
            for content, tokens in (('  données\nsecond line\n\n', [1, 2, 3]), ('', [])):
                with self.subTest(content=content), patch('sys.argv', ['count-tokens']), patch('sys.stdin', StringIO(content)), \
                        redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as stderr, \
                        patch('sand_agent.tokenize_cli.user_config_path', return_value=Path(directory)) as config_path, \
                        httpx2.Client(transport=httpx2.MockTransport(
                            lambda _request, tokens=tokens: httpx2.Response(200, json={'tokens': tokens}))) as http_client, \
                        patch('sand_agent.tokenize_cli.OpenAI', wraps=partial(OpenAI, http_client=http_client)), \
                        patch.object(http_client, 'send', wraps=http_client.send) as send:
                    main()
                    config_path.assert_called_once_with('sand-agent', appauthor=False)
                    send.assert_called_once()
                    request = send.call_args.args[0]
                    self.assertEqual(str(request.url), 'http://localhost:8000/tokenize')
                    self.assertEqual(request.method, 'POST')
                    self.assertEqual(request.headers['content-type'], 'application/json')
                    self.assertEqual(request.headers['authorization'], 'Bearer local')
                    self.assertEqual(json.loads(request.content), {
                        'model': 'gemma-4-26b-a4b', 'content': content, 'add_special': False, 'parse_special': False,
                    })
                    self.assertEqual(request.extensions['timeout'], {'connect': 120.0, 'read': 120.0, 'write': 120.0, 'pool': 120.0})
                    self.assertEqual(output.getvalue(), f"{len(tokens)}\n")
                    self.assertEqual(stderr.getvalue(), '')
                    self.assertTrue(http_client.is_closed)

    def test_files_stdin_and_custom_config_with_retries(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / 'custom.json5'
            config.write_text("{llm: {base_url: 'http://example.test/server/v1/', model: 'custom-tokenizer', "
                "api_key_env: 'TOKENIZE_TEST_KEY', timeout: 5.0, max_retries: 1}}",
                encoding='utf-8')
            first, second = Path(directory) / 'first.txt', Path(directory) / 'second.txt'
            first.write_text('données without newline', encoding='utf-8')
            second.write_text('\nlast\n', encoding='utf-8')
            with patch('sys.argv', ['count-tokens', '--config', str(config), str(first), '-', str(second)]), \
                    patch('sys.stdin', StringIO(' middle ')), patch.dict('os.environ', {'TOKENIZE_TEST_KEY': 'secret'}), \
                    redirect_stdout(StringIO()) as output, \
                    httpx2.Client(transport=httpx2.MockTransport(Mock(side_effect=[
                        httpx2.Response(500, json={'error': 'temporary failure'}), httpx2.Response(200, json={'tokens': [11, 22]}),
                    ]))) as http_client, patch('sand_agent.tokenize_cli.OpenAI', wraps=partial(OpenAI, http_client=http_client)), \
                    patch.object(http_client, 'send', wraps=http_client.send) as send, patch('openai._base_client.time.sleep'):
                main()
                self.assertEqual(send.call_count, 2)
                for sent in send.call_args_list:
                    request = sent.args[0]
                    self.assertEqual(str(request.url), 'http://example.test/server/tokenize')
                    self.assertEqual(request.headers['authorization'], 'Bearer secret')
                    self.assertEqual(json.loads(request.content), {
                        'model': 'custom-tokenizer', 'content': 'données without newline middle \nlast\n',
                        'add_special': False, 'parse_special': False,
                    })
                    self.assertEqual(request.extensions['timeout'], {'connect': 5.0, 'read': 5.0, 'write': 5.0, 'pool': 5.0})
                self.assertEqual(output.getvalue(), '2\n')
                self.assertTrue(http_client.is_closed)

    def test_http_error_does_not_print_a_count(self) -> None:
        with TemporaryDirectory() as directory:
            config = Path(directory) / 'config.json5'
            config.write_text('{}', encoding='utf-8')
            with patch('sys.argv', ['count-tokens', '--config', str(config)]), patch('sys.stdin', StringIO('input')), \
                    redirect_stdout(StringIO()) as output, httpx2.Client(transport=httpx2.MockTransport(
                        lambda _request: httpx2.Response(500, json={'error': 'server error'}))) as http_client, \
                    patch('sand_agent.tokenize_cli.OpenAI', wraps=partial(OpenAI, http_client=http_client)), \
                    patch.object(http_client, 'send', wraps=http_client.send) as send:
                with self.assertRaises(APIStatusError) as caught:
                    main()
                self.assertEqual(caught.exception.status_code, 500)
                send.assert_called_once()
                self.assertEqual(output.getvalue(), '')
                self.assertTrue(http_client.is_closed)
