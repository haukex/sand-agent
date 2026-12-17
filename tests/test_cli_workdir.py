from contextlib import redirect_stderr
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from sand_agent import Agent, SandboxRunner
from sand_agent.cli import main
from .test_agent import RESULT, completion, tool_call
from .test_output import OutputFixture


class StartupPathTests(OutputFixture):

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch('tempfile.tempdir', str(self.workdir)))
        self.enterContext(patch.dict('os.environ', {'NO_COLOR': '1'}))
        self.enterContext(patch('sand_agent.cli.AgentConfig.from_file', return_value=self.agent.config))
        self.enterContext(patch('sand_agent.cli.Agent', side_effect=partial(Agent, client=self.client)))

    def test_missing_workdir_stops_single_turn_before_model_request(self) -> None:
        missing = self.workdir / 'missing'
        for prompt_args in (['task'], []):
            with (
                self.subTest(prompt_args=prompt_args),
                patch('sys.stdin', StringIO('task')),
                patch('sys.argv', ['sandy', '--workdir', str(missing), *prompt_args]),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as caught,
            ):
                main()
            self.assertEqual(caught.exception.code, 1)
            self.assertIn('Sandbox check failed:', stderr.getvalue())
            self.assertIn(str(missing), stderr.getvalue())
            self.assertFalse(missing.exists())
            self.assertEqual(self.requests, [])
            self.assertEqual(self.stdout.getvalue(), '')

    def test_startup_and_tool_share_workspace_until_exit(self) -> None:
        for flags in (['--verbose'], ['--new-work'], ['--tmp-work']):
            self.queue('--verbose' in flags, completion(calls=[tool_call()]), completion('done'), completion('{"done":true}'))
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()) as stderr,
                patch.object(SandboxRunner, '_run', return_value=RESULT) as run,
                patch('sys.argv', ['sandy', '--json', *flags, 'task']),
            ):
                main()
                startup, tool = [{mount['Target']: Path(mount['Source']) for mount in invocation.kwargs['mounts']}
                    for invocation in run.call_args_list]
                workdir = tool['/work']
                self.assertEqual(startup['/work'], workdir)
                self.assertNotEqual(workdir, tool['/tmp'])
                self.assertFalse(tool['/tmp'].exists())
                if '--verbose' in flags:
                    self.assertEqual(workdir, self.workdir.resolve())
                    self.assertTrue(workdir.is_dir())
                    self.assertIn(f"Host /work: {workdir}\nHost /tmp: {tool['/tmp']}\n", stderr.getvalue())
                    self.assertNotIn('Host /data', stderr.getvalue())
                else:
                    self.assertEqual(workdir.parent, self.workdir.resolve())
                    if '--new-work' in flags:
                        self.assertTrue(workdir.is_dir())
                        self.assertEqual(stderr.getvalue(), f"Temporary workdir retained as {workdir}\n")
                    else:
                        self.assertFalse(workdir.exists())
                        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(self.stdout.getvalue(), '{"done":true}\n' * 3)
