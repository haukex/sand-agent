"""Trusted application configuration, loaded from JSON5 and validated by Pydantic."""

from pathlib import Path

import json5
from openai.types.shared import ReasoningEffort
from platformdirs import user_config_path
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr

# spell: ignore appauthor

class ConfigModel(BaseModel):
    """Reject unknown options and coercions; keep validated configuration immutable."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, hide_input_in_errors=True, validate_default=True)


class LLMConfig(ConfigModel):
    base_url :AnyHttpUrl = AnyHttpUrl('http://localhost:8000/v1')
    api_key :SecretStr = SecretStr('local')
    api_key_env :str|None = Field(default=None, min_length=1)
    model :str = Field(default='gemma-4-26b-a4b', min_length=1)
    reasoning_effort :ReasoningEffort = None
    max_tokens :int|None = Field(default=None, gt=0)
    reasoning_budget :int|None = Field(default=None, ge=0)
    timeout :float = Field(default=120.0, gt=0, allow_inf_nan=False)
    max_retries :int = Field(default=0, ge=0)


class SandboxConfig(ConfigModel):
    # JSON5 paths are strings; all other configuration fields retain strict validation.
    workdir :Path = Field(default_factory=lambda: Path.home() / 'llm-work', strict=False)
    ro_data :Path|None = Field(default=None, strict=False)
    image :str = Field(default='python:3.14-trixie', min_length=1)
    runtime :str|None = Field(default=None, min_length=1)
    time_limit :float = Field(default=30.0, gt=0, allow_inf_nan=False)
    output_limit :int = Field(default=64 * 1024, gt=0)
    code_limit :int = Field(default=50_000, gt=0)
    stdin_limit :int = Field(default=64 * 1024, gt=0)
    docker_timeout :int = Field(default=10, gt=0)
    memory_limit :int = Field(default=512 * 1024 * 1024, gt=0)
    nano_cpus :int = Field(default=1_000_000_000, gt=0)
    pids_limit :int = Field(default=64, gt=0)


class AgentConfig(ConfigModel):
    llm :LLMConfig = Field(default_factory=LLMConfig)
    sandbox :SandboxConfig = Field(default_factory=SandboxConfig)
    max_steps :int = Field(default=12, gt=0)
    max_tool_calls :int = Field(default=12, gt=0)
    # Disable the default Python/Bash tools and workspace instructions; explicitly supplied tools remain available.
    no_default_tools :bool = False
    system_prompt :str = Field(default=(
        # Role
        'You are a resourceful technical assistant working in a sandboxed Python and Bash environment. '
        'Work carefully and communicate clearly and concisely. Verify important results when practical, '
        'and only claim successful execution when confirmed by tool output.\n'
        # Reasoning
        'Reason efficiently. Avoid repeatedly reconsidering the same possibilities or unnecessarily '
        'repeating input. If uncertain, state the uncertainty and provide the best supported answer.\n'
        # Tool use instructions
        'Use `python` or `bash` as appropriate; consider bash for workspace file operations. '
        'Before writing substantial code, check /work for scripts to reuse or adapt. '
        'Prefer saving substantial, reusable scripts as files; keep short scratch code in tool calls. '
        'Report errors that affect the result or require attention.\n'
        # Documentation
        'For documentation and manuals, ALWAYS first run `cat /opt/docs/README.md` and follow its '
        'lookup instructions. If that file is unavailable, use `pydoc` for Python API help.\n'
        # Google's model guidance recommends keeping useful cross-turn plans and findings as concise ordinary-text summaries.
        'When work is likely to continue across user turns, include a concise status '
        'summary in ordinary response text (if the output format permits it). Capture '
        'key findings, decisions, unresolved issues, and next steps, including any '
        'technical details needed to resume. Distinguish verified results from assumptions.'
    ), min_length=1)

    @staticmethod
    def default_path() -> Path:
        """Return the platform-specific path to the user's configuration file."""
        return user_config_path('sand-agent', appauthor=False) / 'sandy.config.json5'

    @classmethod
    def from_file(cls, path :str|Path|None = None) -> AgentConfig:
        """Load UTF-8 JSON5 from the given path or the user's default configuration file.

        Resolve relative mount paths against the configuration file.
        """
        if path is None:
            path = cls.default_path()
        path = Path(path).expanduser().resolve()
        config = cls.model_validate(json5.loads(path.read_text(encoding='utf-8'), allow_duplicate_keys=False))
        paths :dict[str, Path] = {}
        for name, directory in (('workdir', config.sandbox.workdir), ('ro_data', config.sandbox.ro_data)):
            if directory is not None:
                directory = directory.expanduser()
                if not directory.is_absolute():
                    directory = path.parent / directory
                paths[name] = directory.resolve()
        return config.model_copy(update={'sandbox': config.sandbox.model_copy(update=paths)})
