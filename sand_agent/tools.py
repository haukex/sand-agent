"""Synchronous application tools with Pydantic argument validation."""

from collections.abc import Callable
import re

from openai import pydantic_function_tool
from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict, ValidationError


class ToolError(BaseModel):
    """A recoverable tool error returned to the model."""

    model_config = ConfigDict(extra='forbid', strict=True)

    error :str


class FunctionTool:
    """A named function whose handler receives validated Pydantic arguments.

    Handlers run synchronously in the application process and return text or a
    Pydantic model. Argument validation follows the supplied model's configuration.
    Unexpected handler exceptions propagate to the caller.
    """

    def __init__[ArgsT :BaseModel](self, *, name :str, description :str, arguments :type[ArgsT],
            handler :Callable[[ArgsT], str|BaseModel]):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', name):
            raise ValueError('Tool names must contain 1 to 64 ASCII letters, digits, underscores, or dashes')
        self._name = name
        self._description = description
        self._arguments :type[BaseModel] = arguments

        # Capture the argument type and matching handler together so tools with different models share one registry type.
        def invoke(raw_arguments :str) -> str|BaseModel:
            try:
                args = arguments.model_validate_json(raw_arguments)
            except ValidationError:
                return ToolError(error=f"Invalid arguments for tool {name}; expected JSON matching its schema")
            return handler(args)

        self._invoke = invoke

    @property
    def name(self) -> str:
        return self._name

    def schema(self, *, strict :bool = False) -> ChatCompletionToolParam:
        """Build a function schema, using the SDK's strict schema conversion when requested."""
        if strict:
            return pydantic_function_tool(self._arguments, name=self.name, description=self._description)
        return {
            'type': 'function',
            'function': {'name': self.name, 'description': self._description, 'parameters': self._arguments.model_json_schema()},
        }

    def invoke(self, arguments :str) -> str|BaseModel:
        """Validate JSON arguments and invoke the handler, or return a ToolError."""
        return self._invoke(arguments)
