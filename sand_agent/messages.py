"""Presentation-independent messages emitted while an agent runs a turn."""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, SerializeAsAny


MessageCategory = Literal['prompt', 'reasoning', 'assistant', 'refusal', 'tool_call', 'tool_result']
MessagePhase = Literal['generation', 'formatting']
MessageKind = Literal['delta', 'complete']


class MessageEvent(BaseModel):
    """A snapshot of progress, with exact text and no presentation markup.

    Response indices start at zero in each turn. Text deltas append to the current
    response; completed text is authoritative and may replace those deltas.
    A completed response does not imply that the turn has passed validation.
    Tool calls and results identify built-in tools via ``is_default_tool``.
    Tool-call text contains raw JSON arguments. Tool-result text contains the exact
    content sent to the model. Model results are also available as an independent
    snapshot in ``result`` and retain their fields when serialized.
    """

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    category :MessageCategory
    text :str
    response_index :int
    phase :MessagePhase
    kind :MessageKind = 'complete'
    tool_name :str|None = None
    call_id :str|None = None
    is_default_tool :bool = False
    result :SerializeAsAny[BaseModel]|None = None


MessageCallback = Callable[[MessageEvent], None]
