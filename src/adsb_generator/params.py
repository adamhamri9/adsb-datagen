from typing import Any
from .types import ParamKey, SourceType

class Params:
    def __init__(self):
        self.distributions: dict[ParamKey, list[tuple[float | int, float | int, float]]] = {}
        self.constants: dict[ParamKey, Any] = {}
        self.choices: dict[ParamKey, list[Any] | dict[Any, float]] = {}
        self.files: dict[str, dict[ParamKey, str] | None] = {}