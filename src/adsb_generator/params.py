from typing import Any
from .types import ParamKey, SourceType

class Params:
    def __init__(self):
        self.distributions: dict[ParamKey, list[tuple[float | int, float | int, float]]] = {}
        self.constants: dict[ParamKey, Any] = {}
        self.choices: dict[ParamKey, list[Any] | dict[Any, float]] = {}
        self.files: dict[str, dict[ParamKey, str] | None] = {}

    def _check_conflicts(self, keys: list[ParamKey]):
        existing = set()
        existing.update(self.distributions.keys())
        existing.update(self.constants.keys())
        existing.update(self.choices.keys())

        for mapping in self.files.values():
            if mapping is not None:
                existing.update(mapping.keys())
            # TODO: Also check conflicts from file keys when mapping is None once supported formats and file readers are implemented.  

        return [key for key in keys if key in existing]  