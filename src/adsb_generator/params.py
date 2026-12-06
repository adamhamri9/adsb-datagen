from typing import Any
from .types import ParamKey, ConflictSource

class Params:
    def __init__(self):
        self.distributions: dict[ParamKey, list[tuple[float | int, float | int, float]]] = {}
        self.constants: dict[ParamKey, Any] = {}
        self.choices: dict[ParamKey, list[Any] | dict[Any, float]] = {}
        self.files: dict[str, dict[ParamKey, str] | None] = {}

    def _check_conflicts(self, keys: list[ParamKey]) -> dict[ParamKey, ConflictSource]:
        sources: dict[ParamKey, ConflictSource] = {}
        for key in self.distributions.keys():
            sources[key] = ("distibution", None)
        for key in self.constants.keys():
            sources[key] = ("constant", None)
        for key in self.choices.keys():
            sources[key] = ("choice", None)

        for file_path, mapping in self.files.items():
            if mapping is not None:
                for key in mapping.keys():
                    sources[key] = ("file", file_path)
            # TODO: Also check conflicts from file keys when mapping is None once supported formats and file readers are implemented.

        return {key: sources[key] for key in keys if key in sources}