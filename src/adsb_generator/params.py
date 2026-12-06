from typing import Any
from .types import ParamKey, ConflictSource

class Params:
    def __init__(self):
        self.distributions: dict[ParamKey, list[tuple[float | int, float | int, float]]] = {}
        self.constants: dict[ParamKey, Any] = {}
        self.choices: dict[ParamKey, list[Any] | dict[Any, float]] = {}
        self.files: dict[str, dict[ParamKey, str] | None] = {}
        self._source_maps = {
            "distribution": self.distributions,
            "constant": self.constants,
            "choice": self.choices,
            "file": self.files,
        }

    def add_distributions(self, distributions: dict[ParamKey, list[tuple[float | int, float | int, float]]], override: bool = False) -> None:
        conflicts = self._check_conflicts(list(distributions.keys()))
        self._resolve_conflicts(conflicts, override)
        self.distributions.update(distributions)

    def add_constants(self, constants: dict[ParamKey, Any], override: bool = False) -> None:
        conflicts = self._check_conflicts(list(constants.keys()))
        self._resolve_conflicts(conflicts, override)
        self.constants.update(constants)

    def add_choices(self, choices: dict[ParamKey, list[Any] | dict[Any, float]], override: bool = False) -> None:
        conflicts = self._check_conflicts(list(choices.keys()))
        self._resolve_conflicts(conflicts, override)
        self.choices.update(choices)

    def _check_conflicts(self, keys: list[ParamKey]) -> dict[ParamKey, ConflictSource]:
        sources: dict[ParamKey, ConflictSource] = {}
        for key in self.distributions.keys():
            sources[key] = ("distribution", None)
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

    def _resolve_conflicts(self, conflicts: dict[ParamKey, ConflictSource], override: bool) -> None:
        if not conflicts:
            return

        if not override:
            raise ValueError(f"Conflicting parameter sources found for keys: {conflicts}")

        for key, (source_type, file_path) in conflicts.items():
            if source_type == "file":
                if file_path is not None:
                    file_mapping = self._source_maps[source_type].get(file_path)
                    if file_mapping is not None:
                        file_mapping.pop(key, None)
            else:
                self._source_maps[source_type].pop(key, None)