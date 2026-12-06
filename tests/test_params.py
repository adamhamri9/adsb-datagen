"""Tests for parameter conflict detection, resolution, and addition."""

import pytest

from src.adsb_generator.params import Params
from src.adsb_generator.types import ChannelParams, TXParams

ADD_METHOD_CASES = [
    (
        "add_distributions",
        "distributions",
        [(0.0, 1.0, 1.0)],
        [(2.0, 3.0, 4.0)],
    ),
    ("add_constants", "constants", 1.0, 2.0),
    ("add_choices", "choices", [1.0], [2.0]),
]


class TestCheckConflicts:
    def test_empty_params_have_no_conflicts(self):
        params = Params()

        conflicts = params._check_conflicts(
            [TXParams.AMPLITUDE, ChannelParams.SNR_DB]
        )

        assert conflicts == {}

    @pytest.mark.parametrize(
        ("source", "source_type", "value"),
        [
            ("distributions", "distribution", [(0.0, 1.0, 1.0)]),
            ("constants", "constant", 1.0),
            ("choices", "choice", [1.0]),
        ],
    )
    def test_detects_conflict_from_each_parameter_source(
        self, source, source_type, value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        getattr(params, source)[key] = value

        assert params._check_conflicts([key]) == {key: (source_type, None)}

    def test_detects_conflict_from_file_mapping(self):
        params = Params()
        key = TXParams.AMPLITUDE
        params.files["transmitter.csv"] = {key: "amplitude"}

        assert params._check_conflicts([key]) == {
            key: ("file", "transmitter.csv")
        }

    def test_ignores_file_without_mapping(self):
        params = Params()
        params.files["unknown.csv"] = None

        assert params._check_conflicts([TXParams.AMPLITUDE]) == {}

    def test_reports_file_as_source_for_file_mapped_key(self):
        params = Params()
        key = ChannelParams.NOISE_CORRELATION
        params.files["channel.csv"] = {key: "correlation"}

        assert params._check_conflicts([key]) == {
            key: ("file", "channel.csv")
        }

    def test_detects_conflicts_across_all_sources(self):
        params = Params()
        params.distributions[TXParams.AMPLITUDE] = [(0.0, 1.0, 1.0)]
        params.constants[TXParams.PHASE_NOISE_LEVEL] = 0.1
        params.choices[ChannelParams.SNR_DB] = [10.0, 20.0]
        params.files["channel.csv"] = {ChannelParams.NOISE_CORRELATION: "correlation"}

        conflicts = params._check_conflicts(
            [
                TXParams.PHASE_NOISE_LEVEL,
                ChannelParams.SNR_DB,
                TXParams.AMPLITUDE,
                ChannelParams.NOISE_CORRELATION,
                ChannelParams.FREQUENCY_OFFSET,
            ]
        )

        assert conflicts == {
            TXParams.PHASE_NOISE_LEVEL: ("constant", None),
            ChannelParams.SNR_DB: ("choice", None),
            TXParams.AMPLITUDE: ("distribution", None),
            ChannelParams.NOISE_CORRELATION: ("file", "channel.csv"),
        }

    def test_preserves_requested_key_order(self):
        params = Params()
        params.constants[TXParams.AMPLITUDE] = 1.0
        params.constants[ChannelParams.SNR_DB] = 20.0

        conflicts = params._check_conflicts(
            [ChannelParams.SNR_DB, TXParams.PHASE_NOISE_LEVEL, TXParams.AMPLITUDE]
        )

        assert list(conflicts) == [ChannelParams.SNR_DB, TXParams.AMPLITUDE]

    def test_matches_string_key_to_enum_with_same_value(self):
        params = Params()
        params.constants[TXParams.AMPLITUDE] = 1.0

        assert params._check_conflicts(["amplitude"]) == {
            "amplitude": ("constant", None)
        }

    def test_reports_last_registered_source_for_duplicate_key(self):
        params = Params()
        key = TXParams.AMPLITUDE
        params.distributions[key] = [(0.0, 1.0, 1.0)]
        params.constants[key] = 1.0
        params.choices[key] = [1.0]
        params.files["transmitter.csv"] = {key: "amplitude"}

        assert params._check_conflicts([key]) == {
            key: ("file", "transmitter.csv")
        }


class TestResolveConflicts:
    def test_empty_conflicts_do_not_raise(self):
        params = Params()

        params._resolve_conflicts({}, override=False)

    def test_raises_without_override(self):
        params = Params()
        key = TXParams.AMPLITUDE
        params.constants[key] = 1.0
        conflicts = params._check_conflicts([key])

        with pytest.raises(
            ValueError, match="Conflicting parameter sources found for keys"
        ):
            params._resolve_conflicts(conflicts, override=False)

        assert params.constants == {key: 1.0}

    @pytest.mark.parametrize(
        ("source", "value"),
        [
            ("distributions", [(0.0, 1.0, 1.0)]),
            ("constants", 1.0),
            ("choices", [1.0]),
        ],
    )
    def test_override_removes_conflicting_key_from_source(self, source, value):
        params = Params()
        key = TXParams.AMPLITUDE
        other_key = TXParams.PHASE_NOISE_LEVEL
        source_map = getattr(params, source)
        source_map[key] = value
        source_map[other_key] = value

        params._resolve_conflicts(
            params._check_conflicts([key]), override=True
        )

        assert key not in source_map
        assert other_key in source_map

    def test_override_removes_conflicting_key_from_file_mapping(self):
        params = Params()
        key = TXParams.AMPLITUDE
        other_key = TXParams.PHASE_NOISE_LEVEL
        params.files["transmitter.csv"] = {
            key: "amplitude",
            other_key: "phase_noise_level",
        }

        params._resolve_conflicts(
            params._check_conflicts([key]), override=True
        )

        assert params.files["transmitter.csv"] == {
            other_key: "phase_noise_level"
        }

    def test_override_keeps_other_file_mappings(self):
        params = Params()
        key = TXParams.AMPLITUDE
        params.files["transmitter.csv"] = {key: "amplitude"}
        params.files["channel.csv"] = {ChannelParams.SNR_DB: "snr_db"}

        params._resolve_conflicts(
            params._check_conflicts([key]), override=True
        )

        assert params.files["transmitter.csv"] == {}
        assert params.files["channel.csv"] == {ChannelParams.SNR_DB: "snr_db"}

    def test_override_removes_only_requested_conflicts(self):
        params = Params()
        key = TXParams.AMPLITUDE
        other_key = TXParams.PHASE_NOISE_LEVEL
        params.constants[key] = 1.0
        params.constants[other_key] = 0.1

        params._resolve_conflicts(
            params._check_conflicts([key]), override=True
        )

        assert params.constants == {other_key: 0.1}


class TestAddParameterSources:
    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_adds_multiple_keys_to_source(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        other_key = TXParams.PHASE_NOISE_LEVEL
        values = {key: old_value, other_key: new_value}

        getattr(params, method)(values)

        assert getattr(params, source) == values

    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_conflicting_key_without_override_raises(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        source_map = getattr(params, source)
        source_map[key] = old_value

        with pytest.raises(
            ValueError, match="Conflicting parameter sources found for keys"
        ):
            getattr(params, method)({key: new_value})

        assert source_map == {key: old_value}

    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_override_replaces_conflicting_key_in_same_source(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        source_map = getattr(params, source)
        source_map[key] = old_value

        getattr(params, method)({key: new_value}, override=True)

        assert source_map == {key: new_value}

    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_conflicting_batch_without_override_adds_nothing(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        other_key = TXParams.PHASE_NOISE_LEVEL
        source_map = getattr(params, source)
        source_map[key] = old_value

        with pytest.raises(
            ValueError, match="Conflicting parameter sources found for keys"
        ):
            getattr(params, method)(
                {key: new_value, other_key: new_value}
            )

        assert source_map == {key: old_value}

    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_file_conflict_without_override_raises(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        params.files["transmitter.csv"] = {key: "amplitude"}

        with pytest.raises(
            ValueError, match="Conflicting parameter sources found for keys"
        ):
            getattr(params, method)({key: new_value})

        assert params.files["transmitter.csv"] == {key: "amplitude"}
        assert getattr(params, source) == {}

    @pytest.mark.parametrize(
        ("method", "source", "old_value", "new_value"), ADD_METHOD_CASES
    )
    def test_override_removes_file_conflict(
        self, method, source, old_value, new_value
    ):
        params = Params()
        key = TXParams.AMPLITUDE
        params.files["transmitter.csv"] = {key: "amplitude"}

        getattr(params, method)({key: new_value}, override=True)

        assert params.files["transmitter.csv"] == {}
        assert getattr(params, source) == {key: new_value}
