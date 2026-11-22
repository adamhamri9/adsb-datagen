"""Tests for parameter conflict detection."""

import pytest

from src.adsb_generator.params import Params
from src.adsb_generator.types import ChannelParams, TXParams


class TestCheckConflicts:
    def test_empty_params_have_no_conflicts(self):
        params = Params()

        conflicts = params._check_conflicts(
            [TXParams.AMPLITUDE, ChannelParams.SNR_DB]
        )

        assert conflicts == []

    @pytest.mark.parametrize(
        ("source", "value"),
        [
            ("distributions", [(0.0, 1.0, 1.0)]),
            ("constants", 1.0),
            ("choices", [1.0]),
        ],
    )
    def test_detects_conflict_from_each_parameter_source(self, source, value):
        params = Params()
        key = TXParams.AMPLITUDE
        getattr(params, source)[key] = value

        assert params._check_conflicts([key]) == [key]

    def test_detects_conflict_from_file_mapping(self):
        params = Params()
        key = TXParams.AMPLITUDE
        params.files["transmitter.csv"] = {key: "amplitude"}

        assert params._check_conflicts([key]) == [key]

    def test_ignores_file_without_mapping(self):
        params = Params()
        params.files["unknown.csv"] = None

        assert params._check_conflicts([TXParams.AMPLITUDE]) == []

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

        assert conflicts == [
            TXParams.PHASE_NOISE_LEVEL,
            ChannelParams.SNR_DB,
            TXParams.AMPLITUDE,
            ChannelParams.NOISE_CORRELATION,
        ]

    def test_preserves_requested_key_order(self):
        params = Params()
        params.constants[TXParams.AMPLITUDE] = 1.0
        params.constants[ChannelParams.SNR_DB] = 20.0

        conflicts = params._check_conflicts(
            [ChannelParams.SNR_DB, TXParams.PHASE_NOISE_LEVEL, TXParams.AMPLITUDE]
        )

        assert conflicts == [ChannelParams.SNR_DB, TXParams.AMPLITUDE]

    def test_matches_string_key_to_enum_with_same_value(self):
        params = Params()
        params.constants[TXParams.AMPLITUDE] = 1.0

        assert params._check_conflicts(["amplitude"]) == ["amplitude"]
