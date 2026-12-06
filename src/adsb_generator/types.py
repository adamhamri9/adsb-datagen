import numpy as np
from enum import StrEnum
from typing import Literal, TypeAlias
from dataclasses import dataclass

class MessageType(StrEnum):
    """Supported Automatic Dependent Surveillance-Broadcast (ADS-B) message types."""
    IDENTIFICATION = "identification"
    SURFACE_POSITION = "surface_position"
    AIRBORNE_POSITION = "airborne_position"
    AIRBORNE_VELOCITY = "airborne_velocity"

class TXParams(StrEnum):
    """Supported transmitter paramaters"""
    AMPLITUDE = "amplitude"
    AMPLITUDE_DROOP = "amplitude_droop"
    PHASE_NOISE_LEVEL = "phase_noise_level"
    PHASE_NOISE_BANDWIDTH = "phase_noise_bandwidth"

class ChannelParams(StrEnum):
    """Supported channel impairment parameters for ADS-B signal simulation."""
    SNR_DB = "snr_db"
    NOISE_CORRELATION = "noise_correlation"

    FREQUENCY_OFFSET = "frequency_offset"
    PHASE_OFFSET = "phase_offset"
    DC_OFFSET_I = "dc_offset_i"
    DC_OFFSET_Q = "dc_offset_q"

    IQ_GAIN_IMBALANCE = "iq_gain_imbalance"
    IQ_PHASE_IMBALANCE = "iq_phase_imbalance"
class MissingPolicy(StrEnum):
    RAISE = "raise"
    IGNORE = "ignore"
    DEFAULTS = "defaults"
    CONSTANTS = "constant"

ParamKey: TypeAlias = str | TXParams | ChannelParams | MessageType
SourceType: TypeAlias = Literal["distribution", "constant", "choice", "file"]
ConflictSource: TypeAlias = tuple[SourceType, str | None]
@dataclass
class ADSBSample:
    """A single ADS-B sample containing the raw message, encoded signal, and impaired signal."""
    message: int
    message_type: MessageType

    clean_signal: np.ndarray
    transmitted_signal: np.ndarray
    tx_params: dict[TXParams, float]

    channel_signal: np.ndarray
    channel_params: dict[ChannelParams, float]