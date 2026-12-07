# Architecture

This document describes how `adsb-generator` is structured and how data moves through it. Source: `src/adsb_generator/`.

## Overview

`adsb-generator` is a Python library that synthesizes ADS-B (Mode S, Downlink Format 17) baseband I/Q samples. It builds a random 112-bit message, encodes it as a pulse-position modulated (PPM) waveform, applies transmitter and channel impairments, and returns the result as a structured sample.

### Package layout

```text
src/adsb_generator/
  __init__.py      # public exports and __version__
  generator.py     # ADSBGenerator orchestration and ADSBSample export
  message.py       # ADSBMessage: random DF17 message construction
  transmitter.py   # ADSBTransmitter: PPM encoding + TX impairments
  channel.py       # ADSBChannel: RF/channel impairments
  algorithms.py    # ADSBAlgorithms: CRC, CPR, altitude/track encoding helpers
  types.py         # MessageType, TXParams, ChannelParams, MissingPolicy, ADSBSample
```

Public API is re-exported from `adsb_generator.__init__`: `ADSBGenerator`, `ADSBSample`, `ADSBMessage`, `ADSBTransmitter`, `ADSBChannel`, `MessageType`, `TXParams`, `ChannelParams`, `MissingPolicy`.

### Pipeline

```mermaid
flowchart LR
    A[ADSBMessage.build] -->|message int + MessageType| B[ADSBTransmitter.transmit]
    B -->|clean_signal, transmitted_signal, tx_params| C[ADSBChannel.apply]
    C -->|channel_signal, channel_params| D[ADSBSample]
    D --> E[generate / __next__ / buffer / export]
```

The generator owns one `ADSBMessage`, one `ADSBTransmitter`, and one `ADSBChannel` instance (`generator.py`) and calls them in that order for each sample.

## Data flow and generation lifecycle

### Initialization and seeding

`ADSBGenerator` accepts optional `message_type_probs`, `tx_params_distributions`, `channel_params_distributions`, `sample_rate` (default `2e6`), and `seed` (`generator.py`). When `seed` is `None`, it draws one from `random.randint(0, 2**32 - 1)` and passes that same seed to `ADSBMessage`, `ADSBTransmitter`, and `ADSBChannel`. Each component keeps its own RNG state (`random.Random` and, for signal/noise generation, `numpy.random.default_rng` in transmitter/channel).

`configure(...)` updates the shared `sample_rate`/seed and forwards the relevant updates to each component. `update_initial=True` records the new values as the baseline used by `reset()`.

### Per-sample generation

For each sample (`ADSBGenerator.generate`, also used by `__next__`):

1. **Message** — `ADSBMessage.build()` selects a `MessageType` using configured probabilities, builds the 56-bit ME field for that type, assembles a DF17 frame (`DF=17`, CA, ICAO, ME), computes the 24-bit CRC via `ADSBAlgorithms.calculate_crc`, and returns `(message_int, message_type)`.
2. **Transmit** — `ADSBTransmitter.transmit(message)` samples TX parameters, encodes the 112-bit message into a 120 us PPM baseband signal at `sample_rate` (preamble + 112 data bits), then applies amplitude droop and filtered phase noise. It returns `(clean_signal, transmitted_signal, tx_params)`.
3. **Channel** — `ADSBChannel.apply(transmitted_signal)` samples channel parameters and applies impairments in order: IQ imbalance, DC offset, frequency offset, phase offset, then Gaussian noise (AWGN or correlated). It returns `(channel_signal, channel_params)`.
4. **Sample** — the generator packs the result into an `ADSBSample` dataclass (`types.py`) with `message`, `message_type`, `clean_signal`, `transmitted_signal`, `tx_params`, `channel_signal`, and `channel_params`.

`generate(n)` returns a list of `n` samples (or `None` while buffering is enabled). The iterator interface yields one sample per iteration.

### Buffering and export

`start_buffering()` causes `generate()` to append samples to an internal buffer instead of returning them; `stop_buffering(clear=True)` disables buffering and optionally clears it. `export(path, samples=None, clear=True)` writes either the provided samples or the buffer. Supported formats (`generator.py`):

- `.npz` — full sample dicts including signal arrays.
- `.csv` — metadata rows (signal arrays omitted; tx/channel params flattened into columns).
- `.json` / `.jsonl` — metadata records (signal arrays omitted).

`export()` raises `ValueError` for empty data or unsupported extensions.

## Modules and responsibilities

- `generator.py` (`ADSBGenerator`): orchestrates the pipeline. Owns `ADSBMessage`, `ADSBTransmitter`, and `ADSBChannel`; exposes `configure()`, `fill_missing()`, `generate()`, iterator protocol (`__iter__`/`__next__`), buffering (`start_buffering`/`stop_buffering`), `export()`, `reset()`, and `clone()`. `export()` serializes samples via `_sample_to_dict()` and supports `.npz`, `.csv`, `.json`, `.jsonl`.
- `message.py` (`ADSBMessage`): builds random ADS-B DF17 payloads. Selects a `MessageType` by probability, constructs the message fields (including ICAO/ME by type), appends CRC through `ADSBAlgorithms`, and returns the 112-bit integer plus type. Exposes `configure()`, `build()`, `reset()`, and `clone()`.
- `transmitter.py` (`ADSBTransmitter`): encodes and impairs the transmitted waveform. Samples `TXParams` distributions, renders the 120 us PPM baseband signal, applies amplitude droop and phase noise, and returns clean/transmitted complex signals plus sampled params. Exposes `configure()`, `fill_missing()`, `transmit()`, `reset()`, and `clone()`.
- `channel.py` (`ADSBChannel`): simulates receiver/channel impairments. Samples `ChannelParams` distributions and applies IQ imbalance, DC offset, frequency/phase offset, and Gaussian noise. Exposes `configure()`, `fill_missing()`, `apply()`, `reset()`, and `clone()`.
- `algorithms.py` (`ADSBAlgorithms`): stateless encoding/math helpers used by message generation (CRC calculation, CPR position encoding, altitude encoding, ground-track encoding).
- `types.py`: shared data model. Defines `MessageType`, `TXParams`, `ChannelParams`, `MissingPolicy` enums and the `ADSBSample` dataclass that carries message, type, signal stages, and parameter dicts.
