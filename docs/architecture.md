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
