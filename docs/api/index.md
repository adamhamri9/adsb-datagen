# API reference

This section documents the public Python API exported by `adsb_generator` (`src/adsb_generator/__init__.py`).

## Public exports

```python
from adsb_generator import (
    ADSBGenerator,
    ADSBSample,
    ADSBMessage,
    ADSBTransmitter,
    ADSBChannel,
    MessageType,
    TXParams,
    ChannelParams,
    MissingPolicy,
)
```

`__all__` defines the same set of names.

## Module map

| Module | Responsibility | Primary symbols |
|---|---|---|
| `adsb_generator.generator` | End-to-end orchestration, iteration, buffering, export | `ADSBGenerator`, `ADSBSample` (re-exported) |
| `adsb_generator.message` | Random ADS-B DF17 message construction | `ADSBMessage` |
| `adsb_generator.transmitter` | PPM encoding and transmitter impairments | `ADSBTransmitter` |
| `adsb_generator.channel` | RF/channel impairments | `ADSBChannel` |
| `adsb_generator.types` | Shared enums and sample container | `MessageType`, `TXParams`, `ChannelParams`, `MissingPolicy`, `ADSBSample` |
| `adsb_generator.algorithms` | CRC/CPR/altitude/track encoding helpers (internal helper class) | `ADSBAlgorithms` |

## Quick reference

- Use `ADSBGenerator` for the full pipeline (`build message -> transmit -> apply channel`). See [Generator](generator.md).
- Use `ADSBMessage`, `ADSBTransmitter`, or `ADSBChannel` directly when you need one stage. See [Message](message.md), [Transmitter](transmitter.md), [Channel](channel.md).
- Configuration enums and distribution/missing-policy behavior are documented in [Configuration](../configuration.md).
