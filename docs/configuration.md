# Configuration reference

Source: `src/adsb_generator/types.py`, `src/adsb_generator/generator.py`, `src/adsb_generator/message.py`, `src/adsb_generator/transmitter.py`, `src/adsb_generator/channel.py`.

## Distribution format

Transmission and channel parameters use weighted interval distributions:

```python
{
    ParamEnum.MEMBER: [
        [min_val, max_val, weight],
        ...
    ]
}
```

- Each interval is sampled by selecting an interval by `weight`, then drawing a uniform value in `[min_val, max_val]`.
- For a parameter key, weights must sum to `1.0` (validation tolerance `0.99..1.01`).
- `message_type_probs` is a probability map (`dict[MessageType, float]`) that must also sum to ~`1.0`.

## Message type defaults

`ADSBMessage` default probabilities (when `message_type_probs=None`):

| MessageType | Probability |
|---|---:|
| `IDENTIFICATION` | 0.25 |
| `SURFACE_POSITION` | 0.25 |
| `AIRBORNE_POSITION` | 0.25 |
| `AIRBORNE_VELOCITY` | 0.25 |

## Transmitter parameter defaults

`ADSBTransmitter` default distributions (`TXParams`):

| Parameter | Intervals `[min, max, weight]` |
|---|---|
| `AMPLITUDE` | `[0.05, 0.25, 0.5]`, `[0.25, 0.65, 0.3]`, `[0.65, 1.00, 0.2]` |
| `AMPLITUDE_DROOP` | `[0.00, 0.02, 0.5]`, `[0.02, 0.05, 0.35]`, `[0.05, 0.10, 0.15]` |
| `PHASE_NOISE_LEVEL` | `[0.001, 0.003, 0.2]`, `[0.003, 0.010, 0.6]`, `[0.010, 0.020, 0.2]` |
| `PHASE_NOISE_BANDWIDTH` | `[1000.0, 10000.0, 0.2]`, `[10000.0, 100000.0, 0.6]`, `[100000.0, 500000.0, 0.2]` |

Notes from validation: `AMPLITUDE_DROOP` values must be in `[0.0, 1.0]`; `PHASE_NOISE_BANDWIDTH` bounds must be >= 0.

## Channel parameter defaults

`ADSBChannel` default distributions (`ChannelParams`):

| Parameter | Intervals `[min, max, weight]` |
|---|---|
| `SNR_DB` | `[3.0, 8.0, 0.20]`, `[8.0, 15.0, 0.55]`, `[15.0, 25.0, 0.25]` |
| `NOISE_CORRELATION` | `[0.0, 0.0, 1.0]` |
| `FREQUENCY_OFFSET` | `[-1000.0, 1000.0, 0.80]`, `[-3000.0, 3000.0, 0.20]` |
| `PHASE_OFFSET` | `[-0.10, 0.10, 0.80]`, `[-0.30, 0.30, 0.20]` |
| `DC_OFFSET_I` | `[-0.01, 0.01, 0.90]`, `[-0.03, 0.03, 0.10]` |
| `DC_OFFSET_Q` | `[-0.01, 0.01, 0.90]`, `[-0.03, 0.03, 0.10]` |
| `IQ_GAIN_IMBALANCE` | `[0.00, 0.02, 0.80]`, `[0.02, 0.05, 0.20]` |
| `IQ_PHASE_IMBALANCE` | `[-1.0, 1.0, 0.80]`, `[-3.0, 3.0, 0.20]` |

Notes from validation: `NOISE_CORRELATION` bounds must be in `[-1.0, 1.0]`.

## Missing-policy behavior

`MissingPolicy` controls how transmitter/channel handle parameter keys that are missing from configured distributions (compared to their defaults):

| Policy | Behavior |
|---|---|
| `RAISE` | Validation fails if required default keys are missing. |
| `IGNORE` | Missing keys are treated as `0.0` when sampling. |
| `DEFAULTS` | Missing keys are filled from component default distributions. |
| `CONSTANTS` | Missing keys use explicit constant values passed to `fill_missing(...)`. |

`ADSBGenerator.fill_missing(policy, tx_values=None, channel_values=None)` forwards to both transmitter and channel. `MissingPolicy.DEFAULTS` currently applies default distributions to the component (as implemented by `fill_missing()`).

## Seed and sample-rate semantics

- `ADSBGenerator` chooses a random seed when `seed=None` and passes it to `ADSBMessage`, `ADSBTransmitter`, and `ADSBChannel`.
- `sample_rate` defaults to `2e6` and is passed to transmitter and channel; generator stores it as current/initial sample rate.
- `configure(..., seed=..., update_initial=...)` forwards seed/sample-rate/distribution updates to components. Component `configure()` methods update RNGs when seed is provided.
- `reset()` restores components to their stored initial configuration; `ADSBGenerator.reset()` also restores its initial sample rate.
- `clone(seed=None)` creates new component instances with copied config; if no seed is passed it reuses the current seed value.
