# Transmitter API

Source: `src/adsb_generator/transmitter.py`, `src/adsb_generator/types.py`.

## `TXParams`

`StrEnum` of supported transmitter parameters:

| Value | Description |
|---|---|
| `amplitude` | Signal amplitude used for PPM pulse levels. |
| `amplitude_droop` | Linear amplitude droop factor applied across the signal. |
| `phase_noise_level` | Phase-noise level (standard deviation scaling after normalization). |
| `phase_noise_bandwidth` | Phase-noise filter bandwidth in Hz. |

## `ADSBTransmitter`

Encodes 112-bit ADS-B messages into baseband PPM I/Q samples and applies transmitter impairments.

### Constructor

```python
ADSBTransmitter(
    sample_rate: float = 2e6,
    tx_params_distributions: dict[TXParams, list[list[float]]] | None = None,
    seed: int | None = None,
)
```

- `sample_rate`: samples per second (default `2e6`).
- `tx_params_distributions`: mapping of `TXParams` to `[min_val, max_val, weight]` intervals. When `None`, uses `default_dists`.
- `seed`: RNG seed. When `None`, a random seed is chosen.

Default distributions (from code):

- `amplitude`: `[0.05, 0.25, 0.5]`, `[0.25, 0.65, 0.3]`, `[0.65, 1.00, 0.2]`
- `amplitude_droop`: `[0.00, 0.02, 0.5]`, `[0.02, 0.05, 0.35]`, `[0.05, 0.10, 0.15]`
- `phase_noise_level`: `[0.001, 0.003, 0.2]`, `[0.003, 0.010, 0.6]`, `[0.010, 0.020, 0.2]`
- `phase_noise_bandwidth`: `[1000.0, 10000.0, 0.2]`, `[10000.0, 100.0e3, 0.6]`, `[100.0e3, 500.0e3, 0.2]`

Validation: keys must be `TXParams`; interval min <= max; weights per key sum to ~1.0; `amplitude_droop` ranges must be within `[0.0, 1.0]`; `phase_noise_bandwidth` bounds must be >= 0.

### Properties

- `seed` (property): configured seed.

### `configure(sample_rate=None, tx_params_distributions=None, seed=None, update_initial=False)`

Updates sample rate, distribution overrides (`update(...)`), and/or seed; then validates. When `update_initial=True`, stores updated values as reset baseline.

### `fill_missing(policy, values=None)`

Configures handling for missing TX params (keys in defaults but not present in current distributions).

- `RAISE`: validation requires all default keys to exist.
- `IGNORE`: missing params are sampled as `0.0` (current behavior).
- `DEFAULTS`: copies missing keys from `default_dists`.
- `CONSTANTS`: requires `values` dict containing each missing key.

### `transmit(msg) -> tuple[np.ndarray, np.ndarray, dict[TXParams, float]]`

Samples TX params, encodes a 112-bit message into a 120 us PPM complex baseband signal (preamble + 112 bits at 1 us/bit, 0.5 us pulse width), then applies impairments.

- Input: `msg` (`int`, 112-bit ADS-B message).
- Output:
  - `np.ndarray`: clean/ideal complex I/Q signal (`complex64`).
  - `np.ndarray`: transmitted signal after amplitude droop and phase noise.
  - `dict[TXParams, float]`: sampled TX parameters.

### `reset()` / `clone(seed=None)`

- `reset()`: re-initializes with initial sample rate, distributions, and seed.
- `clone(seed=None)`: returns a new `ADSBTransmitter` with same sample rate and distributions; uses provided seed or current seed.
