# Channel API

Source: `src/adsb_generator/channel.py`, `src/adsb_generator/types.py`.

## `ChannelParams`

`StrEnum` of supported channel impairment parameters:

| Value | Description |
|---|---|
| `snr_db` | Signal-to-noise ratio in dB for Gaussian noise. |
| `noise_correlation` | I/Q noise correlation coefficient (validated in `[-1.0, 1.0]`). |
| `frequency_offset` | Frequency offset in Hz. |
| `phase_offset` | Phase offset in radians. |
| `dc_offset_i` | DC offset on I component. |
| `dc_offset_q` | DC offset on Q component. |
| `iq_gain_imbalance` | IQ gain imbalance factor. |
| `iq_phase_imbalance` | IQ phase imbalance in degrees (converted internally to radians). |

## `ADSBChannel`

Applies sampled RF/channel impairments to a complex baseband ADS-B signal.

### Constructor

```python
ADSBChannel(
    sample_rate: float = 2e6,
    channel_params_distributions: dict[ChannelParams, list[list[float]]] | None = None,
    seed: int | None = None,
)
```

- `sample_rate`: samples per second (default `2e6`).
- `channel_params_distributions`: mapping of `ChannelParams` to `[min_val, max_val, weight]` intervals. When `None`, uses `default_dists`.
- `seed`: RNG seed. When `None`, a random seed is chosen.

Default distributions (from code):

- `snr_db`: `[3.0, 8.0, 0.20]`, `[8.0, 15.0, 0.55]`, `[15.0, 25.0, 0.25]`
- `noise_correlation`: `[0.0, 0.0, 1.0]`
- `frequency_offset`: `[-1000.0, 1000.0, 0.80]`, `[-3000.0, 3000.0, 0.20]`
- `phase_offset`: `[-0.10, 0.10, 0.80]`, `[-0.30, 0.30, 0.20]`
- `dc_offset_i`: `[-0.01, 0.01, 0.90]`, `[-0.03, 0.03, 0.10]`
- `dc_offset_q`: `[-0.01, 0.01, 0.90]`, `[-0.03, 0.03, 0.10]`
- `iq_gain_imbalance`: `[0.00, 0.02, 0.80]`, `[0.02, 0.05, 0.20]`
- `iq_phase_imbalance`: `[-1.0, 1.0, 0.80]`, `[-3.0, 3.0, 0.20]`

Validation: keys must be `ChannelParams`; interval min <= max; weights per key sum to ~1.0; `noise_correlation` bounds must be within `[-1.0, 1.0]`.

### Properties

- `seed` (property): configured seed.

### `configure(sample_rate=None, channel_params_distributions=None, seed=None, update_initial=False)`

Updates sample rate, distribution overrides (`update(...)`), and/or seed; then validates. When `update_initial=True`, stores updated values as reset baseline.

### `fill_missing(policy, values=None)`

Configures handling for missing channel params.

- `RAISE`: validation requires all default keys to exist.
- `IGNORE`: missing params are sampled as `0.0` (current behavior).
- `DEFAULTS`: copies missing keys from `default_dists`.
- `CONSTANTS`: requires `values` dict containing each missing key.

### `apply(signal) -> tuple[np.ndarray, dict[ChannelParams, float]]`

Samples channel parameters and applies impairments in this order:

1. IQ imbalance (`iq_gain_imbalance`, `iq_phase_imbalance`)
2. DC offset (`dc_offset_i`, `dc_offset_q`)
3. Frequency offset (`frequency_offset`, using current `sample_rate`)
4. Phase offset (`phase_offset`)
5. Gaussian noise (`snr_db`, `noise_correlation`; correlated when correlation > 0)

Returns the impaired signal and the sampled parameter dict.

### `reset()` / `clone(seed=None)`

- `reset()`: re-initializes with initial sample rate, distributions, and seed.
- `clone(seed=None)`: returns a new `ADSBChannel` with same sample rate and distributions; uses provided seed or current seed.
