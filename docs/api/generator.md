# Generator API

Source: `src/adsb_generator/generator.py`, `src/adsb_generator/types.py`.

## `ADSBSample`

Dataclass holding one generated sample.

| Field | Type | Description |
|---|---|---|
| `message` | `int` | 112-bit ADS-B DF17 message (including CRC) as an integer. |
| `message_type` | `MessageType` | Message type selected for this sample. |
| `clean_signal` | `numpy.ndarray` | Ideal complex baseband PPM signal before TX impairments (`complex64` as produced by transmitter). |
| `transmitted_signal` | `numpy.ndarray` | Signal after transmitter impairments (amplitude droop / phase noise). |
| `tx_params` | `dict[TXParams, float]` | Sampled transmitter parameters used for this sample. |
| `channel_signal` | `numpy.ndarray` | Signal after channel impairments. |
| `channel_params` | `dict[ChannelParams, float]` | Sampled channel parameters used for this sample. |

## `ADSBGenerator`

End-to-end generator that owns an `ADSBMessage` (`builder`), `ADSBTransmitter` (`transmitter`), and `ADSBChannel` (`channel`).

### Constructor

```python
ADSBGenerator(
    message_type_probs: dict[MessageType, float] | None = None,
    tx_params_distributions: dict[TXParams, list[list[float]]] | None = None,
    channel_params_distributions: dict[ChannelParams, list[list[float]]] | None = None,
    sample_rate: float = 2e6,
    seed: int | None = None,
)
```

- `message_type_probs`: per-`MessageType` emission probabilities. `None` uses `ADSBMessage` defaults (equal 25% each).
- `tx_params_distributions` / `channel_params_distributions`: parameter distributions as `[min_val, max_val, weight]` intervals. `None` uses component defaults.
- `sample_rate`: samples per second (default `2e6`), passed to transmitter and channel.
- `seed`: when `None`, a random seed is chosen (`random.randint(0, 2**32 - 1)`) and shared with all components.

### Properties and state

- `seed` (property): configured seed.
- `sample_rate`: current sample rate.
- `builder`, `transmitter`, `channel`: component instances used by the pipeline.

### `configure(...)`

```python
configure(
    message_type_probs: dict[MessageType, float] | None = None,
    tx_params_distributions: dict[TXParams, list[list[float]]] | None = None,
    channel_params_distributions: dict[ChannelParams, list[list[float]]] | None = None,
    sample_rate: float | None = None,
    seed: int | None = None,
    update_initial: bool = False,
) -> None
```

Forwards configuration to `builder`, `transmitter`, and `channel`. Updates `self.sample_rate` and the initial sample-rate baseline when `update_initial=True`.

### `fill_missing(policy, tx_values=None, channel_values=None)`

Configures missing-parameter handling on transmitter and channel.

- `policy`: `MissingPolicy` (`RAISE`, `IGNORE`, `DEFAULTS`, `CONSTANTS`).
- `tx_values`: required when policy is `CONSTANTS` for missing TX params (`dict[TXParams, float]`).
- `channel_values`: required when policy is `CONSTANTS` for missing channel params (`dict[ChannelParams, float]`).

### `generate(n=1)`

Generates `n` samples.

- Raises `ValueError` when `n <= 0`.
- Returns `list[ADSBSample]` when buffering is disabled.
- Returns `None` when buffering is enabled (samples are appended to the internal buffer).
- Per sample: `builder.build()` -> `transmitter.transmit(message)` -> `channel.apply(transmitted_signal)` -> `ADSBSample`.

### Iteration

- `__iter__()` returns `self`.
- `__next__()` returns one `ADSBSample` (`generate()[0]`).
- The iterator is infinite.

### Buffering

- `start_buffering()`: enables internal buffering.
- `stop_buffering(clear=True)`: disables buffering; clears buffer when `clear=True`.

### `export(path, samples=None, clear=True)`

Exports samples to `.npz`, `.csv`, `.json`, or `.jsonl` (format selected by file extension).

- `samples`: explicit list to export; when `None`, exports the internal buffer.
- `clear`: clears internal buffer after export when `True`.
- Raises `ValueError` when there is no data to export or when extension is unsupported.
- `.npz`: includes full sample dict (including signal arrays).
- `.csv` / `.json` / `.jsonl`: omit signal arrays (`clean_signal`, `transmitted_signal`, `channel_signal`); tx/channel params are flattened into columns for CSV and serialized as dicts for JSON/JSONL.

### `reset()` / `clone(seed=None)`

- `reset()`: restores initial sample rate and resets builder/transmitter/channel to their initial configurations.
- `clone(seed=None)`: returns a new `ADSBGenerator` with the same message probs, tx/channel distributions, and sample rate; uses `seed` when provided, otherwise the current seed.
