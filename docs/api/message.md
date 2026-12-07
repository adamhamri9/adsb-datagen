# Message API

Source: `src/adsb_generator/message.py`, `src/adsb_generator/types.py`.

## `MessageType`

`StrEnum` of supported ADS-B message types (DF17 payload families used by this generator):

| Value | Meaning |
|---|---|
| `identification` | Aircraft identification message. |
| `surface_position` | Surface position message. |
| `airborne_position` | Airborne position message. |
| `airborne_velocity` | Airborne velocity message. |

## `ADSBMessage`

Builds random 112-bit ADS-B (Mode S Downlink Format 17) messages.

### Constructor

```python
ADSBMessage(
    message_type_probs: dict[MessageType, float] = None,
    seed: int | None = None,
)
```

- `message_type_probs`: mapping of `MessageType` to emission probability. When `None`, defaults to equal distribution (`0.25` each for all four message types).
- `seed`: RNG seed. When `None`, a random seed is chosen (`random.randint(0, 2**32 - 1)`).

Validation (`_validate_probabilities()`): keys must be `MessageType` values; probabilities must sum to `1.0` (tolerance `0.99..1.01`).

### Properties

- `seed` (property): configured seed.

### `configure(message_type_probs=None, seed=None, update_initial=False)`

Updates message probabilities and/or seed, then validates.

- `message_type_probs`: merged into existing probabilities via `update(...)`.
- `seed`: replaces the internal RNG (`random.Random(seed)`).
- `update_initial`: when `True`, stores the provided probabilities/seed as the baseline used by `reset()`.

### `build() -> tuple[int, MessageType]`

Selects a message type by configured probability, builds the message payload, computes CRC via `ADSBAlgorithms.calculate_crc`, and returns:

- `int`: complete 112-bit ADS-B message (including 24-bit CRC/parity).
- `MessageType`: selected message type.

### `reset()`

Re-initializes the instance with the stored initial message type probabilities and seed.

### `clone(seed=None)`

Returns a new `ADSBMessage` with the same `message_type_probs`. Uses `seed` when provided, otherwise the current seed.
