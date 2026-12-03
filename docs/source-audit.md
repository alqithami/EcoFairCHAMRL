# CAPU source audit

## Evidence and scope

Inspected `alqithami/EcoFairCHAMRL`, default branch `main`, commit
`ca2856d5e20fc324eae9972293a6a8bf22a8ddc1` (June 29, 2026), tree
`2382d6b1759ead6669231a221e98b26dc2d52a95`. The complete tree contains
`EcoFairCHMARL.py` and `README.md` only. It contains no `AGENTS.md`, trained
checkpoint, pinned requirements, firmware, board files, or tests.

- [Source at the inspected commit](https://github.com/alqithami/EcoFairCHAMRL/blob/ca2856d5e20fc324eae9972293a6a8bf22a8ddc1/EcoFairCHMARL.py)
- [README at the inspected commit](https://github.com/alqithami/EcoFairCHAMRL/blob/ca2856d5e20fc324eae9972293a6a8bf22a8ddc1/README.md)
- Source Git blob: `b0b1eaf6fb7d84c0fff66a027014d7462dedb2ce`.
- Source SHA-256: `e08db632b6a1a391a26b9c921abfaa1a020331937d95683c1a409632747cc0c2`.

This audit is static source inspection. No training, device execution, or
original-repository modification was performed. Absence of weights from this
tree does not establish that no trained weights exist elsewhere.

## Implemented policy interface

The runner constructs one Stable-Baselines3 PPO `MlpPolicy` over the entire
fleet (`EcoFairCHMARL.py`, lines 622–638). The README explicitly describes its
hierarchy as implicit. No separately trained local vessel policy is present.
SOTO and FEN are reward wrappers around PPO. Unavailable QMIX/MAPPO requests
fall back to PPO. Network topology is not explicitly set and dependency
versions are not pinned; it must be recorded from any actual checkpoint.

The observation is a flat float32 vector of length `8 * N + 2`. For vessel
index `i`, offsets `8*i` through `8*i+7` are:

| Offset | Field | Source meaning |
| --- | --- | --- |
| 0 | status | `0=IDLE`, `1=QUEUING`, `2=TRAVELING` |
| 1 | current_port | Port index while idle/queuing; `-1` while traveling |
| 2 | high_level_directive | Port index assigned at the latest high-level gate |
| 3 | chosen_speed_factor | One of `0.5`, `0.75`, `1.0` |
| 4 | total_fuel_used_episode | Cumulative simulated fuel for this vessel |
| 5 | queue_time | Simulation steps in the current queue segment |
| 6 | remaining_distance | Nominal nautical miles while traveling, otherwise `0` |
| 7 | current_speed | Nominal knots while traveling, otherwise `0`; see stale-value finding below |

The final two values are `global_emissions` and `max_steps-current_step`.
`global_emissions` is implemented as accumulated simulated fuel, with no CO2
conversion. Distances/speeds use nautical-mile/knot conventions in comments,
but the model advances by an unspecified one-unit step and its fuel formula
is not a physical calibration. CAPU must label these quantities as model
values rather than measured fuel or emissions (`_get_obs`, lines 218–249;
accounting, lines 399–420).

The action is one float per vessel in a Box spanning `0` to `3*P-1`. The
environment first computes `int(round(raw_action))`, then clamps that integer
to the Box range. Python rounding uses ties to even. For resulting code `a`,
`destination=a//3` and `speed_index=a%3`. Destination directives change only
when `current_step % hl_update_interval == 0` (default interval `5`). Speed
factor changes every step. While traveling, the actual `destination_port`
remains fixed until arrival even if `high_level_directive` changes (lines
269–283, 315–317, 354–393).

CLI defaults are `P=8`, `N=20`: 162 observation values and 20 raw action
values, each encoded code in `0..23`. The `train_agent` function defaults are
`P=16`, `N=50`: 402 observations and 50 action values, codes in `0..47`.

**No action code means stop.** Code `0` means port `0` and speed factor `0.5`.
A timeout, rejection, or absent command therefore needs an explicit
`NO_COMMAND` outcome outside the action-code domain. A new stop action would
change the environment/policy interface and require separate validation.

## Signals unavailable from the observation alone

The adapter needs additional host state to preserve source semantics:

- `num_ports`, vessel index/identity, and the fixed vessel ordering.
- `current_step` and `hl_update_interval` to compute the destination update gate.
- `destination_port` for the actual route of a traveling vessel. It can differ
  from the observed high-level directive.
- Authorization masks or allowed actions from the coordinator. None exists
  in the original source. They must have explicit provenance and expiry.
- Session/sequence identifiers and a freshness deadline for communications.
  These are transport additions, not original observations.

Physical propulsion would additionally need actuator definitions, calibrated
speed/force conversion, independent stop behavior, electrical interfaces and
feedback. None is supplied by this source; this prototype does not drive
physical actuators.

## Findings that matter before hardware deployment

1. **Training output is not an inference artifact.** No save/export call is
   present. `train_agent` returns metric arrays only (line 667), whereas
   `run_experiment` returns a live model object (line 587). A checkpoint and
   its exact environment/preprocessing metadata must be recovered or created
   before claiming trained onboard inference.
2. **The constraints are reward penalties.** The emissions cap penalizes an
   excess after fuel is consumed; fairness adds reward shaping. Neither is a
   hard action guard. CAPU authorization checks are a new, separately
   specified function (lines 411–420).
3. **Speed observation becomes stale during travel.** `current_speed` is
   assigned on departure and cleared on arrival, but later speed actions and
   weather alter movement without updating this observed field (lines
   317, 354–368, 392). Preserve this behavior in a source-compatibility adapter;
   correct it only through a versioned environment change and policy review.
4. **Queue handling has inconsistent meanings.** A full destination causes
   queuing at the origin, but later `QUEUING` processing checks capacity at
   `current_port`. A vessel queued after arrival becomes idle without
   incrementing occupancy (lines 299–306, 338–351, 372–385). Capacity behavior
   must not be treated as a validated physical berth reservation system.
5. **Seeding is incomplete.** `reset(seed=...)` calls the Gym seed mechanism,
   but state generation and storms use module-level `np.random`. Reproducible
   evaluation needs explicit control of that generator (lines 184–200,
   324, 358).
6. **Task utility needs validation.** The implemented reward penalizes fuel,
   emissions excess and unfairness; there is no delivery-completion reward in
   `step`. Low fuel alone does not demonstrate useful service throughput.
7. **Importing the monolithic file is not a lightweight device runtime.** It
   imports NumPy, Pandas, Matplotlib, Gym/Gymnasium and SB3, and optionally
   scans/imports `sb3_contrib` submodules. Training itself is guarded by
   `__main__`. The source annotation `int | None` requires Python 3.10+
   despite the README's Python 3.8+ badge.

## First CAPU role

Use CAPU initially as a command validator/decoder for the host's fleet
controller: validate command structure, destination/speed authorization,
update-gate semantics, session/sequence, and expiry; return an explicit
accepted or no-command result. Simulator test fixtures must be labeled as
fixtures. Keep learned inference on the host until an actual checkpoint and
equivalence corpus are available. Do not truncate a global observation to
eight local values and claim the resulting policy is equivalent.
