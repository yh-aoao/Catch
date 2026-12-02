# Actual student catch state bank

Run from `catch_it_copy`. This collects tennis balls only, hiding the hoop during
Catch. It saves at the stable hold event before task switching, before clearing
GRU/action/PID history, and before removing the Roll table. Roll requires no ball
contact with the table throughout the shared 0.3 second hold detector interval.
No teacher or Basket action is executed. `--attempts` counts attempts, not saves.

```bash
python -m catch_state_bank.collect --checkpoint /path/student.pth \
  --output /path/new_bank/throw --catch-motion throw --attempts 300 \
  --num-workers 4 --seed 20261202 --device cuda:0 --egl-device-id 0
python -m catch_state_bank.inspect --bank /path/new_bank/throw --verify-physics
```

Use `bounce` or `roll` with separate output directories. The native checkpoint
Catch environment is used; snapshots are accepted only on stable catches.
Outputs: per-shard logs and run summaries; `states/state_*.pkl`; root manifest.
A manifest with `complete: true` confirms all requested attempts completed.
Each entry includes content SHA256. New output directories are required.

Each snapshot contains a compiled MJB model (runtime geometry/material/masks),
source XML, `mjSTATE_INTEGRATION` (including time, velocities, control, applied
forces, warm start), control targets, full PID objects, action delay buffers,
plain environment/DCMM attributes, arm solver state, student GRU/last action,
observation, RNG states, source checkpoint hash/config, contact/hold metadata.
Unsupported environment attributes are explicitly listed under
`skipped_env_fields`; live renderers, methods, wrappers and pointers are not
serialized. Python/NumPy RNG and CPU Torch RNG are retained; GPU RNG is not
captured (the policy runs deterministic evaluation).

Only load trusted local pickle files. Use the same project and dependencies,
particularly the exact MuJoCo version. `state.restore_physics(snapshot)` returns
saved model/data and verifies an exact integration-state round trip without
advancing time. `state.restore_into(matching_catch_env, snapshot)` also restores
controller/delay/history, without resetting clock or physical state. Close and
recreate any renderer after model replacement. Wrapper state is not included;
use the same fixed-object factory settings with episode domain randomization off.
These restore interfaces do not yet implement a Basket RL trainer: task logic,
scene changes, contact remapping and controller compatibility must be explicitly
handled there. Controller continuation and simulator collection must still be
validated by the user; syntax/help checks alone do not establish rollout parity.

Hold detection is a measurable operational definition, not a guarantee that the
ball cannot slip later. Keep failed catches in run summaries, not the state bank.
