# Independent visual students: Focus baseline

Four fresh, separate models, one per task. `--train-task` limits teacher loading,
environment collection, replay membership, optimization data and periodic evaluation
to that task. Throw keeps five shapes; Roll seven objects; Bounce five balls; Basket
the tennis ball. This is task specialization, not one student per object.

The CNN/GRU/command/action architecture stays identical to the unified student.
Unused heads remain allocated for architecture/checkpoint compatibility; their
presence does not mean the model learns the other tasks. Do not claim a smaller
single-task architecture or parameter savings from these checkpoints as saved.
Each task loss is normalized to 100% for its independent optimizer, instead of
25% of a joint loss. Auxiliary-loss ratios within a task are unchanged.

`configs/independent_focus.json` copies the full run's resolved configuration from
`runs/release_focus_full_from_scratch_env8_seed123/resolved_config.json`.
The four teacher hashes are unchanged; only checkpoint paths are relocated to
existing local copies with matching recorded hashes. Focus defaults are:
16 workers/task, 32 collection steps/iteration, 8 optimizer updates/iteration,
1 episode/object/update, LR 3e-4 and the same cosine schedule. Basket preserves
2 successful teacher episodes + 2 ordinary episodes/update, episode roll-in,
carry MSE weight 10, throw MSE weight 1, phase weight 0.1 and release windows.
Phase prediction remains supervision only; no phase-conditioned action switching.

Per-task data and update exposure match the reference unified run. Training all
four independent students requires four models/optimizers. This is not an
identical-total-compute comparison with one unified model. If the final unified
reference uses different settings, supply its actual `resolved_config.json` via
`--config`; never silently change only baseline sampling or auxiliary settings.

## Training

Activate `conda activate dcmm`, then enter `catch_it_copy`.

```bash
bash distillation_visual_bridge/train_independent.sh throw --device cuda:0 --gl-backend egl --egl-device-id 0
bash distillation_visual_bridge/train_independent.sh roll --device cuda:0 --gl-backend egl --egl-device-id 0
bash distillation_visual_bridge/train_independent.sh bounce --device cuda:0 --gl-backend egl --egl-device-id 0
bash distillation_visual_bridge/train_independent.sh basket --device cuda:0 --gl-backend egl --egl-device-id 0
```

Run commands in separate terminals with different allocated GPUs if desired.
Each process uses 16 environment workers, so all four together use 64.
The launcher trains from scratch, to iteration 10000; evaluates its own task from
5000, every 1000 iterations, 300 episodes TOTAL per task, split across objects.
For 300 per object in periodic evaluation a separate config change is required;
`--episodes-per-object` is only for standalone evaluation.

Server teacher relocation: append `--teacher-root /path/to/best_model_1122`.
That directory must contain the unchanged four named teacher files referenced in
this config (only the selected task is loaded and hash-checked at runtime).
To match another unified reference append `--config /path/to/resolved_config.json`.
The reference supplies configuration only, never pretrained student weights.

## Resume and final evaluation

```bash
python -m distillation_visual_bridge.run train \
  --resume distillation_visual_bridge/runs/independent_roll_focus_seed123/resume_last.pth \
  --output distillation_visual_bridge/runs/independent_roll_focus_seed123 \
  --device cuda:0 --gl-backend egl --egl-device-id 0 \
  --iterations 10000 --allow-source-changes

python -m distillation_visual_bridge.run eval \
  --checkpoint distillation_visual_bridge/runs/independent_roll_focus_seed123/student_last.pth \
  --output distillation_visual_bridge/runs/independent_roll_focus_seed123/eval_last_500_per_object \
  --device cuda:0 --gl-backend egl --egl-device-id 0 \
  --episodes-per-object 500 --eval-num-envs 8 --allow-source-changes
```

Resume and eval recover the task from checkpoint configuration automatically;
changing it is rejected, including conversion of a unified checkpoint to an
independent one. Keep the same checkpoint-selection rule and evaluation seeds
for the unified and independent models. `student_best.pth` means best observed
object-macro success on this student's own task; `student_last.pth` is final.
Iteration checkpoints are saved at scheduled evaluations. `resume_last.pth`
retains optimizer/replay/RNG and is saved every 200 iterations by default.
