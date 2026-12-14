# Simulator issues seen from the learning side

## 1. EGL renderer creation fails when the shared GPU is full (worked around in `learn/`)
`so101sim.make_env(...)` -> `mujoco.Renderer(...)` -> `mujoco.FatalError: Offscreen framebuffer is not complete, error 0x8cdd`
happened in one of 8 eval workers while GPU 0 had < 1 GB free (other users' jobs + a CUDA context of our own trainer).
Each env process uses ~40-85 MiB of GPU memory for its EGL contexts (front + wrist renderers).

Workarounds in `learn/` (no change to `so101sim` needed):
- `learn.common.setup_env_vars()` sets `MUJOCO_EGL_DEVICE_ID` to the GPU with the most free memory in every worker
  (EGL device id == nvidia-smi index on this machine; verified).
- `learn.common.make_env_retry()` retries env creation (6 x 10 s) and env/policy creation happens lazily inside
  episode jobs, so a failure is reported per episode instead of killing the Pool initializer (which makes
  `multiprocessing.Pool` respawn workers forever).
- `learn.evaluate` re-runs episodes that failed for infrastructure reasons (up to 2 rounds) so they are not counted
  as policy failures.
- `learn.dagger` trains in a subprocess so the CUDA context is released before collection / evaluation.

Suggestion for `so101sim` (optional): the MJCF sets `offwidth=1280 offheight=1024`; for `image_size=(96,128)` a
smaller offscreen buffer would cut GPU memory per renderer.

## 2. Transient expert regression while the sim was being edited (not a bug in the released version)
Around 15:33 an expert-only collection got 0/48 successes (all episodes ran to 300 steps) while `expert.py` was being
edited; minutes later the same command gave 48/48 (mean 42.5 steps). Mentioned only so nobody trusts data collected
in that window (all such data was deleted).
