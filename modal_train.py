"""Run the `ganglion` pipeline on a Modal GPU.

Everything lives on the Modal Volume `ganglion`:
    /raw/images, /raw/labels   <- uploaded once (see README)
    /runs/{splits,seg,cls}     <- checkpoints, metrics, plots
    /runs/train.log            <- full console log

    modal run --detach modal_train.py                       # whole pipeline on the default GPU
    modal run --detach modal_train.py --gpu A100-40GB
    modal run --detach modal_train.py --cmd "train-cls --splits /vol/runs/splits \
        --seg-ckpt /vol/runs/seg/best_m2f_swin_extended_f1.pth --out /vol/runs/cls --num-workers 6"
"""
import shlex

import modal

GPU = "L40S"
DEFAULT_CMD = "all --images /vol/raw/images --labels /vol/raw/labels --out /vol/runs --num-workers 6"
COMMIT_EVERY_S = 600

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()  # same versions as uv.lock (Linux: CUDA torch)
    .env({
        "PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1",
        "HF_HOME": "/vol/hf_cache", "TORCH_HOME": "/vol/torch_cache",
        "TQDM_MININTERVAL": "60",  # keep progress bars from flooding the log
    })
    .add_local_dir("src", "/root/src")
)
vol = modal.Volume.from_name("ganglion", create_if_missing=True)
app = modal.App("ganglion-train", image=image)


# shortcut: no resume — a preempted/timed-out run restarts the command from scratch
# (checkpoints committed so far stay on the volume). Add resume if that ever bites.
@app.function(gpu=GPU, cpu=8, memory=32768, volumes={"/vol": vol}, timeout=24 * 3600)
def run(cmd: str = DEFAULT_CMD):
    import os
    import subprocess
    import sys
    import time

    os.makedirs("/vol/runs", exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "ganglion.cli", *shlex.split(cmd)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last_commit = time.time()
    with open("/vol/runs/train.log", "a") as log:
        log.write(f"\n===== {time.ctime()} | {cmd}\n")
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
            if time.time() - last_commit > COMMIT_EVERY_S:  # persist checkpoints/log mid-run
                log.flush()
                vol.commit()
                last_commit = time.time()
    vol.commit()
    if proc.wait():
        raise RuntimeError(f"`ganglion {cmd}` failed with exit code {proc.returncode}")


@app.local_entrypoint()
def entry(cmd: str = DEFAULT_CMD, gpu: str = GPU):
    # spawn, not remote: the job must not die when the local client loses its connection.
    call = run.with_options(gpu=gpu).spawn(cmd)
    print(f"spawned {call.object_id}; follow it with `modal app logs` or /runs/train.log on the volume")
