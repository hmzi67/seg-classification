"""Epoch-level resume state: ONE file per stage (resume.pt), overwritten atomically, deleted when the stage ends.

Model + AdamW state is ~5 GB here, so it is saved every `resume_every` epochs, never one file per epoch.
shortcut: dataloader/augmentation RNG is not restored, so a resumed run is not bit-identical to an
uninterrupted one; upgrade only if exact reproducibility is needed.
"""
import os

import torch

NAME = "resume.pt"


def save(out_dir, state):
    path = os.path.join(out_dir, NAME)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # a crash mid-write never leaves a corrupt resume.pt


def load(out_dir, num_epochs):
    path = os.path.join(out_dir, NAME)
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)  # our own file
    if state["num_epochs"] != num_epochs:
        raise SystemExit(f"{path} was saved with num_epochs={state['num_epochs']}, now {num_epochs}; "
                         f"delete it to restart this stage.")
    print(f"↻ Resuming from {path} at epoch {state['epoch'] + 1}/{num_epochs}")
    return state


def clear(out_dir):
    for suffix in ("", ".tmp"):
        if os.path.exists(os.path.join(out_dir, NAME + suffix)):
            os.remove(os.path.join(out_dir, NAME + suffix))
