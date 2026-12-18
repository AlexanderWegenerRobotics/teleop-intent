"""Glance robustness: does a short look at another object steal the target while the arm is committed?

The frozen test split has too few natural glances during APPROACH/GRASP for aggregate top-1 to see this
(about 14 % of approach and 4 % of grasp frames), so glances are injected. For each pick run (consecutive
APPROACH/GRASP frames with the same object label) onsets are placed every --stride frames. At each onset the
model's state is copied, gaze is moved onto another visible object for D frames (keeping the frame's real
gaze-to-target offset, as GazeDropout does), then real gaze resumes. The clean run at the same frames is the
reference.

Per trial: peak mass on the glanced object, fraction of glance frames where it is top-1, lowest mass on the
labelled target, and frames after the glance until top-1 is back on the label (capped at --recovery).

    python eval/glance_robustness.py --dataset configs/dataset_fmb.yaml --split test \
        --model models.gru.model.GRUIntentModel --checkpoint checkpoints/gru/fmb_v3_s0.pt \
        --task-prior checkpoints/task_prior/fmb_v1.npz --prior-beta 0.5 --out-dir eval/reports/glance/fmb_v3_s0_b05
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from teleop_orchestrator.contracts import Phase, CANDIDATE_FEATURE_NAMES, GLOBAL_FEATURE_NAMES  # noqa: E402
from teleop_orchestrator.contracts.features import CAND_OBJECT  # noqa: E402
from teleop_orchestrator.sources import ReplaySource  # noqa: E402

import labels as label_loader  # noqa: E402
import task_config  # noqa: E402
from eval.score import load_model, read_split, model_goal_targets  # noqa: E402
from models.composed import TaskCorrectedIntentModel  # noqa: E402
from models.task_prior.model import TaskPrior  # noqa: E402

_PX = [CANDIDATE_FEATURE_NAMES.index("px_u"), CANDIDATE_FEATURE_NAMES.index("px_v")]
_GAZE = [GLOBAL_FEATURE_NAMES.index("gaze_x"), GLOBAL_FEATURE_NAMES.index("gaze_y")]
_GAZE_VALID = GLOBAL_FEATURE_NAMES.index("gaze_valid")
PICK_PHASES = (Phase.APPROACH, Phase.GRASP)
SIDE = "left"


def pick_runs(phase: np.ndarray, target: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, end) of runs of APPROACH/GRASP frames with one constant object label, at least min_len long."""
    runs, start = [], None
    for t in range(len(phase) + 1):
        ok = t < len(phase) and phase[t] in PICK_PHASES and target[t] >= 0
        if ok and start is not None and target[t] != target[start]:
            if t - start >= min_len:
                runs.append((start, t))
            start = t
        elif ok and start is None:
            start = t
        elif not ok and start is not None:
            if t - start >= min_len:
                runs.append((start, t))
            start = None
    return runs


def visible_objects(frame) -> np.ndarray:
    """Indices of object candidates that are in the frame and project into the image."""
    uv = frame.candidate_features[:, _PX]
    vis = frame.candidate_mask & (frame.candidate_types == CAND_OBJECT) & np.all(np.abs(uv) < 2.0, axis=1)
    return np.flatnonzero(vis)


def with_gaze_on(frame, k: int, label: int):
    """Copy of frame with gaze moved onto candidate k, keeping its real offset from the labelled target."""
    g = frame.global_features.copy()
    uv = frame.candidate_features[:, _PX]
    offset = (g[_GAZE] - uv[label]) if frame.gaze_valid else np.zeros(2)
    g[_GAZE] = uv[k] + offset
    g[_GAZE_VALID] = 1.0
    return dataclasses.replace(frame, global_features=g, gaze_valid=True)


def run_trial(model, frames, t0: int, dur: int, k: int, label: int, recovery: int) -> dict:
    """Steps a copied model through a glance at k over [t0, t0+dur) and the recovery window after it."""
    m = copy.deepcopy(model)
    p_glance, p_target, top = [], [], []
    end = min(len(frames), t0 + dur + recovery)
    for t in range(t0, end):
        fr = with_gaze_on(frames[t], k, label) if t < t0 + dur else frames[t]
        post = np.asarray(m.step(fr).arm(SIDE).target_posterior, dtype=float)
        p_glance.append(post[k])
        p_target.append(post[label])
        top.append(int(np.argmax(post)) if post.size else -1)
    g = slice(0, dur)
    rec = next((i for i, j in enumerate(top[dur:]) if j == label), recovery)
    return {"peak_glance": float(np.max(p_glance[g])), "flip_frac": float(np.mean(np.array(top[g]) == k)),
            "min_target": float(np.min(p_target[g])), "recovery_frames": int(rec)}


def episode_trials(model, path: str, durations: list[int], stride: int, recovery: int, warm: int) -> list[dict]:
    """All glance trials of one episode, each paired with the clean reference over the same frames."""
    goal_targets = model_goal_targets(model)
    with h5py.File(path, "r") as ep:
        if not label_loader.is_genuinely_labeled(ep):
            return []
        phase, target = label_loader.load_arm_labels(ep, SIDE, goal_targets)
    goals = dict(zip(goal_targets["names"], goal_targets["pos"])) if goal_targets else None
    src = ReplaySource(path, load_images=False, goals=goals)
    frames = [src.frame_at(t) for t in range(len(src))]
    src.close()
    T = min(len(frames), len(phase))
    runs = pick_runs(phase[:T], target[:T], min_len=warm + min(durations))
    onsets = {t for s, e in runs for t in range(s + warm, e - min(durations) + 1, stride)}
    snapshots, clean_post = {}, []
    model.reset()
    for t in range(T):
        if t in onsets:
            snapshots[t] = copy.deepcopy(model)
        clean_post.append(np.asarray(model.step(frames[t]).arm(SIDE).target_posterior, dtype=float))
    rows, ep_id = [], os.path.basename(os.path.dirname(path))
    for n, t0 in enumerate(sorted(onsets)):
        label = int(target[t0])
        others = [k for k in visible_objects(frames[t0]) if k != label]
        if not others or label >= len(frames[t0].candidate_mask):
            continue
        k = int(others[n % len(others)])
        run_end = next(e for s, e in runs if s <= t0 < e)
        for dur in durations:
            if t0 + dur > run_end:
                continue
            r = run_trial(snapshots[t0], frames, t0, dur, k, label, recovery)
            ref = np.array(clean_post[t0:t0 + dur])
            r.update(episode=ep_id, t0=t0, dur=dur, phase=Phase.NAMES[int(phase[t0])], glance=k, label=label,
                     ref_peak_glance=float(ref[:, k].max()), ref_min_target=float(ref[:, label].min()),
                     ref_flip_frac=float(np.mean(ref.argmax(1) == k)))
            rows.append(r)
    return rows


def summarize(rows: list[dict], recovery: int) -> None:
    """Prints means per (phase, duration), injected vs clean reference."""
    print(f"\n{'phase':9s} {'dur':>4s} {'n':>4s} | {'peak glance':>11s} {'(clean)':>8s} | {'flip frac':>9s} {'(clean)':>8s}"
          f" | {'min target':>10s} {'(clean)':>8s} | {'recovery fr':>11s} {'never %':>7s}")
    keys = sorted({(r["phase"], r["dur"]) for r in rows})
    for ph, dur in keys + [("all", None)]:
        sel = [r for r in rows if (ph == "all" or (r["phase"] == ph and r["dur"] == dur))]
        if not sel:
            continue
        a = lambda k: np.mean([r[k] for r in sel])
        rec = np.array([r["recovery_frames"] for r in sel])
        print(f"{ph:9s} {('' if dur is None else dur):>4} {len(sel):>4d} | {a('peak_glance'):11.3f} {a('ref_peak_glance'):8.3f} | "
              f"{a('flip_frac'):9.3f} {a('ref_flip_frac'):8.3f} | {a('min_target'):10.3f} {a('ref_min_target'):8.3f} | "
              f"{np.median(rec):11.1f} {100 * np.mean(rec >= recovery):7.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--store-root", default=None)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--episodes", nargs="*", default=None, help="episode.hdf5 paths instead of a split")
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task-prior", default=None)
    ap.add_argument("--prior-beta", type=float, default=0.5)
    ap.add_argument("--durations", type=int, nargs="+", default=[9, 21, 45], help="glance lengths in 30 Hz frames")
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--warm", type=int, default=10, help="frames into a pick run before the first onset")
    ap.add_argument("--recovery", type=int, default=60)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.episodes:
        paths = list(args.episodes)
    else:
        ds = task_config.load_dataset(args.dataset) if args.dataset else {}
        store_root = args.store_root or ds.get("store_root")
        split_file = args.split_file or ds.get(f"{args.split}_split") or f"data/splits/{args.split}.txt"
        paths = [os.path.join(store_root, e, "episode.hdf5") for e in read_split(split_file)]
        paths = [p for p in paths if os.path.exists(p)]

    model = load_model(args.model)
    model.load(args.checkpoint)
    if args.task_prior:
        model = TaskCorrectedIntentModel(model, TaskPrior.load(args.task_prior), beta=args.prior_beta)
    print(f"{model.name}: {len(paths)} episodes, glances {args.durations} frames, stride {args.stride}")

    rows = []
    for p in paths:
        r = episode_trials(model, p, args.durations, args.stride, args.recovery, args.warm)
        print(f"  {os.path.basename(os.path.dirname(p))}: {len(r)} trials")
        rows += r
    if not rows:
        raise SystemExit("no trials")
    summarize(rows, args.recovery)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "glance_trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
