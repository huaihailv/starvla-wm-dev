#!/usr/bin/env python3
"""Pre-compute LeRobot multi-image dataset caches.

For every dataset listed in a mixture (default: ego1_multiimage), this script
fills in the meta/ caches that the training-time dataset constructor would
otherwise compute serially on every rank:

    meta/modality.json                       (from DEFAULT_MODALITY_DICTS)
    meta/stats_gr00t.json                    (per-column min/max/mean/std/q01/q99)
    meta/steps_data_index.pkl                (list of (traj_id, base_idx))
    meta/steps_joint_event_data_index.pkl    (same list + joint_event_items flag)

The script is idempotent: any cache that already exists is left untouched.

Usage example:
    cd /share/project/lhh/starVLA
    source /share/project/lyx/miniconda3/bin/activate starVLA
    python examples/WM/train_files/precompute_multiimage_caches.py \
        --mix ego1_multiimage \
        --data_root /share/project/hotel/lerobot_multiimage_data_1fps/event \
        --workers 64

Override flags:
    --datasets a,b,c     limit to a subset of folder names
    --skip a,b           skip these folder names
    --workers N          process pool size for intra-dataset parallelism
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm


# Repo root: examples/WM/train_files/precompute_multiimage_caches.py -> repo
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))


SKIP_COL_TOKENS = ("task_info",)
KNOWN_BROKEN_PARQUET = "episode_033675.parquet"  # mirrors datasets.py:630


# --------------------------------------------------------------------- helpers


def load_mixture_spec(mix_name: str) -> List[Tuple[str, float, str]]:
    from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
    if mix_name not in DATASET_NAMED_MIXTURES:
        raise SystemExit(
            f"Unknown mixture: {mix_name}. "
            f"Available: {list(DATASET_NAMED_MIXTURES.keys())}"
        )
    return DATASET_NAMED_MIXTURES[mix_name]


def load_default_modality_dict(robot_type: str):
    from starVLA.dataloader.gr00t_lerobot.data_config import DEFAULT_MODALITY_DICTS
    return DEFAULT_MODALITY_DICTS.get(robot_type)


def load_episodes(meta_dir: Path) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    with open(meta_dir / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.append((int(r["episode_index"]), int(r["length"])))
    return out


def load_tasks_dict(meta_dir: Path) -> Dict[int, str]:
    out: Dict[int, str] = {}
    path = meta_dir / "tasks.jsonl"
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tid = r.get("task_index")
            txt = r.get("task", "")
            if tid is not None:
                out[int(tid)] = txt
    return out


def list_parquet_files(dataset_path: Path) -> List[Path]:
    """Mirror the glob `data/*/*.parquet` used in datasets.py."""
    out: List[Path] = []
    for p in (dataset_path / "data").glob("*/*.parquet"):
        if KNOWN_BROKEN_PARQUET in p.name:
            continue
        out.append(p)
    return sorted(out)


# --------------------------------------------------------------------- stats


def _parquet_to_columns(parquet_path: Path) -> Dict[str, np.ndarray] | Dict[str, str]:
    """Worker: read a parquet, return per-column float32 ndarray (n_rows, dim).

    Skips columns that fail to coerce to float32 (e.g. strings).
    """
    try:
        df = pd.read_parquet(parquet_path)
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{parquet_path.name}: {e}"}
    out: Dict[str, np.ndarray] = {}
    for col in df.columns:
        if any(t in col for t in SKIP_COL_TOKENS):
            continue
        try:
            arr = np.vstack(
                [np.asarray(x, dtype=np.float32) for x in df[col]]
            )
        except Exception:  # noqa: BLE001
            continue
        out[col] = arr
    return out


def compute_stats(parquet_files: List[Path], workers: int, label: str) -> Dict[str, Dict[str, list]]:
    """Aggregate per-column min/max/mean/std/q01/q99 across all parquets, in parallel."""
    per_col_chunks: Dict[str, List[np.ndarray]] = {}
    n_errors = 0

    chunksize = max(1, min(64, len(parquet_files) // (workers * 4) or 1))
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for res in tqdm(
            pool.imap_unordered(_parquet_to_columns, parquet_files, chunksize=chunksize),
            total=len(parquet_files),
            desc=f"{label}/stats",
            leave=False,
        ):
            if "__error__" in res:
                n_errors += 1
                continue
            for col, arr in res.items():
                per_col_chunks.setdefault(col, []).append(arr)

    if n_errors:
        print(f"  [WARN] stats: {n_errors} parquet read errors")

    stats: Dict[str, Dict[str, list]] = {}
    for col, chunks in per_col_chunks.items():
        merged = np.vstack(chunks)
        stats[col] = {
            "mean": np.mean(merged, axis=0).tolist(),
            "std": np.std(merged, axis=0).tolist(),
            "min": np.min(merged, axis=0).tolist(),
            "max": np.max(merged, axis=0).tolist(),
            "q01": np.quantile(merged, 0.01, axis=0).tolist(),
            "q99": np.quantile(merged, 0.99, axis=0).tolist(),
        }
        # release before next column's vstack to keep peak memory low
        chunks.clear()
        del merged
    return stats


# --------------------------------------------------------------------- steps


def _read_first_task_idx(args: Tuple[int, int, str]) -> Tuple[int, int, object]:
    """Worker: read parquet[0]['task_index'] for one episode."""
    traj_id, length, parquet_path = args
    try:
        t = pq.read_table(str(parquet_path), columns=["task_index"])
        if len(t) == 0:
            return (traj_id, length, None)
        v = t["task_index"][0].as_py()
        return (traj_id, length, v)
    except Exception as e:  # noqa: BLE001
        return (traj_id, length, f"__ERR__:{e}")


def compute_steps(
    dataset_path: Path,
    info: Dict,
    workers: int,
    label: str,
) -> List[Tuple[int, int]]:
    """Build [(traj_id, base_idx)] over all episodes whose row-0 task_index resolves to non-empty text."""
    meta_dir = dataset_path / "meta"
    tasks_dict = load_tasks_dict(meta_dir)
    episodes = load_episodes(meta_dir)
    chunk_size = info.get("chunks_size", 1000)
    data_pat = info["data_path"]

    args_list: List[Tuple[int, int, str]] = []
    missing_parquet = 0
    for traj_id, length in episodes:
        chunk = traj_id // chunk_size
        pq_path = dataset_path / data_pat.format(
            episode_chunk=chunk, episode_index=traj_id
        )
        if not pq_path.exists():
            missing_parquet += 1
            continue
        args_list.append((traj_id, length, str(pq_path)))

    if missing_parquet:
        print(f"  [WARN] {missing_parquet} episodes have no parquet on disk; skipped")

    all_steps: List[Tuple[int, int]] = []
    skipped_empty_lang = 0
    n_errors = 0

    chunksize = max(1, min(128, len(args_list) // (workers * 4) or 1))
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for traj_id, length, val in tqdm(
            pool.imap_unordered(_read_first_task_idx, args_list, chunksize=chunksize),
            total=len(args_list),
            desc=f"{label}/steps",
            leave=False,
        ):
            if isinstance(val, str) and val.startswith("__ERR__"):
                n_errors += 1
                continue
            if val is None:
                skipped_empty_lang += 1
                continue
            try:
                text = tasks_dict.get(int(val), "")
            except (TypeError, ValueError):
                text = ""
            if not text:
                skipped_empty_lang += 1
                continue
            for base in range(length):
                all_steps.append((int(traj_id), int(base)))

    if n_errors:
        print(f"  [WARN] steps: {n_errors} parquet read errors")
    if skipped_empty_lang:
        print(f"  [INFO] steps: skipped {skipped_empty_lang} trajectories with empty language")

    return all_steps


# --------------------------------------------------------------------- writers


def write_modality_json_if_missing(meta_dir: Path, robot_type: str) -> str:
    path = meta_dir / "modality.json"
    if path.exists():
        return "skip-exists"
    mod = load_default_modality_dict(robot_type)
    if mod is None:
        return f"skip-no-default(robot_type={robot_type})"
    meta_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(mod, f, indent=2)
    os.replace(tmp, path)
    return "wrote"


def write_stats(meta_dir: Path, parquet_files: List[Path], workers: int, label: str) -> str:
    path = meta_dir / "stats_gr00t.json"
    if path.exists():
        return "skip-exists"
    if not parquet_files:
        return "skip-no-parquet"
    t0 = time.time()
    stats = compute_stats(parquet_files, workers=workers, label=label)
    if not stats:
        return "skip-empty"
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(stats, f, indent=4)
    os.replace(tmp, path)
    return f"wrote ({len(stats)} cols, {time.time()-t0:.1f}s)"


def write_steps(dataset_path: Path, info: Dict, workers: int, label: str) -> str:
    meta_dir = dataset_path / "meta"
    steps_path = meta_dir / "steps_data_index.pkl"
    joint_path = meta_dir / "steps_joint_event_data_index.pkl"

    if steps_path.exists() and joint_path.exists():
        return "skip-exists"

    t0 = time.time()
    all_steps = compute_steps(dataset_path, info, workers=workers, label=label)
    elapsed = time.time() - t0

    timestamp = pd.Timestamp.now().isoformat()

    if not steps_path.exists():
        cache_legacy = {
            "config_key": "precomputed",
            "steps": all_steps,
            "num_trajectories": len({t for t, _ in all_steps}),
            "total_steps": len(all_steps),
            "computed_timestamp": timestamp,
            "delete_pause_frame": False,
        }
        tmp = steps_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(cache_legacy, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, steps_path)

    if not joint_path.exists():
        cache_joint = {
            "steps": all_steps,
            "num_trajectories": len({t for t, _ in all_steps}),
            "total_steps": len(all_steps),
            "joint_event_items": True,
            "computed_timestamp": timestamp,
            "delete_pause_frame": False,
        }
        tmp = joint_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(cache_joint, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, joint_path)

    return f"wrote ({len(all_steps)} steps, {elapsed:.1f}s)"


# --------------------------------------------------------------------- driver


def precompute_one(dataset_path: Path, robot_type: str, workers: int) -> str:
    meta_dir = dataset_path / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.exists():
        return f"FAIL: missing {info_path}"
    with open(info_path) as f:
        info = json.load(f)

    label = dataset_path.name
    actions = []
    actions.append(f"modality:{write_modality_json_if_missing(meta_dir, robot_type)}")

    parquet_files = list_parquet_files(dataset_path)
    actions.append(
        f"stats({len(parquet_files)} parquets):"
        f"{write_stats(meta_dir, parquet_files, workers=workers, label=label)}"
    )
    actions.append(
        f"steps:{write_steps(dataset_path, info, workers=workers, label=label)}"
    )
    return " | ".join(actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", default="ego1_multiimage")
    parser.add_argument("--data_root", default="/share/project/hotel/lerobot_multiimage_data_1fps/event")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--datasets", default=None, help="Comma-sep folder names; default = all in mixture")
    parser.add_argument("--skip", default=None, help="Comma-sep folder names to skip")
    args = parser.parse_args()

    spec = load_mixture_spec(args.mix)
    if args.datasets:
        wl = set(args.datasets.split(","))
        spec = [(n, w, r) for (n, w, r) in spec if n in wl]
    if args.skip:
        bl = set(args.skip.split(","))
        spec = [(n, w, r) for (n, w, r) in spec if n not in bl]

    data_root = Path(args.data_root)
    n_cpu = os.cpu_count() or 1
    workers = max(1, min(args.workers, n_cpu))
    print(f"Pre-cache mixture {args.mix!r}: {len(spec)} datasets")
    print(f"  data_root={data_root}")
    print(f"  workers={workers} (cpu_count={n_cpu})")
    print()

    overall_t0 = time.time()
    for i, (data_name, _w, robot_type) in enumerate(spec):
        ds_path = data_root / data_name
        if not ds_path.exists():
            print(f"[{i+1}/{len(spec)}] {data_name}: SKIP (path missing: {ds_path})")
            continue
        print(f"[{i+1}/{len(spec)}] {data_name} (robot_type={robot_type})")
        t0 = time.time()
        result = precompute_one(ds_path, robot_type, workers=workers)
        print(f"   -> {result}  [total {time.time()-t0:.1f}s]")
        print()

    print(f"All done in {time.time()-overall_t0:.1f}s")


if __name__ == "__main__":
    main()
