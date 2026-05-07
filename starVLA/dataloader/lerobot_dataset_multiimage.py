# Multi-image LeRobot dataset loader with event causal prediction.
#
# Mirrors the role of `lerobot_datasets.py` but for the multi-image dataset
# layout under /share/project/hotel/lerobot_multiimage_data_1fps/event/*:
#
#   1) Observation frames live as one JPEG per timestep:
#        videos/chunk-XXX/<video_key>/episode_YYYYYY/image_<timestamp>.jpg
#   2) Per-trajectory parquet rows carry `subtask_index` / `atomic_index`,
#      with text labels living in `meta/{subtasks,atomics}.jsonl`.
#   3) Each base step is sampled twice — once in "subtask" mode and once in
#      "atomic" mode — to drive event-causal prev/next prediction. When both
#      event columns are absent (or null for the row), the loader falls back
#      to a left/right-half split keyed by `task_index`.
#
# Per-dataset modality configs / mixtures / embodiment-tag mappings live in
# `gr00t_lerobot/data_config.py`, `gr00t_lerobot/mixtures.py`, and
# `gr00t_lerobot/embodiment_tags.py` respectively — same as `lerobot_datasets.py`.

import json
import os
import pickle
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from starVLA.dataloader.gr00t_lerobot.datasets import (
    LeRobotMixtureDataset,
    LeRobotSingleDataset,
    safe_hash,
)
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import (
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
    EmbodimentTag,
)
from starVLA.dataloader.gr00t_lerobot.data_config import (
    DEFAULT_MODALITY_DICTS,
    ROBOT_TYPE_CONFIG_MAP,
)
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES

# Reuse the language/state/action-aware collate path (with left padding) and
# the worker init that loads the processor — shared between video and
# multi-image loaders.
from starVLA.dataloader.lerobot_datasets import (
    collate_fn,
    identify_collate_fn,
    worker_init_fn,
)


_IMAGE_FILENAME_RE = re.compile(r"^image_([0-9]+(?:\.[0-9]+)?)\.jpg$")


def _ensure_modality_json(dataset_path: Path, modality_dict: dict | None) -> None:
    """Write a default modality.json into <dataset_path>/meta if absent."""
    if modality_dict is None:
        return
    modality_path = dataset_path / "meta" / "modality.json"
    if modality_path.exists():
        return
    modality_path.parent.mkdir(parents=True, exist_ok=True)
    with open(modality_path, "w") as f:
        json.dump(modality_dict, f, indent=2)


def _index_image_directory(image_dir: Path) -> tuple[np.ndarray, list[Path]]:
    """Return (timestamps, files) sorted by timestamp for `image_<ts>.jpg`."""
    files: list[Path] = []
    timestamps: list[float] = []
    for f in image_dir.iterdir():
        match = _IMAGE_FILENAME_RE.match(f.name)
        if match:
            timestamps.append(float(match.group(1)))
            files.append(f)
    if len(files) == 0:
        raise FileNotFoundError(f"No image_<ts>.jpg files found in {image_dir}")
    order = np.argsort(timestamps)
    return np.array(timestamps)[order], [files[i] for i in order]


class LeRobotSingleDatasetMultiImage(LeRobotSingleDataset):
    """LeRobotSingleDataset variant for the per-frame-JPEG layout.

    Overrides:
      * `get_video` — decode JPEGs by nearest timestamp instead of decoding
        a video file.
      * `_get_all_steps` — emit each step twice, once per event mode.

    Adds:
      * `get_event_neighbor_samples(traj, step, mode, rng)` — prev/next sample
        based on `subtask_index` / `atomic_index` segments, with a half-split
        fallback over `task_index`.
    """

    EVENT_MODES = ("subtask", "atomic")
    # mode -> (jsonl_basename_without_ext, idx_field, text_field)
    EVENT_META_FILES = {
        "subtask": ("subtasks", "subtask_index", "subtask"),
        "atomic": ("atomics", "atomic_index", "atomic"),
    }

    def __init__(self, *args, modality_dict: dict | None = None, **kwargs):
        dataset_path = kwargs.get("dataset_path")
        if dataset_path is None and len(args) > 0:
            dataset_path = args[0]
        if dataset_path is not None:
            _ensure_modality_json(Path(dataset_path), modality_dict)

        # cache: (trajectory_id, sub_key) -> (timestamps, file_paths)
        self._image_index_cache: dict[tuple[int, str], tuple[np.ndarray, list[Path]]] = {}
        super().__init__(*args, **kwargs)

        self._event_text_lookup: dict[str, dict[int, str] | None] = {
            mode: self._load_event_text_table(*self.EVENT_META_FILES[mode])
            for mode in self.EVENT_MODES
        }

    def get_image_dir(self, trajectory_id: int, key: str) -> Path:
        """Per-frame-JPEG directory for one episode + view.

        info.json's `video_path` template (e.g.
        `videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}`)
        already resolves to a directory in the multi-image layout, so this
        method delegates path construction to the parent and only reframes
        the semantics.
        """
        return self.get_video_path(trajectory_id, key)

    def _load_event_text_table(
        self,
        base_filename: str,
        idx_key: str,
        text_key: str,
    ) -> dict[int, str] | None:
        meta_dir = self.dataset_path / "meta"
        for ext in (".jsonl", ".parquet"):
            path = meta_dir / f"{base_filename}{ext}"
            if not path.exists():
                continue
            try:
                if ext == ".parquet":
                    df = pd.read_parquet(path)
                else:
                    records = []
                    with open(path, "r") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            records.append(json.loads(line))
                    df = pd.DataFrame(records)
            except Exception as e:
                print(f"Warning: failed to read {path}: {e}")
                continue
            if idx_key not in df.columns or text_key not in df.columns:
                continue
            return {int(k): str(v) for k, v in zip(df[idx_key], df[text_key])}
        return None

    # ---- image-modality override -----------------------------------------

    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Polymorphic adapter for `LeRobotSingleDataset.get_data_by_modality`.

        The parent's `get_data_by_modality` dispatches to `self.get_video(...)`
        when `modality == "video"` (datasets.py:1404). Our `modality.json`
        registers the image stream under the `video.*` key — that is the
        LeRobot schema convention and independent of the underlying media —
        so this method must keep the `get_video` name to be reachable. The
        actual work is reading per-frame JPEGs, delegated to
        `_load_image_frames`.
        """
        return self._load_image_frames(trajectory_id, key, base_index)

    def _load_image_frames(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Read per-frame JPEGs at the requested base+delta indices.

        Frames are picked by nearest match to the parquet `timestamp` column,
        consistent with the layout `videos/chunk-XXX/<view>/episode_YYYYYY/
        image_<timestamp>.jpg`.
        """
        step_indices = self.delta_indices[key] + base_index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(
            step_indices, self.trajectory_lengths[trajectory_index] - 1
        )
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        sub_key = key.replace("video.", "")
        image_dir = self.get_image_dir(trajectory_id, sub_key)
        assert image_dir.exists(), f"Image dir not found: {image_dir}"

        cache_key = (int(trajectory_id), sub_key)
        if cache_key not in self._image_index_cache:
            self._image_index_cache[cache_key] = _index_image_directory(image_dir)
        timestamps_avail, files_avail = self._image_index_cache[cache_key]

        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp in {trajectory_id=}"
        timestamps = self.curr_traj_data["timestamp"].to_numpy()
        target_ts = np.atleast_1d(timestamps[step_indices])

        nearest = np.abs(timestamps_avail[None, :] - target_ts[:, None]).argmin(axis=1)
        frames = []
        for idx in nearest:
            with Image.open(files_avail[idx]) as im:
                frames.append(np.asarray(im.convert("RGB")))
        return np.stack(frames, axis=0)

    # ---- doubled step list -------------------------------------------------

    def _get_all_steps(self) -> list[tuple[int, int, str]]:
        """Each base step appears twice — once per event mode."""
        event_cache_path = self.dataset_path / "meta" / "steps_event_data_index.pkl"
        try:
            if event_cache_path.exists():
                with open(event_cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("delete_pause_frame") == self.delete_pause_frame and \
                   cached.get("event_modes") == list(self.EVENT_MODES):
                    return cached["steps"]
        except (FileNotFoundError, pickle.PickleError, KeyError) as e:
            print(f"Failed to load cached event steps: {e}")
            print("Recomputing event steps from scratch...")

        base_steps = super()._get_all_steps()
        all_steps: list[tuple[int, int, str]] = []
        for entry in base_steps:
            traj_id, base_idx = entry[0], entry[1]
            for mode in self.EVENT_MODES:
                all_steps.append((int(traj_id), int(base_idx), mode))

        try:
            cache_data = {
                "steps": all_steps,
                "num_trajectories": len(self.trajectory_ids),
                "total_steps": len(all_steps),
                "event_modes": list(self.EVENT_MODES),
                "computed_timestamp": pd.Timestamp.now().isoformat(),
                "delete_pause_frame": self.delete_pause_frame,
            }
            event_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(event_cache_path, "wb") as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached event steps saved to {event_cache_path}")
        except Exception as e:
            print(f"Failed to cache event steps: {e}")

        return all_steps

    # ---- event neighbour sampling -----------------------------------------

    def get_event_neighbor_samples(
        self,
        trajectory_id: int,
        base_index: int,
        mode: str,
        rng: np.random.Generator,
    ) -> dict:
        """Return prev/next event-neighbour samples for the given mode.

        Result shape (matches the original temporal-neighbour pipeline):
            {
              "rnd_prev": {frames_by_key, lang, step_index, timestamp} | None,
              "rnd_next": same | None,
              "current_lang_override": str | None,
            }
        """
        empty = {"rnd_prev": None, "rnd_next": None, "current_lang_override": None}

        if self.curr_traj_data is None or self.curr_traj_id != trajectory_id:
            self.curr_traj_data = self.get_trajectory_data(trajectory_id)
            self.curr_traj_id = trajectory_id
        df = self.curr_traj_data
        n = len(df)
        if n == 0 or base_index < 0 or base_index >= n:
            return empty

        def col_present(col: str) -> bool:
            return col in df.columns and not df[col].isna().all()

        subtask_present = col_present("subtask_index")
        atomic_present = col_present("atomic_index")

        # Trajectory-level rule:
        #   - any event column has any non-null entry → ignore task_index
        #     and apply event-causal logic for the active mode.
        #   - both event columns missing/all-null → half-split using task_index.
        any_event_present = subtask_present or atomic_present

        if any_event_present:
            active_col = "subtask_index" if mode == "subtask" else "atomic_index"
            active_present = subtask_present if mode == "subtask" else atomic_present
            if not active_present:
                return empty
            current_value = df[active_col].iloc[base_index]
            if pd.isna(current_value):
                return empty
            return self._sample_event_neighbors(
                trajectory_id,
                base_index,
                df,
                active_col,
                self._event_text_lookup.get(mode),
                rng,
            )

        if "task_index" in df.columns:
            return self._sample_task_half_split(trajectory_id, base_index, df, rng)

        return empty

    def _build_neighbor_sample(
        self,
        trajectory_id: int,
        sampled_step: int,
        lang: str | None,
        df: pd.DataFrame,
    ) -> dict:
        frames_by_key = {}
        for video_key in self.modality_keys["video"]:
            frames_by_key[video_key] = self.get_data_by_modality(
                trajectory_id, "video", video_key, sampled_step
            )[:1]
        timestamp = (
            float(df["timestamp"].iloc[sampled_step])
            if "timestamp" in df.columns
            else 0.0
        )
        return {
            "frames_by_key": frames_by_key,
            "lang": str(lang) if lang is not None else "",
            "step_index": int(sampled_step),
            "timestamp": timestamp,
        }

    def _sample_event_neighbors(
        self,
        trajectory_id: int,
        base_index: int,
        df: pd.DataFrame,
        idx_col: str,
        text_lookup: dict[int, str] | None,
        rng: np.random.Generator,
    ) -> dict:
        values = df[idx_col].to_numpy()
        n = len(values)

        # Run-length segments. Null entries form their own segments and are
        # excluded from prev/next sampling below.
        segments: list[tuple[object, int, int]] = []
        i = 0
        while i < n:
            v = values[i]
            j = i + 1
            while j < n and (
                values[j] == v
                or (pd.isna(values[j]) and pd.isna(v))
            ):
                j += 1
            segments.append((v, i, j - 1))
            i = j

        current_seg_idx = None
        for si, (_, s, e) in enumerate(segments):
            if s <= base_index <= e:
                current_seg_idx = si
                break
        if current_seg_idx is None:
            return {"rnd_prev": None, "rnd_next": None, "current_lang_override": None}

        def lookup(value) -> str | None:
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return None
            try:
                if pd.isna(value):
                    return None
            except (TypeError, ValueError):
                pass
            if text_lookup is None:
                return None
            return text_lookup.get(int(value))

        current_text = lookup(segments[current_seg_idx][0])

        def sample_from_segment(seg_idx: int) -> dict | None:
            if seg_idx < 0 or seg_idx >= len(segments):
                return None
            val, s, e = segments[seg_idx]
            try:
                if pd.isna(val):
                    return None
            except (TypeError, ValueError):
                pass
            sampled = int(rng.integers(s, e + 1))
            return self._build_neighbor_sample(trajectory_id, sampled, lookup(val), df)

        return {
            "rnd_prev": sample_from_segment(current_seg_idx - 1),
            "rnd_next": sample_from_segment(current_seg_idx + 1),
            "current_lang_override": current_text,
        }

    def _sample_task_half_split(
        self,
        trajectory_id: int,
        base_index: int,
        df: pd.DataFrame,
        rng: np.random.Generator,
    ) -> dict:
        n = len(df)
        half = n // 2
        task_indices = df["task_index"].to_numpy()
        current_task_idx = task_indices[base_index]

        current_task_text: str | None = None
        if not pd.isna(current_task_idx):
            try:
                current_task_text = str(self.tasks.loc[int(current_task_idx)]["task"])
            except (KeyError, TypeError):
                current_task_text = None

        prev_sample = None
        next_sample = None

        # Left half → predict from right half; right half → predict from left.
        if base_index < half and half < n:
            right = np.arange(half, n)
            if len(right) > 0:
                sampled = int(rng.choice(right))
                next_sample = self._build_neighbor_sample(
                    trajectory_id, sampled, current_task_text, df
                )
        elif base_index >= half and half > 0:
            left = np.arange(0, half)
            if len(left) > 0:
                sampled = int(rng.choice(left))
                prev_sample = self._build_neighbor_sample(
                    trajectory_id, sampled, current_task_text, df
                )

        return {
            "rnd_prev": prev_sample,
            "rnd_next": next_sample,
            "current_lang_override": current_task_text,
        }


class LeRobotMixtureDatasetMultiImage(LeRobotMixtureDataset):
    """Mixture wrapper that propagates the event mode and dispatches to
    `get_event_neighbor_samples` instead of the time-clip-based neighbour
    sampler used by the video loader."""

    def sample_step(self, index: int):
        seed = index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)

        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        dataset = self.datasets[dataset_index]

        single_step_index = rng.choice(len(dataset.all_steps))
        step_entry = dataset.all_steps[single_step_index]
        if len(step_entry) == 3:
            trajectory_id, base_index, mode = step_entry
        else:
            trajectory_id, base_index = step_entry[0], step_entry[1]
            mode = "subtask"
        return dataset, int(trajectory_id), int(base_index), str(mode)

    def __getitem__(self, index: int) -> dict:
        max_retries = 10
        last_exception = None

        for attempt in range(max_retries):
            try:
                while True:
                    dataset, trajectory_id, step, mode = self.sample_step(index)
                    key = dataset.modality_keys["video"][0].replace("video.", "")
                    image_dir = (
                        dataset.get_image_dir(trajectory_id, key)
                        if hasattr(dataset, "get_image_dir")
                        else dataset.get_video_path(trajectory_id, key)
                    )
                    if os.path.exists(image_dir):
                        break
                    index = random.randint(0, len(self) - 1)

                raw_data = dataset.get_step_data(trajectory_id, step)

                neighbor_rng_seed = (
                    index
                    if self.mode != "train"
                    else safe_hash((
                        self.epoch, index, self.seed, "event",
                        attempt, int(trajectory_id), int(step), mode,
                    ))
                )
                neighbor_rng = np.random.default_rng(neighbor_rng_seed)

                if hasattr(dataset, "get_event_neighbor_samples"):
                    temporal_neighbors = dataset.get_event_neighbor_samples(
                        trajectory_id, step, mode, neighbor_rng,
                    )
                else:
                    temporal_neighbors = dataset.get_temporal_neighbor_samples(
                        trajectory_id, step, neighbor_rng,
                    )
                    temporal_neighbors.setdefault("current_lang_override", None)

                data = dataset.transforms(raw_data)

                prim_images, wrist_views = [], []
                prim_future_images, wrist_future_views = [], []
                prim_prev_images, wrist_prev_views = [], []
                prim_next_images, wrist_next_views = [], []
                prev_neighbor = temporal_neighbors.get("rnd_prev")
                next_neighbor = temporal_neighbors.get("rnd_next")

                for video_key in dataset.modality_keys["video"]:
                    image = data[video_key][0]
                    image = Image.fromarray(image).resize(self.image_resize_size)

                    future_image = None
                    if f"{video_key}_future" in data:
                        future = data[f"{video_key}_future"]
                        if not isinstance(future, list):
                            future_image = Image.fromarray(future[0]).resize(self.image_resize_size)
                        else:
                            future_image = [
                                Image.fromarray(img[0]).resize(self.image_resize_size)
                                for img in future
                            ]

                    prev_image = None
                    if prev_neighbor is not None:
                        prev_frames = prev_neighbor["frames_by_key"].get(video_key)
                        if prev_frames is not None:
                            prev_image = Image.fromarray(prev_frames[0]).resize(self.image_resize_size)
                    next_image = None
                    if next_neighbor is not None:
                        next_frames = next_neighbor["frames_by_key"].get(video_key)
                        if next_frames is not None:
                            next_image = Image.fromarray(next_frames[0]).resize(self.image_resize_size)

                    if "wrist" not in video_key:
                        prim_images.append(image)
                        if future_image is not None:
                            if isinstance(future_image, list):
                                prim_future_images.extend(future_image)
                            else:
                                prim_future_images.append(future_image)
                        if prev_image is not None:
                            prim_prev_images.append(prev_image)
                        if next_image is not None:
                            prim_next_images.append(next_image)
                    else:
                        wrist_views.append(image)
                        if future_image is not None:
                            if isinstance(future_image, list):
                                wrist_future_views.extend(future_image)
                            else:
                                wrist_future_views.append(future_image)
                        if prev_image is not None:
                            wrist_prev_views.append(prev_image)
                        if next_image is not None:
                            wrist_next_views.append(next_image)

                all_images = prim_images + wrist_views
                all_future_images = prim_future_images + wrist_future_views
                rnd_prev_images = prim_prev_images + wrist_prev_views
                rnd_next_images = prim_next_images + wrist_next_views

                language = data[dataset.modality_keys["language"][0]][0]
                lang_override = temporal_neighbors.get("current_lang_override")
                if lang_override:
                    language = lang_override

                rnd_prev_lang = prev_neighbor["lang"] if prev_neighbor is not None else ""
                rnd_next_lang = next_neighbor["lang"] if next_neighbor is not None else ""
                has_rnd_prev = prev_neighbor is not None and len(rnd_prev_images) > 0
                has_rnd_next = next_neighbor is not None and len(rnd_next_images) > 0

                action = []
                for action_key in dataset.modality_keys["action"]:
                    action.append(data[action_key])
                action = np.concatenate(action, axis=1).astype(np.float16)

                if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ["False", False]:
                    state = []
                    for state_key in dataset.modality_keys["state"]:
                        state.append(data[state_key])
                    state = np.concatenate(state, axis=1).astype(np.float16)
                    return dict(
                        action=action,
                        image=all_images,
                        all_future_images=all_future_images,
                        lang=language,
                        state=state,
                        rnd_prev_images=rnd_prev_images,
                        rnd_next_images=rnd_next_images,
                        rnd_prev_lang=rnd_prev_lang,
                        rnd_next_lang=rnd_next_lang,
                        has_rnd_prev=has_rnd_prev,
                        has_rnd_next=has_rnd_next,
                        event_mode=mode,
                    )
                return dict(
                    action=action,
                    image=all_images,
                    all_future_images=all_future_images,
                    lang=language,
                    rnd_prev_images=rnd_prev_images,
                    rnd_next_images=rnd_next_images,
                    rnd_prev_lang=rnd_prev_lang,
                    rnd_next_lang=rnd_next_lang,
                    has_rnd_prev=has_rnd_prev,
                    has_rnd_next=has_rnd_next,
                    event_mode=mode,
                )

            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1}/{max_retries} failed for index {index}: {e}")
                    print("Retrying with new sample...")
                    index = random.randint(0, len(self) - 1)
                else:
                    print(f"All {max_retries} attempts failed for index {index}")
                    print(f"Last error: {last_exception}")
                    raise last_exception


def make_LeRobotSingleDatasetMultiImage(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDatasetMultiImage:
    """Build a single multi-image LeRobot dataset for the given robot_type."""
    if robot_type not in ROBOT_TYPE_CONFIG_MAP:
        raise ValueError(
            f"Unknown robot_type for multi-image dataset: {robot_type}. "
            f"Known types: {list(ROBOT_TYPE_CONFIG_MAP.keys())}"
        )
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = Path(data_root_dir) / data_name

    embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(
        robot_type, EmbodimentTag.NEW_EMBODIMENT
    )
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(
            f"Warning: Robot type {robot_type} not found in "
            f"ROBOT_TYPE_TO_EMBODIMENT_TAG, using {embodiment_tag} as default"
        )

    return LeRobotSingleDatasetMultiImage(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        # video_backend is unused for the JPEG path but required by the parent.
        video_backend="multiimage",
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
        modality_dict=DEFAULT_MODALITY_DICTS.get(data_name),
    )


def get_vla_dataset_multiimage(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDatasetMultiImage:
    """Build a multi-image LeRobot mixture dataset (mirrors get_vla_dataset)."""
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)

    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]

    seen, filtered = set(), []
    for d_name, d_weight, robot_type in mixture_spec:
        if (d_name, robot_type) in seen:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue
        seen.add((d_name, robot_type))
        filtered.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered:
        ds = make_LeRobotSingleDatasetMultiImage(
            Path(data_root_dir),
            d_name,
            robot_type,
            delete_pause_frame=delete_pause_frame,
            data_cfg=data_cfg,
        )
        dataset_mixture.append((ds, d_weight))

    return LeRobotMixtureDatasetMultiImage(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )


__all__ = [
    "LeRobotMixtureDatasetMultiImage",
    "LeRobotSingleDatasetMultiImage",
    "collate_fn",
    "get_vla_dataset_multiimage",
    "identify_collate_fn",
    "make_LeRobotSingleDatasetMultiImage",
    "worker_init_fn",
]


if __name__ == "__main__":
    # Smoke test: build a tiny mirror with only the first 2 episodes.
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "data_root_dir": "/share/project/lhh/starVLA/_tmp_multiimage_test",
            "data_mix": "agibot_world_multiimage",
            "lerobot_version": "v2.0",
            "default_image_resolution": [3, 256, 256],
            "future_offset": 8,
            "include_state": False,
            "delete_pause_frame": False,
        }
    )

    print("Building multi-image VLA dataset...")
    dataset = get_vla_dataset_multiimage(data_cfg=cfg)
    print(dataset)
    print(f"Total steps: {len(dataset)}")

    seen_modes = set()
    for i in range(8):
        sample = dataset[i]
        seen_modes.add(sample.get("event_mode"))
        print(
            f"[{i}] mode={sample.get('event_mode')}",
            f"lang={sample['lang'][:80]!r}",
            f"prev={sample.get('has_rnd_prev')}",
            f"next={sample.get('has_rnd_next')}",
            f"prev_lang={(sample.get('rnd_prev_lang') or '')[:60]!r}",
            f"next_lang={(sample.get('rnd_next_lang') or '')[:60]!r}",
        )
    print("Event modes observed:", seen_modes)
