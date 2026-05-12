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
      * get_video - decode JPEGs by nearest timestamp instead of decoding
        a video file.
      * _get_all_steps - emit one base step per item; subtask/atomic
        supervisions are joined inside the returned item.

    Adds:
      * get_joint_event_targets(traj, step, rng) - return all valid
        subtask/atomic prev-next event targets, or a half-episode fallback
        when event annotations are unavailable.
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

    # ---- step list ---------------------------------------------------------

    def _get_all_steps(self) -> list[tuple[int, int]]:
        """Keep one base step per item; event modes are joined inside __getitem__."""
        event_cache_path = self.dataset_path / "meta" / "steps_joint_event_data_index.pkl"
        try:
            if event_cache_path.exists():
                with open(event_cache_path, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("delete_pause_frame") == self.delete_pause_frame and \
                   cached.get("joint_event_items") is True:
                    return cached["steps"]
        except (FileNotFoundError, pickle.PickleError, KeyError) as e:
            print(f"Failed to load cached joint-event steps: {e}")
            print("Recomputing event steps from scratch...")

        base_steps = super()._get_all_steps()
        all_steps = [(int(entry[0]), int(entry[1])) for entry in base_steps]

        try:
            cache_data = {
                "steps": all_steps,
                "num_trajectories": len(self.trajectory_ids),
                "total_steps": len(all_steps),
                "joint_event_items": True,
                "computed_timestamp": pd.Timestamp.now().isoformat(),
                "delete_pause_frame": self.delete_pause_frame,
            }
            event_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(event_cache_path, "wb") as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached joint-event steps saved to {event_cache_path}")
        except Exception as e:
            print(f"Failed to cache joint-event steps: {e}")

        return all_steps

    # ---- event neighbour sampling -----------------------------------------

    @staticmethod
    def _column_has_values(df: pd.DataFrame, col: str) -> bool:
        return col in df.columns and not df[col].isna().all()

    def _event_mode_is_valid(self, df: pd.DataFrame, mode: str, base_index: int) -> bool:
        if mode not in self.EVENT_META_FILES:
            return False
        text_lookup = self._event_text_lookup.get(mode)
        if not text_lookup:
            return False
        idx_col = self.EVENT_META_FILES[mode][1]
        if not self._column_has_values(df, idx_col):
            return False
        if base_index < 0 or base_index >= len(df):
            return False
        return not pd.isna(df[idx_col].iloc[base_index])

    def get_joint_event_targets(
        self,
        trajectory_id: int,
        base_index: int,
        rng: np.random.Generator,
    ) -> dict:
        """Return joined event supervision for one item.

        If subtask and atomic annotations are both valid, both groups are
        returned so the model can compute both long-event losses in the same
        backward pass. If neither mode is valid, a half-episode target is
        returned for short-head supervision.
        """
        empty = {
            "long_event_supervisions": [],
            "half_event": None,
            "current_lang_override": None,
        }
        if self.curr_traj_data is None or self.curr_traj_id != trajectory_id:
            self.curr_traj_data = self.get_trajectory_data(trajectory_id)
            self.curr_traj_id = trajectory_id
        df = self.curr_traj_data
        n = len(df)
        if n == 0 or base_index < 0 or base_index >= n:
            return empty

        long_event_supervisions = []
        for mode in self.EVENT_MODES:
            if not self._event_mode_is_valid(df, mode, base_index):
                continue
            idx_col = self.EVENT_META_FILES[mode][1]
            text_lookup = self._event_text_lookup.get(mode)
            neighbors = self._sample_indexed_event_neighbors(
                trajectory_id,
                base_index,
                df,
                idx_col,
                text_lookup,
                rng,
            )
            if neighbors["rnd_prev"] is None and neighbors["rnd_next"] is None:
                continue
            neighbors["mode"] = mode
            long_event_supervisions.append(neighbors)

        if long_event_supervisions:
            return {
                "long_event_supervisions": long_event_supervisions,
                "half_event": None,
                "current_lang_override": None,
            }

        half_event = self._sample_half_episode_event(trajectory_id, base_index, df, rng)
        return {
            "long_event_supervisions": [],
            "half_event": half_event,
            "current_lang_override": half_event.get("lang") if half_event else None,
        }

    def get_event_neighbor_samples(
        self,
        trajectory_id: int,
        base_index: int,
        mode: str,
        rng: np.random.Generator,
    ) -> dict:
        """Compatibility wrapper for older callers."""
        if self.curr_traj_data is None or self.curr_traj_id != trajectory_id:
            self.curr_traj_data = self.get_trajectory_data(trajectory_id)
            self.curr_traj_id = trajectory_id
        df = self.curr_traj_data
        if not self._event_mode_is_valid(df, mode, base_index):
            if "task_index" in df.columns:
                return self._sample_task_half_split(trajectory_id, base_index, df, rng)
            return {"rnd_prev": None, "rnd_next": None, "current_lang_override": None}
        idx_col = self.EVENT_META_FILES[mode][1]
        return self._sample_indexed_event_neighbors(
            trajectory_id,
            base_index,
            df,
            idx_col,
            self._event_text_lookup.get(mode),
            rng,
        )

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

    @staticmethod
    def _is_null_event_value(value) -> bool:
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    def _lookup_event_text(self, value, text_lookup: dict[int, str] | None) -> str | None:
        if self._is_null_event_value(value) or text_lookup is None:
            return None
        try:
            return text_lookup.get(int(value))
        except (TypeError, ValueError):
            return None

    def _sample_indexed_event_neighbors(
        self,
        trajectory_id: int,
        base_index: int,
        df: pd.DataFrame,
        idx_col: str,
        text_lookup: dict[int, str] | None,
        rng: np.random.Generator,
    ) -> dict:
        """Sample prev/next from explicit prev/next columns when available.

        If a dataset only has per-row event indices, fall back to adjacent
        run-length event segments, preserving the old temporal-event behavior.
        """
        stem = idx_col[:-6] if idx_col.endswith("_index") else idx_col
        prev_candidates = [f"prev_{idx_col}", f"previous_{idx_col}", f"prev_{stem}_index"]
        next_candidates = [f"next_{idx_col}", f"future_{idx_col}", f"next_{stem}_index"]
        prev_col = next((c for c in prev_candidates if c in df.columns), None)
        next_col = next((c for c in next_candidates if c in df.columns), None)
        if prev_col is None and next_col is None:
            return self._sample_event_neighbors(
                trajectory_id, base_index, df, idx_col, text_lookup, rng
            )

        values = df[idx_col].to_numpy()

        def sample_by_event_value(target_value) -> dict | None:
            if self._is_null_event_value(target_value):
                return None
            candidates = []
            for row_idx, value in enumerate(values):
                if self._is_null_event_value(value):
                    continue
                if int(value) == int(target_value):
                    candidates.append(row_idx)
            if not candidates:
                return None
            sampled = int(rng.choice(candidates))
            return self._build_neighbor_sample(
                trajectory_id,
                sampled,
                self._lookup_event_text(target_value, text_lookup),
                df,
            )

        prev_sample = sample_by_event_value(df[prev_col].iloc[base_index]) if prev_col else None
        next_sample = sample_by_event_value(df[next_col].iloc[base_index]) if next_col else None
        current_text = self._lookup_event_text(df[idx_col].iloc[base_index], text_lookup)
        return {
            "rnd_prev": prev_sample,
            "rnd_next": next_sample,
            "current_lang_override": current_text,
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

        current_text = self._lookup_event_text(segments[current_seg_idx][0], text_lookup)

        def sample_from_segment(seg_idx: int) -> dict | None:
            if seg_idx < 0 or seg_idx >= len(segments):
                return None
            val, s, e = segments[seg_idx]
            if self._is_null_event_value(val):
                return None
            sampled = int(rng.integers(s, e + 1))
            return self._build_neighbor_sample(
                trajectory_id,
                sampled,
                self._lookup_event_text(val, text_lookup),
                df,
            )

        return {
            "rnd_prev": sample_from_segment(current_seg_idx - 1),
            "rnd_next": sample_from_segment(current_seg_idx + 1),
            "current_lang_override": current_text,
        }

    def _sample_half_episode_event(
        self,
        trajectory_id: int,
        base_index: int,
        df: pd.DataFrame,
        rng: np.random.Generator,
    ) -> dict | None:
        n = len(df)
        if n < 2:
            return None
        half = n // 2
        if half <= 0 or half >= n:
            return None

        current_task_text: str | None = None
        if "task_index" in df.columns:
            current_task_idx = df["task_index"].iloc[base_index]
            if not pd.isna(current_task_idx):
                try:
                    current_task_text = str(self.tasks.loc[int(current_task_idx)]["task"])
                except (KeyError, TypeError):
                    current_task_text = None

        if base_index < half:
            candidates = np.arange(half, n)
            direction = "later"
        else:
            candidates = np.arange(0, half)
            direction = "earlier"
        if len(candidates) == 0:
            return None

        sampled = int(rng.choice(candidates))
        sample = self._build_neighbor_sample(trajectory_id, sampled, current_task_text, df)
        sample["direction"] = direction
        return sample

    def _sample_task_half_split(
        self,
        trajectory_id: int,
        base_index: int,
        df: pd.DataFrame,
        rng: np.random.Generator,
    ) -> dict:
        half_event = self._sample_half_episode_event(trajectory_id, base_index, df, rng)
        if half_event is None:
            return {"rnd_prev": None, "rnd_next": None, "current_lang_override": None}
        if half_event["direction"] == "later":
            return {
                "rnd_prev": None,
                "rnd_next": half_event,
                "current_lang_override": half_event.get("lang"),
            }
        return {
            "rnd_prev": half_event,
            "rnd_next": None,
            "current_lang_override": half_event.get("lang"),
        }


class LeRobotMixtureDatasetMultiImage(LeRobotMixtureDataset):
    """Mixture wrapper for joined event supervision.

    Each sampled item contains all valid subtask/atomic long-event groups. If
    no valid event annotation exists, it emits a half-episode short-event
    target instead.
    """

    def sample_step(self, index: int):
        seed = index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)

        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        dataset = self.datasets[dataset_index]

        single_step_index = rng.choice(len(dataset.all_steps))
        step_entry = dataset.all_steps[single_step_index]
        trajectory_id, base_index = step_entry[0], step_entry[1]
        return dataset, int(trajectory_id), int(base_index)

    @staticmethod
    def _neighbor_to_pil(
        neighbor: dict | None,
        video_key: str,
        image_resize_size,
    ) -> Image.Image | None:
        if neighbor is None:
            return None
        frames = neighbor.get("frames_by_key", {}).get(video_key)
        if frames is None:
            return None
        return Image.fromarray(frames[0]).resize(image_resize_size)

    def __getitem__(self, index: int) -> dict:
        max_retries = 10
        last_exception = None

        for attempt in range(max_retries):
            try:
                image_dir = None
                for missing_path_retry in range(100):
                    dataset, trajectory_id, step = self.sample_step(index)
                    key = dataset.modality_keys["video"][0].replace("video.", "")
                    image_dir = (
                        dataset.get_image_dir(trajectory_id, key)
                        if hasattr(dataset, "get_image_dir")
                        else dataset.get_video_path(trajectory_id, key)
                    )
                    if os.path.exists(image_dir):
                        break
                    index = random.randint(0, len(self) - 1)
                else:
                    raise FileNotFoundError(
                        "Could not sample an existing multiimage path after "
                        f"100 retries; last path={image_dir}"
                    )

                raw_data = dataset.get_step_data(trajectory_id, step)

                neighbor_rng_seed = (
                    index
                    if self.mode != "train"
                    else safe_hash((
                        self.epoch, index, self.seed, "joint_event",
                        attempt, int(trajectory_id), int(step),
                    ))
                )
                neighbor_rng = np.random.default_rng(neighbor_rng_seed)

                if hasattr(dataset, "get_joint_event_targets"):
                    event_targets = dataset.get_joint_event_targets(
                        trajectory_id, step, neighbor_rng,
                    )
                else:
                    legacy_neighbors = dataset.get_temporal_neighbor_samples(
                        trajectory_id, step, neighbor_rng,
                    )
                    legacy_neighbors.setdefault("current_lang_override", None)
                    event_targets = {
                        "long_event_supervisions": [{"mode": "temporal", **legacy_neighbors}],
                        "half_event": None,
                        "current_lang_override": legacy_neighbors.get("current_lang_override"),
                    }

                data = dataset.transforms(raw_data)

                prim_images, wrist_views = [], []
                prim_future_images, wrist_future_views = [], []
                long_buffers = []
                for supervision in event_targets.get("long_event_supervisions", []):
                    long_buffers.append({
                        "mode": supervision.get("mode", "event"),
                        "source": supervision,
                        "prev_prim": [],
                        "prev_wrist": [],
                        "next_prim": [],
                        "next_wrist": [],
                    })
                half_event = event_targets.get("half_event")
                half_prim, half_wrist = [], []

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

                    half_image = self._neighbor_to_pil(
                        half_event, video_key, self.image_resize_size,
                    )

                    is_wrist = "wrist" in video_key
                    if not is_wrist:
                        prim_images.append(image)
                        if future_image is not None:
                            if isinstance(future_image, list):
                                prim_future_images.extend(future_image)
                            else:
                                prim_future_images.append(future_image)
                        if half_image is not None:
                            half_prim.append(half_image)
                    else:
                        wrist_views.append(image)
                        if future_image is not None:
                            if isinstance(future_image, list):
                                wrist_future_views.extend(future_image)
                            else:
                                wrist_future_views.append(future_image)
                        if half_image is not None:
                            half_wrist.append(half_image)

                    for buffer in long_buffers:
                        source = buffer["source"]
                        prev_image = self._neighbor_to_pil(
                            source.get("rnd_prev"), video_key, self.image_resize_size,
                        )
                        next_image = self._neighbor_to_pil(
                            source.get("rnd_next"), video_key, self.image_resize_size,
                        )
                        if not is_wrist:
                            if prev_image is not None:
                                buffer["prev_prim"].append(prev_image)
                            if next_image is not None:
                                buffer["next_prim"].append(next_image)
                        else:
                            if prev_image is not None:
                                buffer["prev_wrist"].append(prev_image)
                            if next_image is not None:
                                buffer["next_wrist"].append(next_image)

                all_images = prim_images + wrist_views
                all_future_images = prim_future_images + wrist_future_views
                half_event_images = half_prim + half_wrist

                language = data[dataset.modality_keys["language"][0]][0]
                lang_override = event_targets.get("current_lang_override")
                if lang_override and not event_targets.get("long_event_supervisions"):
                    language = lang_override

                long_event_supervisions = []
                for buffer in long_buffers:
                    source = buffer["source"]
                    prev_images = buffer["prev_prim"] + buffer["prev_wrist"]
                    next_images = buffer["next_prim"] + buffer["next_wrist"]
                    prev_lang = source["rnd_prev"].get("lang", "") if source.get("rnd_prev") is not None else ""
                    next_lang = source["rnd_next"].get("lang", "") if source.get("rnd_next") is not None else ""
                    long_event_supervisions.append({
                        "mode": buffer["mode"],
                        "prev_images": prev_images,
                        "next_images": next_images,
                        "prev_lang": prev_lang,
                        "next_lang": next_lang,
                        "has_prev": source.get("rnd_prev") is not None and len(prev_images) > 0 and bool(prev_lang),
                        "has_next": source.get("rnd_next") is not None and len(next_images) > 0 and bool(next_lang),
                    })

                first_long = long_event_supervisions[0] if long_event_supervisions else None
                rnd_prev_images = first_long["prev_images"] if first_long else []
                rnd_next_images = first_long["next_images"] if first_long else []
                rnd_prev_lang = first_long["prev_lang"] if first_long else ""
                rnd_next_lang = first_long["next_lang"] if first_long else ""
                has_rnd_prev = bool(first_long and first_long["has_prev"])
                has_rnd_next = bool(first_long and first_long["has_next"])

                half_event_direction = half_event.get("direction", "") if half_event else ""
                has_half_event = half_event is not None and len(half_event_images) > 0

                action = []
                for action_key in dataset.modality_keys["action"]:
                    action.append(data[action_key])
                action = np.concatenate(action, axis=1).astype(np.float16)

                sample = dict(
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
                    long_event_supervisions=long_event_supervisions,
                    half_event_images=half_event_images,
                    half_event_direction=half_event_direction,
                    has_half_event=has_half_event,
                    event_mode="joint" if long_event_supervisions else "half_episode",
                )

                if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ["False", False]:
                    state = []
                    for state_key in dataset.modality_keys["state"]:
                        state.append(data[state_key])
                    sample["state"] = np.concatenate(state, axis=1).astype(np.float16)

                return sample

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
        # Keyed by robot_type, not data_name: modality.json describes the
        # data schema (state/action dims, video keys), which is fixed by the
        # data_config / robot_type, not by the on-disk folder name. For
        # agibot_world data_name == robot_type so this didn't matter; once
        # other multi-image datasets reuse the same config under different
        # folder names (e.g. Gen-EgoData -> gen_egodata) the distinction shows.
        modality_dict=DEFAULT_MODALITY_DICTS.get(robot_type),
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
            f"long_groups={[(s.get('mode'), s.get('has_prev'), s.get('has_next')) for s in sample.get('long_event_supervisions', [])]}",
            f"half={sample.get('has_half_event')}:{sample.get('half_event_direction')}",
        )
    print("Event modes observed:", seen_modes)
