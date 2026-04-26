# Temporal Event Training Notes

This document records the recent changes for temporal neighbor supervision in the `WM` workflow, the expected `atomic_anno` metadata format, and the recommended procedure for integrating a new LeRobot dataset.

## 1. Summary of Implemented Changes

The current implementation extends the VLA training path so that a sample can optionally include:

- `all_future_images`: the original fixed-offset future frame target
- `rnd_prev_images`: a random frame sampled from the previous atomic clip
- `rnd_next_images`: a random frame sampled from the next atomic clip
- `rnd_prev_lang`: clip-level language for the previous atomic event
- `rnd_next_lang`: clip-level language for the next atomic event
- `has_rnd_prev`: whether a valid previous clip sample exists
- `has_rnd_next`: whether a valid next clip sample exists

The temporal neighbor frames are sampled strictly from the existing LeRobot step timeline. This means the selected `prev` and `next` frames are aligned to the current dataset sampling FPS and timestamps, rather than being decoded from arbitrary original-video timestamps.

## 2. Files Modified

The following repository files were updated:

- `starVLA/dataloader/gr00t_lerobot/datasets.py`
- `starVLA/dataloader/lerobot_datasets.py`
- `starVLA/dataloader/__init__.py`
- `starVLA/model/framework/QwenGR00TDynamic35.py`
- `examples/WM/train_files/starvla_cotrain_nfp.yaml`

In addition, the external dataset metadata file was updated:

- `/share/project/hotel/lerobot_video_data_1fps/GenEgoData/meta/info.json`

## 3. Dataloader Behavior

### 3.1 Clip-aware temporal sampling

`LeRobotSingleDataset` now checks whether `meta/info.json` contains an `atomic_anno` field.

If present, it lazily loads:

- the LeRobot-side `source_records.jsonl`
- the external atomic annotation file

It then builds an episode-level index and, for each current `(trajectory_id, step)` sample:

1. finds the current LeRobot step timestamp
2. locates the current atomic clip using `start_time_sec/end_time_sec`
3. samples one random valid LeRobot step from the previous clip
4. samples one random valid LeRobot step from the next clip

The current implementation does **not** sample using original FPS or original frame indices. The final sampled frame always comes from the current LeRobot step sequence.

### 3.2 Prompt construction

The current VLA batch construction uses three prompt families:

- current frame branch:
  - `CoT_prompt`
- fixed future branch:
  - `CoT_prompt`
- previous-event prediction branch:
  - `prev_event_prompt`
- next-event prediction branch:
  - `next_event_prompt`

The current YAML templates are:

```yaml
CoT_prompt: "Your task is {instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."
prev_event_prompt: "The current task is {instruction}. Please predict the image latent distribution of the previous event."
next_event_prompt: "The current task is {instruction}. Please predict the image latent distribution of the next event."
```

For `prev` and `next`, the prediction input uses the current frame plus the corresponding event prompt, while the target is the random neighbor frame's visual embedding.

### 3.3 Batch outputs

`collate_fn()` now returns:

- `qwen_inputs`
- `qwen_future_inputs`
- `qwen_prev_inputs`
- `qwen_next_inputs`
- `qwen_prev_target_inputs`
- `qwen_next_target_inputs`
- `actions`
- `state`
- `instructions`
- `has_rnd_prev`
- `has_rnd_next`

It also still returns raw `rnd_*` image/lang fields for convenience during development.

## 4. Framework Behavior

`QwenGR00TDynamic35.forward()` now computes:

- the original future-image NFP loss
- an additional previous-event loss
- an additional next-event loss

The current loss keys returned by `forward()` include:

- `nfp_mse_loss_0`
- `nfp_cosine_loss_0`
- `prev_nfp_mse_loss`
- `prev_nfp_cosine_loss`
- `next_nfp_mse_loss`
- `next_nfp_cosine_loss`
- `prev_event_loss`
- `next_event_loss`
- `raw_action_loss`
- `action_loss`

Masking behavior:

- if `has_rnd_prev == False`, `prev_event_loss` becomes zero
- if `has_rnd_next == False`, `next_event_loss` becomes zero

This has already been verified with both single-sample and mixed-batch forward tests.

## 5. Expected `atomic_anno` Format

Each LeRobot dataset that wants to use temporal neighbor supervision should declare an `atomic_anno` block in `meta/info.json`.

Recommended format:

```json
{
  "atomic_anno": {
    "annotation_path": "/absolute/path/to/atomic_annotations.jsonl",
    "source_records_path": "/absolute/path/to/meta/source_records.jsonl",
    "source_record_match_key": "relative_path",
    "annotation_match_mode": "relative_path_from_video_path",
    "annotation_relative_path_anchor": "Domestic_Services_mp4_all",
    "video_path_key": "video_path",
    "clips_key": "atomic_actions",
    "clip_start_key": "start_time_sec",
    "clip_end_key": "end_time_sec",
    "clip_lang_key": "action"
  }
}
```

### Field meanings

- `annotation_path`
  - path to the external clip annotation JSONL
- `source_records_path`
  - path to the LeRobot-side episode/source mapping file
- `source_record_match_key`
  - the key in `source_records.jsonl` used to match one episode to one external video record
- `annotation_match_mode`
  - how to normalize the external `video_path`
- `annotation_relative_path_anchor`
  - anchor used when extracting relative paths from the annotation video path
- `video_path_key`
  - video path field in the annotation file
- `clips_key`
  - field containing the clip list
- `clip_start_key`
  - clip start timestamp field
- `clip_end_key`
  - clip end timestamp field
- `clip_lang_key`
  - clip-level language field

### Expected atomic annotation record shape

Example:

```json
{
  "video_path": "/share/project/.../video.mp4",
  "atomic_actions": [
    {
      "index": 1,
      "action": "pick up the garment",
      "start_time_sec": 12.0,
      "end_time_sec": 16.0
    },
    {
      "index": 2,
      "action": "fold the left side of the garment",
      "start_time_sec": 16.0,
      "end_time_sec": 21.0
    }
  ]
}
```

## 6. How to Integrate a New LeRobot Dataset

To add temporal neighbor supervision for a new dataset, the recommended steps are:

1. Prepare the normal LeRobot dataset as usual.
2. Ensure `meta/source_records.jsonl` can map each LeRobot episode back to the original source video.
3. Prepare an external clip-level annotation file with:
   - one video record per source video
   - ordered clip segments
   - clip start/end timestamps
   - clip-level language
4. Add an `atomic_anno` block to `meta/info.json`.
5. Verify that the `source_record_match_key` and `annotation_match_mode` can correctly align episodes to annotation records.
6. Run a small batch test and verify:
   - `has_rnd_prev/has_rnd_next`
   - prompt construction
   - masking behavior for missing neighbors

## 7. Current Limitations and Expected Next Improvements

The current implementation is functional, but there are several expected next steps:

### 7.1 Loss weighting

The YAML currently uses:

```yaml
prev_event_loss_weight: 1.0
next_event_loss_weight: 1.0
```

These weights are likely too aggressive for the first full training run. A safer starting point is:

```yaml
prev_event_loss_weight: 0.3
next_event_loss_weight: 0.3
```

### 7.2 Shared head vs separate heads

The current implementation reuses the same NFP head for:

- future prediction
- previous-event prediction
- next-event prediction

This is the simplest functional version, but the three objectives may eventually interfere with each other. A future improvement is to split them into dedicated heads.

### 7.3 Prompt cleanup

Some instructions already end with punctuation, which can produce doubled punctuation in rendered prompts. A small prompt-normalization step would improve cleanliness.

### 7.4 Raw batch field cleanup

For now, `rnd_prev_images`, `rnd_next_images`, `rnd_prev_lang`, and `rnd_next_lang` are still returned in the training batch. They are useful for debugging, but can be removed later if a cleaner batch interface is preferred.

### 7.5 Target-side efficiency

`qwen_prev_target_inputs` and `qwen_next_target_inputs` still go through the full processor path even though the target ultimately uses only visual embeddings. This can be optimized later to reduce tokenization and template overhead.
