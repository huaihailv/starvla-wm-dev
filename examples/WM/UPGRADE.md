# StarVLA WM Upgrade Notes

This document summarizes the WM-related changes made on top of the original `starVLA` project. It replaces the older `FRAMEWORK.md` and `TEMPORAL_EVENT_TRAINING_NOTES.md` notes with one module-oriented upgrade record.

## 1. Upgrade Overview

The upgrade adds a fixed-layout Qwen3.5 world-model training path with temporal event supervision:

```text
observed frames
+ short learnable visual query block
+ instruction
+ long learnable visual query block
-> short future frame prediction
-> previous / next event frame prediction
```

The main goals are:

- Keep image-token end positions and instruction-token end positions fixed across variable input-frame counts.
- Add learnable query tokens at the `inputs_embeds` level without modifying the tokenizer.
- Use one short-range head for intra-event future-frame prediction.
- Use one shared long-range head for previous/next event-frame prediction.
- Let GenEgoData and future LeRobot datasets provide previous/next event frames through `meta/info.json` atomic annotations.
- Run the upgraded path in 16-node distributed training by default; `EXCLUDE_WORKERS` remains available for manual fault isolation.

## 2. Data And Atomic Event Sampling

### What Changed

LeRobot VLA samples can now carry temporal neighbor supervision:

```text
all_future_images      # original short future target
rnd_prev_images        # random frame from previous atomic clip
rnd_next_images        # random frame from next atomic clip
rnd_prev_language      # previous clip language
rnd_next_language      # next clip language
has_rnd_prev           # valid previous-event supervision mask
has_rnd_next           # valid next-event supervision mask
```

The previous/next frames are sampled from the current LeRobot-aligned step timeline, not from arbitrary original-video FPS. This keeps sampled frames aligned with the frames that the dataloader already uses for training.

### Atomic Annotation Contract

Each LeRobot dataset can opt in through `meta/info.json`:

```json
{
  "atomic_anno": {
    "annotation_path": "/path/to/atomic_events.jsonl",
    "source_records_path": "/path/to/source_records.jsonl",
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

Expected annotation record shape:

```json
{
  "video_path": "/share/project/.../video.mp4",
  "atomic_actions": [
    {
      "index": 1,
      "action": "pick up the garment",
      "start_time_sec": 12.0,
      "end_time_sec": 16.0
    }
  ]
}
```

### Files Changed

```text
starVLA/dataloader/lerobot_datasets.py
```

External dataset metadata expected by this logic:

```text
/share/project/hotel/lerobot_video_data_1fps/<dataset>/meta/info.json
/share/project/hotel/lerobot_video_data_1fps/<dataset>/meta/source_records.jsonl
```

## 3. Fixed-layout Input Construction

### What Changed

The VLA collator now builds fixed-position Qwen3.5 inputs:

```text
[left-padded observed image tokens]
[short query block: vision_start + learnable patch queries + vision_end]
[left-padded instruction tokens]
[long query block: vision_start + learnable patch queries + vision_end]
```

The collator exposes stable positions through `qwen_fixed_positions`:

```python
{
    "image_end": int,
    "short_query_start": int,
    "short_query_end": int,
    "instruction_end": int,
    "long_query_start": int,
    "long_query_end": int,
}
```

Current four-image Qwen3.5 layout at 256x256 input resolution:

```text
4 images * (1 vision_start + 64 patch tokens + 1 vision_end) = 264 sequence slots
4 images * 64 patch-query tokens = 256 learnable query tokens
Processor probe: one 256x256 image gives image_grid_thw=[1,16,16] and 64 image_pad tokens.
```

`image_block_max_tokens` fixes the observed-image block length. `instruction_max_tokens` fixes the instruction block length.

### Files Changed

```text
starVLA/dataloader/lerobot_datasets.py
starVLA/dataloader/gr00t_lerobot/datasets.py
examples/WM/train_files/starvla_cotrain_nfp.yaml
```

## 4. Qwen3.5 WM Model Architecture

### What Changed

`QwenGR00TDynamic35` now uses two learnable query groups inserted at `inputs_embeds` level:

```python
self.short_query_embeddings
self.long_query_embeddings
```

Only patch-query slots are replaced by learnable embeddings. The surrounding `vision_start` and `vision_end` slots keep normal Qwen token embeddings, so multimodal RoPE and Qwen token conventions remain consistent with the original model path.

The prediction heads are:

```python
self.short_future_head  # short query hidden states -> future frame visual tokens
self.long_event_head    # long query hidden states  -> prev/next event visual tokens
```

Removed or avoided behavior:

```text
self.nfp_head                         # replaced by short_future_head
extra event query parameters          # removed
query-token tokenizer extension       # not used
_match_token_count hard-code alignment # removed from active prediction path
```

Loss behavior:

```text
short_future_loss -> supervised by all_future_images
prev_event_loss   -> supervised by rnd_prev_images when has_rnd_prev is true
next_event_loss   -> supervised by rnd_next_images when has_rnd_next is true
```

A zero-connected auxiliary loss keeps conditional query/head parameters visible to ZeRO/DDP even when a rank has no previous/next event supervision in a batch.

### Files Changed

```text
starVLA/model/framework/QwenGR00TDynamic35.py
```

## 5. Training Loop And Batch Pass-through

### What Changed

The training path now passes temporal fields and fixed-layout tensors from dataloader to model. The trainer also includes stage logging that helped identify whether the distributed job was blocked in data loading, forward, backward, grad clipping, or optimizer step.

The VLM dataloader can be enabled together with the VLA dataloader. For the current setup, use `VLM_DATASET_USE=all`; `sharegpt4v_coco` is not a valid key in the current `qwen_data_config.py`.

### Files Changed

```text
starVLA/training/train_starvla_cotrain.py
starVLA/training/trainer_utils/trainer_tools.py
```

Related VLM dataset config file, used but not changed in this upgrade:

```text
starVLA/dataloader/qwenvl_llavajson/qwen_data_config.py
```

## 6. Config And Distributed Launch

### Main YAML Knobs

Edit:

```text
examples/WM/train_files/starvla_cotrain_nfp.yaml
```

Important fields:

```yaml
datasets:
  vla_data:
    default_image_resolution: [3, 256, 256]
    fixed_layout:
      enabled: true
      num_query_tokens: 256
      learnable_query_tokens: true
      allow_unsupervised_query_grad: false
      image_block_max_tokens: 264
      instruction_max_tokens: 192

framework:
  next_frame_predict_model:
    short_future_loss_weight: 1.0
    prev_event_loss_weight: 0.3
    next_event_loss_weight: 0.3
```

### Distributed Scripts

Added production launch scripts for the two-query WM path:

```text
examples/WM/train_files/run_wm_train_node16_two_query_job_dist.sh
examples/WM/train_files/run_wm_train_qwen35_two_query_job_dist.sh
```

Current 16-node launch pattern:

```bash
cd /share/project/lhh/starVLA
BASE_PREFIX=<job-prefix> \
NCCL_IB_DISABLE=0 \
MASTER_PORT=23456 \
VLM_DATASET_USE=all \
JOB_DIST_RUN_ID=<run_id> \
bash examples/WM/train_files/run_wm_train_node16_two_query_job_dist.sh start
```

The script launches master plus workers `0-14` by default, for 16 nodes and 128 GPUs. Set `EXCLUDE_WORKERS` only when a worker must be isolated.

## 7. Verification Record

### Static Checks

```text
INPUT_EMBED_QUERY_STATIC_CHECKS_OK
NO_TOKENIZER_QUERY_OR_EVENT_QUERY_LOGIC
QUERY_WRAPPER_STATIC_CHECK_OK
PYCOMPILE_EXIT:0
```

Latest syntax check used before upload:

```text
git diff --check: passed
py_compile: passed for QwenGR00TDynamic35.py, lerobot_datasets.py,
            train_starvla_cotrain.py, trainer_tools.py
```

### GenEgoData Temporal Sampling

```text
DATASET_LEN 14819
TRAJ 500
SAMPLED_STEPS 24
prev: 17
next: 20
both: 13
none: 0
```

### Fixed-position Collation

```text
FIXED_POS {
  image_end: 263,
  short_query_start: 264,
  short_query_end: 527,
  instruction_end: 719,
  long_query_start: 720,
  long_query_end: 983
}
FIXED_SHAPE (4, 984)
```

### Real Distributed Training

Last completed distributed verification on 2026-05-05 before restoring all workers:

```text
run_id: job_dist_qwen35_two_query_short_long_20260505_192604
nodes: master + worker-0..6 + worker-8..14
worker-7: excluded in that verification run
GPUs: 120
NCCL_IB_DISABLE: 0
VLM_DATASET_USE: all
errors: 0
progress: observed past 500 / 148756 steps
model_times: about 1.3-2.4s/step
data_times: about 0.011-0.023s
GenEgoData atomic annotations: 500/500 episodes matched
status: training is running normally
Current 16-node configuration is pending the next user-approved launch.
```

## 8. File-by-module Summary

| Module | Files |
| --- | --- |
| Temporal event sampling | `starVLA/dataloader/lerobot_datasets.py` |
| Fixed-layout VLA input | `starVLA/dataloader/lerobot_datasets.py`, `examples/WM/train_files/starvla_cotrain_nfp.yaml` |
| Qwen3.5 two-query WM model | `starVLA/model/framework/QwenGR00TDynamic35.py` |
| Training pass-through and stage logging | `starVLA/training/train_starvla_cotrain.py`, `starVLA/training/trainer_utils/trainer_tools.py` |
| Distributed launch | `examples/WM/train_files/run_wm_train_node16_two_query_job_dist.sh`, `examples/WM/train_files/run_wm_train_qwen35_two_query_job_dist.sh` |
| Upgrade documentation | `examples/WM/UPGRADE.md` |

## 9. Practical Notes

- Current VLA training uses `default_image_resolution: [3, 256, 256]`; `gr00t_lerobot/datasets.py` resizes current, future, previous-event, and next-event frames from this config.
- Keep `num_query_tokens=256` for four 256x256 observed images because the Qwen3.5 processor still emits 64 patch-query slots per image.
- Keep `image_block_max_tokens=264` because it includes `vision_start` and `vision_end` wrappers for four images.
- Increase both values coherently if the maximum observed-frame count changes.
- Keep `allow_unsupervised_query_grad=false` unless intentionally allowing unsupervised prefix query tokens to be updated through later supervised query tokens.
- Use `VLM_DATASET_USE=all` for the current VLM setup, or choose another key that actually exists in `qwen_data_config.py`.
- If distributed backward hangs again, first check whether conditional supervision parameters are visible on all ranks and whether any rank has silently failed during data loading.
