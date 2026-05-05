# WM Fixed-layout Temporal Prediction

This document records the current QwenGR00TDynamic35 world-model training path in `starVLA`.

## Training Objective

The model trains one short-range frame prediction target and two long-range event targets:

```text
observed frames + short learnable query block + instruction + long learnable query block

short query hidden states -> short_future_head -> future frame visual embeddings
long query hidden states  -> long_event_head   -> previous/next event frame visual embeddings
```

The short branch predicts `all_future_images`. The long branch predicts `rnd_prev_images` and/or `rnd_next_images` sampled from neighboring atomic event clips. Previous and next event prediction share `long_event_head`.

## Fixed Input Layout

The VLA dataloader builds fixed-position Qwen3.5 sequences:

```text
[left-padded observed image tokens]
[short query block: vision_start + learnable patch queries + vision_end]
[left-padded instruction tokens]
[long query block: vision_start + learnable patch queries + vision_end]
```

The collator returns stable positions in `qwen_fixed_positions`:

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

`image_block_max_tokens` and `instruction_max_tokens` keep the image end and instruction end positions fixed across samples with different input-frame counts.

## Learnable Query Tokens

Query tokens are inserted at the `inputs_embeds` level, not added to the tokenizer. The query block mirrors Qwen vision-wrapper structure:

```text
vision_start + patch-query tokens + vision_end
```

For four observed images at the current resolution:

```text
4 images * (1 vision_start + 64 patch tokens + 1 vision_end) = 264 sequence slots
4 images * 64 patch-query tokens = 256 learnable query tokens
```

Only patch-query slots are replaced by `self.short_query_embeddings` or `self.long_query_embeddings`; `vision_start` and `vision_end` keep normal Qwen embeddings. Multimodal RoPE is still computed from the original `input_ids`, image grids, attention mask, and multimodal token type ids.

By default, unsupervised query-prefix positions are detached from the learnable query parameters. Set `allow_unsupervised_query_grad: true` if query-prefix tokens should also receive gradients through later supervised query tokens.

## Prediction Heads

The framework now uses:

```python
self.short_future_head  # short query hidden states -> future frame latent tokens
self.long_event_head    # long query hidden states  -> prev/next event latent tokens
```

There is no `self.nfp_head`, no tokenizer-level query-token extension, and no separate event-query parameter set.

Loss alignment is token-wise. The heads predict over query hidden states, and the loss uses the supervised patch-token span that matches the frozen target visual embeddings. There is no `_match_token_count` hard-code path.

A zero-connected auxiliary loss keeps conditional heads/queries visible to ZeRO/DDP even when a rank has no prev/next event supervision in a batch.

## Atomic Annotation Contract

Each LeRobot dataset can opt into event sampling through `meta/info.json`:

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

Expected annotation record:

```json
{
  "video_path": ".../video.mp4",
  "atomic_actions": [
    {
      "start_time_sec": 0.0,
      "end_time_sec": 4.2,
      "action": "rest hands on the desk"
    }
  ]
}
```

The dataloader samples `rnd_prev_images` and `rnd_next_images` from previous/next clips after mapping the clip time to the LeRobot-aligned FPS timeline. It also returns `rnd_prev_language`, `rnd_next_language`, `has_rnd_prev`, and `has_rnd_next`.

## Main Config Knobs

Edit `examples/WM/train_files/starvla_cotrain_nfp.yaml`:

```yaml
datasets:
  vla_data:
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

Runtime script knobs:

```bash
BASE_PREFIX=<job-prefix>          # job id prefix
EXCLUDE_WORKERS=7                 # comma-separated worker ids to skip
NCCL_IB_DISABLE=0                 # enable IB
VLM_DATASET_USE=all               # valid all-dataset VLM entry
VLM_EVAL_DATASET=all              # defaults to VLM_DATASET_USE
```

`sharegpt4v_coco` is not a valid key in the current `qwen_data_config.py`; use `all` or another key listed in `data_dict`.

## Distributed Launch

The current production launch path is:

```bash
cd /share/project/lhh/starVLA
BASE_PREFIX=job-61da5b64-f633-4546-ab08-b1cf4d43dd5b \
EXCLUDE_WORKERS=7 \
NCCL_IB_DISABLE=0 \
MASTER_PORT=23456 \
VLM_DATASET_USE=all \
JOB_DIST_RUN_ID=<run_id> \
bash examples/WM/train_files/run_wm_train_node16_two_query_job_dist.sh start
```

The script launches master plus workers `0-6` and `8-14`, for 15 nodes and 120 GPUs.

## Verified Results

Static and dataloader checks previously passed:

```text
INPUT_EMBED_QUERY_STATIC_CHECKS_OK
NO_TOKENIZER_QUERY_OR_EVENT_QUERY_LOGIC
QUERY_WRAPPER_STATIC_CHECK_OK
PYCOMPILE_EXIT:0
```

GenEgoData temporal sampling check:

```text
DATASET_LEN 14819
TRAJ 500
SAMPLED_STEPS 24
prev: 17
next: 20
both: 13
none: 0
```

Fixed-position collation check with `image_block_max_tokens: 264`:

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

Real distributed training check on 2026-05-05:

```text
run_id: job_dist_qwen35_two_query_short_long_20260505_192604
nodes: master + worker-0..6 + worker-8..14
worker-7: excluded
GPUs: 120
NCCL_IB_DISABLE: 0
VLM_DATASET_USE: all
errors: 0
progress: observed at least 468 / 148756 steps
model_times: about 1.3-2.4s/step
data_times: about 0.011-0.023s
GenEgoData atomic annotations: 500/500 episodes matched
status: training is running normally
```

## Modified Files

Core implementation:

```text
starVLA/dataloader/lerobot_datasets.py
starVLA/model/framework/QwenGR00TDynamic35.py
starVLA/training/train_starvla_cotrain.py
starVLA/training/trainer_utils/trainer_tools.py
examples/WM/train_files/starvla_cotrain_nfp.yaml
```

Distributed launch scripts:

```text
examples/WM/train_files/run_wm_train_node16_two_query_job_dist.sh
examples/WM/train_files/run_wm_train_qwen35_two_query_job_dist.sh
```
