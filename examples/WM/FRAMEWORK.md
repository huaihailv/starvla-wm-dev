# WM Fixed-layout Temporal Prediction

This note summarizes the current QwenGR00TDynamic35 WM training path.

## Goal

The framework trains three image-latent prediction objectives together with the action policy:

```text
observed frames + learnable query slots + instruction -> short future frame latent
observed frames + event prompt/instruction             -> previous event frame latent
observed frames + event prompt/instruction             -> next event frame latent
```

The short future branch predicts the intra-event future image. The previous/next event branches predict one sampled frame embedding from the neighboring event clip.

## Fixed Input Layout

The dataloader builds fixed-length Qwen3.5 inputs:

```text
<left image padding> <image_1> ... <image_n>
<query slot_1> ... <query slot_k>
<left instruction padding> <instruction tokens>
```

The collator returns fixed positions:

```python
qwen_fixed_positions = {
    "image_end": ...,
    "query_start": ...,
    "query_end": ...,
    "instruction_end": ...,
}
```

`image_block_max_tokens` makes image/query/instruction end positions stable across samples with different input-frame counts. If it is unset, positions are only fixed inside the current batch.

## Learnable Query Tokens

Query tokens are not tokenizer special tokens.

The dataloader fills query slots with pad-token ids. Inside `QwenGR00TDynamic35`, the framework builds normal Qwen input embeddings and replaces the fixed query slice with `self.input_query_embeddings` before calling Qwen with `inputs_embeds`.

This keeps Qwen's tokenizer and embedding table unchanged. Multimodal RoPE `position_ids` are still computed from the original `input_ids`, image/video grids, attention mask, and multimodal token type ids.

## Prediction Heads

The framework uses two MLP heads:

```python
self.short_future_head  # query hidden states -> future frame visual tokens
self.long_event_head    # pooled full hidden states -> one event frame embedding
```

There is no `self.nfp_head`, no tokenizer-level query-token extension, and no extra event-query parameters.

## Feature Flow

Short future prediction:

```text
query block hidden states -> short_future_head -> future image latent tokens
```

The target is the frozen visual embedding of `all_future_images`. Predicted and target token counts are matched before loss.

Previous/next event prediction:

```text
all event-input hidden states + attention_mask
    -> masked mean pooling
    -> long_event_head
    -> one event frame embedding
```

The target event image visual tokens are mean-pooled into one `[B, H]` frame embedding. Previous and next event branches share `long_event_head`; missing neighbors are masked by `has_rnd_prev` and `has_rnd_next`.

## Main Config Knobs

Edit `examples/WM/train_files/starvla_cotrain_nfp.yaml`:

```yaml
datasets:
  vla_data:
    fixed_layout:
      enabled: true
      num_query_tokens: 32
      learnable_query_tokens: true
      image_block_max_tokens: 264
      instruction_max_tokens: 192

framework:
  next_frame_predict_model:
    short_future_loss_weight: 1.0
    prev_event_loss_weight: 0.3
    next_event_loss_weight: 0.3
```

Current measured Qwen3.5 image-token budget at 224x224:

```text
1 input image  -> 66 tokens
2 input images -> 132 tokens
3 input images -> 198 tokens
4 input images -> 264 tokens
```

Increase `image_block_max_tokens` when increasing the maximum number of observed input frames.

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

For the current GenEgoData test, `annotation_path` points to:

```text
/share/project/lyy/wm_data/atomic_labeling/outputs/atomic_actions_Gen-EgoData-back-1037.jsonl
```

The screenshot-mentioned `atomic_events_Gen-EgoData.jsonl` was not found in accessible searched paths. When that final file is available, update `annotation_path` and schema keys if needed.

## Verified Outputs

Atomic metadata matching:

```text
SOURCE_RECORDS 500
ANNOTATION_RECORDS 1037
MATCHED_EPISODES 500
VALID_CLIP_EPISODES 500
UNMATCHED_FIRST3 []
CLIP_COUNT_MIN_MAX 1 18
```

GenEgoData temporal-neighbor sampling over 24 steps:

```text
DATASET_LEN 14819
TRAJ 500
SAMPLED_STEPS 24
prev: 17
next: 20
both: 13
none: 0
```

Fixed multi-image collation with `image_block_max_tokens: 264`:

```text
FIXED_POS {'image_end': 263, 'query_start': 264, 'query_end': 295, 'instruction_end': 487}
FIXED_SHAPE (4, 488)
ATTN_AT_FIXED_POS [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]
QUERY_SLOT_INPUT_IDS_HEAD [248044, 248044, 248044, 248044, 248044]
```

Latest static checks:

```text
INPUT_EMBED_QUERY_STATIC_CHECKS_OK
NO_TOKENIZER_QUERY_OR_EVENT_QUERY_LOGIC
EVENT_POOLING_STATIC_CHECK_OK
PYCOMPILE_EXIT:0
```

## Modified Files

Core files for this path:

```text
starVLA/dataloader/lerobot_datasets.py
starVLA/model/modules/vlm/QWen3_5.py
starVLA/model/framework/QwenGR00TDynamic35.py
examples/WM/train_files/starvla_cotrain_nfp.yaml
examples/WM/FRAMEWORK.md
```

Related detailed note:

```text
examples/WM/TEMPORAL_EVENT_TRAINING_NOTES.md
```
