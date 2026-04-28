# QwenGR00TDynamic35 Fixed-layout Framework

This document records the fixed-layout temporal prediction update for the WM training path.

## 1. Input Layout

The VLA collator now builds Qwen3.5 inputs with a fixed block layout:

```text
<pad_img> ... <pad_img> <image_1> <image_2> ... <image_n>
<query_1> ... <query_k>
<pad_inst> ... <pad_inst> <instruction tokens>
```

The image block supports multiple input frames. Real image tokens are right-aligned inside the image block, so shorter samples are padded on the left:

```text
<pad><pad><image_1><image_2>...<image_n>
```

The collator returns fixed positions for every prediction input:

```python
qwen_fixed_positions = {
    "image_end": ...,
    "query_start": ...,
    "query_end": ...,
    "instruction_end": ...,
}
```

These positions are fixed globally when `image_block_max_tokens` is configured. If it is `null`, the collator uses the maximum image block length in the current batch, which is useful for debugging but does not guarantee identical positions across batches.

## 2. Query Tokens

The fixed query block can use learnable tokenizer special tokens:

```yaml
datasets:
  vla_data:
    fixed_layout:
      enabled: true
      num_query_tokens: 32
      learnable_query_tokens: true
      image_block_max_tokens: 264
      instruction_max_tokens: 192
```

When enabled, the following tokens are registered in both the dataloader tokenizer and the Qwen3.5 model tokenizer:

```text
<|vla_query_0|> ... <|vla_query_31|>
```

`QWen3_5.py` resizes the model token embeddings after adding these tokens.

If `learnable_query_tokens: false`, the collator keeps the query block interface but fills it with pad-token ids. That mode is useful for ablations, but the query block is not learnable in that case.

## 3. Prediction Heads

`QwenGR00TDynamic35` no longer uses `self.nfp_head`.

The framework now uses two MLP modules:

```python
self.short_future_head
self.long_event_head
```

The short-range and long-range branches use separate MLPs. The long-range previous-event and next-event branches share the same MLP.

## 4. Feature Sources

The framework does not use the old dynamic `image_mask = input_ids == image_token_id` feature path.

Instead, it reads fixed positions emitted by the collator:

```text
query block hidden states       -> short future prediction
instruction_end hidden state    -> previous / next event prediction
```

The causal ordering is intentional:

- query tokens are placed before the instruction, so the query block only attends to image context and query tokens
- the instruction end token is placed at the end, so it attends to image context, query tokens, and the full instruction

## 5. Short-range Future Branch

Short-range prediction uses the full query block:

```text
query hidden states -> short_future_head -> future image latent
```

The target is the frozen visual embedding of `all_future_images`.

The loss keys are:

```text
nfp_mse_loss_0
nfp_cosine_loss_0
short_future_loss_0
```

The configured weight is:

```yaml
framework:
  next_frame_predict_model:
    short_future_loss_weight: 1.0
```

## 6. Long-range Event Branch

Long-range event prediction uses the instruction end hidden state plus learnable long-event query offsets:

```text
instruction_end_hidden + long_event_queries -> long_event_head -> event image latent
```

The same `long_event_head` is used for both:

- previous event prediction
- next event prediction

The targets are the frozen visual embeddings of:

- `rnd_prev_images`
- `rnd_next_images`

The loss keys are:

```text
prev_nfp_mse_loss
prev_nfp_cosine_loss
prev_event_loss
next_nfp_mse_loss
next_nfp_cosine_loss
next_event_loss
```

Missing neighbor events are masked:

- `has_rnd_prev == False` makes `prev_event_loss == 0`
- `has_rnd_next == False` makes `next_event_loss == 0`

Recommended initial weights:

```yaml
framework:
  next_frame_predict_model:
    prev_event_loss_weight: 0.3
    next_event_loss_weight: 0.3
    long_event_num_queries: 32
```

## 7. Modified Files

Repository files modified by this framework update:

- `starVLA/dataloader/__init__.py`
- `starVLA/dataloader/lerobot_datasets.py`
- `starVLA/model/modules/vlm/QWen3_5.py`
- `starVLA/model/framework/QwenGR00TDynamic35.py`
- `examples/WM/train_files/starvla_cotrain_nfp.yaml`
- `examples/WM/FRAMEWORK.md`

Related earlier temporal annotation document:

- `examples/WM/TEMPORAL_EVENT_TRAINING_NOTES.md`

## 8. Current Test Coverage

The current implementation has been tested with:

- fixed-layout dataloader construction
- query token registration
- fixed `image_end`, `query_end`, and `instruction_end` positions
- Qwen3.5 forward pass through the fixed layout
- short future loss
- previous event loss
- next event loss
- absence of the old `self.nfp_head` attribute

Example verified positions:

```text
image_end: 65
query_start: 66
query_end: 97
instruction_end: 289
```

Example verified sequence shape:

```text
qwen_inputs.input_ids: (1, 290)
```

For Qwen3.5 with 224x224 image inputs, measured image block lengths are:

```text
1 image  -> 66 image-block tokens
2 images -> 132 image-block tokens
3 images -> 198 image-block tokens
4 images -> 264 image-block tokens
```

With `image_block_max_tokens: 264`, a mixed batch containing 1, 2, 3, and 4 input images was verified to use the same fixed positions for current, previous-event, and next-event prediction inputs:

```text
image_end: 263
query_start: 264
query_end: 295
instruction_end: 487
qwen_inputs.input_ids: (4, 488)
```

The attention mask at `image_end`, `query_end`, and `instruction_end` was verified as active for all samples in that mixed batch:

```text
[[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]
```

The first learnable query token ids were verified as:

```text
[248077, 248078, 248079, 248080, 248081]
```

GenEgoData atomic annotation integration was also checked after updating the dataset metadata:

```text
source_records: 500
annotation_records: 1037
matched_episodes: 500/500
valid_clip_episodes: 500/500
unmatched_episodes: 0
```

A 24-step GenEgoData temporal-neighbor sample test produced:

```text
has_prev: 17/24
has_next: 20/24
has_both: 13/24
has_neither: 0/24
decoded_neighbor_frame_shape: (1, 1300, 1600, 3)
```

The sampled examples included current clip language plus previous-event and next-event language, confirming that `rnd_prev_images`, `rnd_next_images`, `rnd_prev_lang`, and `rnd_next_lang` are populated when neighboring clips exist.

## 9. Config Knobs

The main knobs live in `examples/WM/train_files/starvla_cotrain_nfp.yaml`:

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
    long_event_num_queries: 32
```

Use these fields as follows:

- `num_query_tokens`: number of fixed learnable query tokens used for short future prediction.
- `learnable_query_tokens`: if true, register `<|vla_query_i|>` tokens and resize the Qwen3.5 embedding table; if false, keep the query block interface but fill it with pad-token ids.
- `image_block_max_tokens`: globally fixed image block length. This should be at least `66 * max_input_images` for current 224x224 Qwen3.5 image inputs.
- `instruction_max_tokens`: globally fixed instruction block length. Longer prompts are left-truncated to this budget.
- `long_event_num_queries`: number of latent prediction tokens produced for previous-event and next-event prediction.
- `short_future_loss_weight`, `prev_event_loss_weight`, `next_event_loss_weight`: loss weights for short future, previous event, and next event supervision.

The current WM config supports up to 4 input images:

```text
1 image  -> 66 image-block tokens
2 images -> 132 image-block tokens
3 images -> 198 image-block tokens
4 images -> 264 image-block tokens
```

If the maximum number of input images changes, update `datasets.vla_data.fixed_layout.image_block_max_tokens` in `examples/WM/train_files/starvla_cotrain_nfp.yaml`. For example, use `198` for 3 images or `396` for 6 images.

## 10. GenEgoData Atomic Metadata

Previous-event and next-event sampling is controlled by each LeRobot dataset's `meta/info.json` `atomic_anno` block. For the current GenEgoData test, the active metadata is:

```json
{
  "annotation_path": "/share/project/lyy/wm_data/atomic_labeling/outputs/atomic_actions_Gen-EgoData-back-1037.jsonl",
  "source_records_path": "/share/project/hotel/lerobot_video_data_1fps/GenEgoData/meta/source_records.jsonl",
  "source_record_match_key": "relative_path",
  "annotation_match_mode": "relative_path_from_video_path",
  "annotation_relative_path_anchor": "Domestic_Services_mp4_all",
  "video_path_key": "video_path",
  "clips_key": "atomic_actions",
  "clip_start_key": "start_time_sec",
  "clip_end_key": "end_time_sec",
  "clip_lang_key": "action"
}
```

The expected annotation structure is one JSONL record per source video. Each record should include a video path and a list of event clips:

```json
{
  "video_path": ".../Domestic_Services_mp4_all/.../video.mp4",
  "atomic_actions": [
    {
      "start_time_sec": 0.0,
      "end_time_sec": 4.2,
      "action": "rest hands on the desk"
    }
  ]
}
```

The user-provided planning screenshot mentions `atomic_events_Gen-EgoData.jsonl`. That exact file was not present in the accessible searched locations during the latest test, so the metadata currently points to the available qwen3.5-plus GenEgoData annotation file above. If the final `atomic_events_Gen-EgoData.jsonl` becomes available, update only `annotation_path` and, if needed, `clips_key` / `clip_lang_key` to match its schema.

## 11. Notes and Next Steps

The current long event branch uses `instruction_end_hidden + long_event_queries`. This keeps previous-event and next-event prediction conditioned on the full instruction while still producing a multi-token latent prediction.

The external `atomic_anno` metadata still controls whether real previous and next event samples are available. If the annotation file or `source_records.jsonl` is unavailable, the dataloader falls back to missing-neighbor masks.
