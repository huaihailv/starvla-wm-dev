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

## 2. Input-level Query Embeddings

The fixed query block reserves positions in `input_ids`, but the learnable query content is inserted at the `inputs_embeds` level inside `QwenGR00TDynamic35`.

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

The dataloader fills the query slots with pad-token ids only. It does not register tokenizer special tokens for the query block and does not resize the Qwen3.5 tokenizer or embedding table.

```text
input_ids:
<pad_img> ... <image_1> ... <image_n> <pad_query> ... <pad_query> <pad_inst> ... <instruction>
```

When `learnable_query_tokens: true`, the framework builds normal Qwen token embeddings, replaces the fixed query slice with `self.input_query_embeddings`, computes multimodal RoPE `position_ids` from the original `input_ids`, and forwards Qwen with `inputs_embeds`.

If `learnable_query_tokens: false`, the collator keeps the query slot interface but the framework does not replace the pad-token embeddings. That mode is useful for ablations.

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

Long-range event prediction uses the instruction end hidden state directly:

```text
instruction_end_hidden -> long_event_head -> event frame embedding
```

The same `long_event_head` is used for both:

- previous event prediction
- next event prediction

The targets are the frozen visual embeddings of:

- `rnd_prev_images`
- `rnd_next_images`

The target visual tokens for the specified frame are mean-pooled into one frame embedding before computing the event loss. This branch does not predict `N` event latent tokens.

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
- input-level query embedding insertion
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

Before embedding replacement, the query slots are pad-token ids in `input_ids`. The learnable content is not represented by tokenizer ids.

```text
query_slot_input_ids: [248044, 248044, 248044, 248044, 248044]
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

## 9. Test Input / Output Snapshots

This section keeps the concrete test inputs and representative outputs used to validate the current implementation.

### 9.1 Atomic metadata matching

Input metadata:

```text
info_json: /share/project/hotel/lerobot_video_data_1fps/GenEgoData/meta/info.json
annotation_path: /share/project/lyy/wm_data/atomic_labeling/outputs/atomic_actions_Gen-EgoData-back-1037.jsonl
source_records_path: /share/project/hotel/lerobot_video_data_1fps/GenEgoData/meta/source_records.jsonl
source_record_match_key: relative_path
annotation_match_mode: relative_path_from_video_path
annotation_relative_path_anchor: Domestic_Services_mp4_all
clips_key: atomic_actions
clip_lang_key: action
```

Test operation:

```text
Load all source_records entries.
Normalize each annotation video_path relative to Domestic_Services_mp4_all.
Match source_records[episode_index].relative_path against normalized annotation paths.
Count matched episodes and valid clip lists.
```

Output:

```text
SOURCE_RECORDS 500
ANNOTATION_RECORDS 1037
MATCHED_EPISODES 500
VALID_CLIP_EPISODES 500
UNMATCHED_FIRST3 []
CLIP_COUNT_MIN_MAX 1 18
MATCHED_FIRST3 [
  (0, "Living_Room/Organization/organize_tabletop/104a1f28a8044f60a45673abfe188658/video.mp4"),
  (1, "Living_Room/Organization/organize_tabletop/1489d79350bc4d0480ca6fdcb1157e1b/video.mp4"),
  (2, "Living_Room/Organization/organize_tabletop/1499550fae2642cc811ac66e66db8b87/video.mp4")
]
```

### 9.2 GenEgoData temporal-neighbor sampling

Input dataset:

```text
data_root_dir: /share/project/hotel/lerobot_video_data_1fps
dataset_name: GenEgoData
robot_type: ego_data_gen
video_backend: torchcodec
future_offset: 8
sampled_steps: 24 evenly spaced global LeRobot steps
```

Output summary:

```text
Initialized dataset GenEgoData with EmbodimentTag.EGO_GEN
Initialized atomic annotations for GenEgoData: 500/500 episodes matched.
DATASET_LEN 14819
TRAJ 500
ATOMIC_INDEX 500
SAMPLED_STEPS 24
prev: 17
next: 20
both: 13
none: 0
```

Representative output examples:

```text
EXAMPLE traj=0 step=0 t=0.0 clip=0
current_lang: rest hands on the desk
prev: None
next:
  step: 6
  t: 6.0
  lang: pick up a white pen and place it in the cup
  frames:
    video.primary_image: (1, 1300, 1600, 3)

EXAMPLE traj=22 step=11 t=11.0 clip=1
current_lang: pick up the grey clothes
prev:
  step: 7
  t: 7.0
  lang: lie on the bed
  frames:
    video.primary_image: (1, 1300, 1600, 3)
next:
  step: 18
  t: 18.0
  lang: spread the clothes on the bed
  frames:
    video.primary_image: (1, 1300, 1600, 3)

EXAMPLE traj=44 step=17 t=17.0 clip=2
current_lang: tie the initial knot
prev:
  step: 11
  t: 11.0
  lang: pull the shoelaces apart
next:
  step: 27
  t: 27.0
  lang: tie the bow knot
```

### 9.3 Fixed-layout multi-image collation

Input examples:

```text
processor: /share/project/wangyihao/starVLA/playground/Model/Qwen3.5-4B
image_size: 224x224
batch image counts: [1, 2, 3, 4]
instruction: fold the clothes on the bed
num_query_tokens: 32
learnable_query_tokens: true
image_block_max_tokens: 264
instruction_max_tokens: 192
```

Measured image-block lengths before fixing the max:

```text
(1 image, 66 tokens, input_ids shape (1, 290), positions image_end=65 query_start=66 query_end=97 instruction_end=289)
(2 images, 132 tokens, input_ids shape (1, 356), positions image_end=131 query_start=132 query_end=163 instruction_end=355)
(3 images, 198 tokens, input_ids shape (1, 422), positions image_end=197 query_start=198 query_end=229 instruction_end=421)
(4 images, 264 tokens, input_ids shape (1, 488), positions image_end=263 query_start=264 query_end=295 instruction_end=487)
```

Output with `image_block_max_tokens: 264`:

```text
FIXED_POS {'image_end': 263, 'query_start': 264, 'query_end': 295, 'instruction_end': 487}
FIXED_SHAPE (4, 488)
PREV_POS {'image_end': 263, 'query_start': 264, 'query_end': 295, 'instruction_end': 487}
NEXT_POS {'image_end': 263, 'query_start': 264, 'query_end': 295, 'instruction_end': 487}
ATTN_AT_FIXED_POS [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]]
QUERY_SLOT_INPUT_IDS_HEAD [248044, 248044, 248044, 248044, 248044]
```

### 9.4 Framework event branch smoke test

Input batch:

```text
qwen_inputs: fixed-layout prediction input
qwen_fixed_positions: {'image_end': 65, 'query_start': 66, 'query_end': 97, 'instruction_end': 289}
qwen_future_inputs: target future image processor input
qwen_prev_inputs / qwen_next_inputs: fixed-layout event prediction inputs
qwen_prev_target_inputs / qwen_next_target_inputs: target event image processor inputs
has_rnd_prev: true
has_rnd_next: true
```

Expected event branch shape after deleting event queries:

```text
instruction_hidden: [B, H]
long_event_head(instruction_hidden): [B, H]
target_visual_tokens: [B, T, H]
target_frame_embedding = mean(target_visual_tokens, dim=1): [B, H]
```

Shape check output:

```text
EVENT_EMBED_SHAPES (2, 4) (2, 4) (1, 4) (1, 4)
```

The four shapes correspond to:

```text
event_outputs: [B, H]
event_targets: [B, H]
masked_event_outputs: [valid_B, H]
masked_event_targets: [valid_B, H]
```

The framework output keys remain:

```text
forward_keys [
  'action_loss',
  'next_event_loss',
  'next_nfp_cosine_loss',
  'next_nfp_mse_loss',
  'nfp_cosine_loss_0',
  'nfp_mse_loss_0',
  'prev_event_loss',
  'prev_nfp_cosine_loss',
  'prev_nfp_mse_loss',
  'raw_action_loss',
  'short_future_loss_0'
]
```

Head check after deleting event queries:

```text
short_future_head exists: true
long_event_head exists: true
old nfp_head exists: false
extra event-query parameters exist: false
```

Mask behavior was checked with the same forward path:

```text
both    prev_event_loss=1.020719289779663  next_event_loss=1.022053837776184
no_prev prev_event_loss=0.0                next_event_loss=1.022053837776184
no_next prev_event_loss=1.020719289779663  next_event_loss=0.0
```

## 10. Config Knobs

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
```

Use these fields as follows:

- `num_query_tokens`: number of fixed learnable query tokens used for short future prediction.
- `learnable_query_tokens`: if true, replace the fixed query slot embeddings with `self.input_query_embeddings`; if false, keep the query slot interface but leave pad-token embeddings in place.
- `image_block_max_tokens`: globally fixed image block length. This should be at least `66 * max_input_images` for current 224x224 Qwen3.5 image inputs.
- `instruction_max_tokens`: globally fixed instruction block length. Longer prompts are left-truncated to this budget.
- `short_future_loss_weight`, `prev_event_loss_weight`, `next_event_loss_weight`: loss weights for short future, previous event, and next event supervision.

The current WM config supports up to 4 input images:

```text
1 image  -> 66 image-block tokens
2 images -> 132 image-block tokens
3 images -> 198 image-block tokens
4 images -> 264 image-block tokens
```

If the maximum number of input images changes, update `datasets.vla_data.fixed_layout.image_block_max_tokens` in `examples/WM/train_files/starvla_cotrain_nfp.yaml`. For example, use `198` for 3 images or `396` for 6 images.

## 11. GenEgoData Atomic Metadata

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

## 12. Notes and Next Steps

The current long event branch uses `instruction_end_hidden -> long_event_head` to predict one embedding for the specified previous or next event frame. The target frame's visual tokens are mean-pooled before loss computation.

The external `atomic_anno` metadata still controls whether real previous and next event samples are available. If the annotation file or `source_records.jsonl` is unavailable, the dataloader falls back to missing-neighbor masks.
