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

These positions are fixed within the batch. When `image_block_max_tokens` is configured, the image end position is fixed by configuration. When it is `null`, the collator uses the maximum image block length in the current batch.

## 2. Query Tokens

The fixed query block can use learnable tokenizer special tokens:

```yaml
datasets:
  vla_data:
    fixed_layout:
      enabled: true
      num_query_tokens: 32
      learnable_query_tokens: true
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

## 9. Notes and Next Steps

`image_block_max_tokens` is currently allowed to be `null`, in which case positions are fixed per batch. For fully global fixed positions across all batches, set a concrete value after measuring image block lengths.

The current long event branch uses `instruction_end_hidden + long_event_queries`. This keeps previous-event and next-event prediction conditioned on the full instruction while still producing a multi-token latent prediction.

The external `atomic_anno` metadata still controls whether real previous and next event samples are available. If the annotation file or `source_records.jsonl` is unavailable, the dataloader falls back to missing-neighbor masks.
