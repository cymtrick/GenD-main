# Temporal Adapter Usage Guide

This document explains how to use the Temporal Adapter feature in GenD to capture temporal dynamics and video consistency for deepfake detection.

## Overview

The Temporal Adapter addresses a key limitation of GenD: treating videos as a bag of unrelated images. Deepfakes often exhibit temporal jitters—flickering eyes, unstable textures, or mouths that don't move quite right over time. The Temporal Adapter processes sequences of frame features to capture these inconsistencies.

## Architecture

1. **Frozen Image Encoder**: The feature extractor (CLIP, DINO, etc.) remains frozen and extracts features from individual frames.
2. **Temporal Adapter**: A lightweight Transformer or Mamba block processes sequences of frame features (16 or 32 frames).
3. **Classification Head**: The aggregated temporal features are passed to the final classification head.

## Configuration

Add the following to your config to enable the temporal adapter:

```python
from src.config import Config

config = Config(
    # ... other config options ...
    
    # Enable temporal adapter
    use_temporal_adapter=True,
    temporal_adapter_type="transformer",  # or "mamba"
    temporal_num_frames=16,  # or 32
    temporal_hidden_dim=None,  # None = same as feature_dim
    temporal_num_layers=2,
    temporal_num_heads=8,  # For transformer only
    temporal_dropout=0.1,
    temporal_use_cls_token=True,  # For transformer only
)
```

## Example Usage

### Basic Example

```python
from src.config import Config
from src.model.GenD import GenD

# Create config with temporal adapter enabled
config = Config(
    run_name="gend-temporal",
    backbone="openai/clip-vit-large-patch14",
    use_temporal_adapter=True,
    temporal_adapter_type="transformer",
    temporal_num_frames=16,
    temporal_num_layers=2,
    temporal_num_heads=8,
    # ... other config ...
)

# Initialize model
model = GenD(config, verbose=True)

# The model will automatically:
# 1. Group frames by video in the dataloader
# 2. Process sequences through the temporal adapter
# 3. Classify based on temporal features
```

### Using Mamba Adapter

For the Mamba adapter (state space model), you need to install `mamba-ssm`:

```bash
pip install mamba-ssm
```

Then configure:

```python
config = Config(
    use_temporal_adapter=True,
    temporal_adapter_type="mamba",
    temporal_num_frames=32,
    temporal_num_layers=2,
    # ... other config ...
)
```

## How It Works

### Data Loading

When `use_temporal_adapter=True`, the dataloader automatically:
1. Groups frames by video using the `video_uid` field
2. Creates sequences of `temporal_num_frames` frames per video
3. Pads or truncates sequences as needed
4. Returns batches of shape `(num_videos, num_frames, C, H, W)`

### Forward Pass

1. **Feature Extraction**: All frames in a batch are processed through the frozen encoder
   - Input: `(batch_size, num_frames, C, H, W)`
   - Output: `(batch_size, num_frames, feature_dim)`

2. **Temporal Processing**: Sequences are processed through the temporal adapter
   - Input: `(batch_size, num_frames, feature_dim)`
   - Output: `(batch_size, feature_dim)` (aggregated temporal features)

3. **Classification**: Aggregated features are passed to the head
   - Output: `(batch_size, num_classes)`

## Benefits

1. **Temporal Consistency**: Captures inconsistencies that only appear in motion
2. **Parameter Efficient**: Only the temporal adapter is trained (encoder stays frozen)
3. **Flexible**: Can use Transformer or Mamba architectures
4. **Backward Compatible**: Can be disabled to use original frame-by-frame processing

## Training Tips

1. **Batch Size**: With temporal adapter, effective batch size is reduced (one video = one sample). Consider adjusting `mini_batch_size`.

2. **Learning Rate**: The temporal adapter is a new component, so you may need to adjust the learning rate.

3. **Sequence Length**: Start with 16 frames, then try 32 for better temporal coverage.

4. **Architecture**: Transformer is more standard and easier to debug. Mamba may be more efficient for longer sequences.

## Troubleshooting

### Issue: "video_uid not found"
- The collate function will fall back to using the file path to infer video grouping
- Ensure your dataset returns `video_uid` in the sample dictionary for better grouping

### Issue: Out of memory
- Reduce `temporal_num_frames` (e.g., from 32 to 16)
- Reduce `mini_batch_size`
- Use gradient checkpointing if available

### Issue: Poor performance
- Ensure you have enough frames per video in your dataset
- Try different `temporal_num_layers` (1-4)
- Adjust `temporal_hidden_dim` if needed

## Comparison with Original GenD

| Aspect | Original GenD | GenD + Temporal Adapter |
|--------|---------------|-------------------------|
| Processing | Frame-by-frame | Sequence-based |
| Temporal Info | Averaged at end | Captured during processing |
| Parameters | Head only | Head + Temporal Adapter |
| Use Case | Static artifacts | Motion artifacts |

## References

- The temporal adapter is based on the idea from the user's request to incorporate temporal dynamics
- Transformer implementation uses standard PyTorch `nn.TransformerEncoder`
- Mamba implementation requires the `mamba-ssm` package
