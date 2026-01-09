"""
Collate functions for temporal video processing.
"""

import torch
from typing import Dict, List, Any
from collections import defaultdict


def collate_temporal_sequences(
    batch: List[Dict[str, Any]],
    num_frames: int = 16,
    video_uid_key: str = "video_uid",
) -> Dict[str, Any]:
    """
    Collate function that groups frames by video and creates sequences.
    
    Args:
        batch: List of samples, each containing 'image', 'label', 'video_uid', etc.
        num_frames: Number of frames to include in each sequence
        video_uid_key: Key in sample dict that identifies the video
    
    Returns:
        Dictionary with:
        - 'images': Tensor of shape (num_videos, num_frames, C, H, W) or (num_videos, actual_frames, C, H, W)
        - 'labels': Tensor of shape (num_videos,)
        - 'video_uids': List of video UIDs
        - 'frame_counts': List of actual frame counts per video
    """
    # Group samples by video
    video_to_samples = defaultdict(list)
    for sample in batch:
        video_uid = sample.get(video_uid_key)
        # Fallback: use path to infer video if video_uid not available
        if video_uid is None:
            path = sample.get("path", "")
            # Extract video path (everything before the last frame name)
            if "/" in path:
                video_uid = path.rsplit("/", 1)[0]
            else:
                video_uid = "unknown"
        video_to_samples[video_uid].append(sample)
    
    # Sort frames within each video by frame index if available
    for video_uid, samples in video_to_samples.items():
        # Try to sort by frame number if available
        if "frame" in samples[0]:
            try:
                samples.sort(key=lambda x: int(x["frame"].split(".")[0]) if isinstance(x["frame"], str) else x["frame"])
            except (ValueError, KeyError):
                pass  # Keep original order if sorting fails
    
    # Build sequences
    sequences = []
    labels = []
    video_uids = []
    frame_counts = []
    
    for video_uid, samples in video_to_samples.items():
        if len(samples) == 0:
            continue
        
        # Get images for this video
        video_images = [sample["image"] for sample in samples]
        
        # Pad or truncate to num_frames
        if len(video_images) < num_frames:
            # Pad with last frame
            last_frame = video_images[-1] if video_images else None
            if last_frame is not None:
                padding = [last_frame] * (num_frames - len(video_images))
                video_images = video_images + padding
        elif len(video_images) > num_frames:
            # Uniformly sample num_frames
            indices = torch.linspace(0, len(video_images) - 1, num_frames).long()
            video_images = [video_images[i] for i in indices]
        
        # Stack images: (num_frames, C, H, W)
        video_tensor = torch.stack(video_images)  # (num_frames, C, H, W)
        
        sequences.append(video_tensor)
        labels.append(samples[0]["label"])  # All frames in a video have the same label
        video_uids.append(video_uid)
        frame_counts.append(min(len(samples), num_frames))
    
    if len(sequences) == 0:
        # Fallback: return empty batch
        return {
            "images": torch.empty(0, num_frames, 3, 224, 224),
            "labels": torch.empty(0, dtype=torch.long),
            "video_uids": [],
            "frame_counts": [],
        }
    
    # Stack all sequences: (num_videos, num_frames, C, H, W)
    images = torch.stack(sequences)
    labels = torch.tensor(labels, dtype=torch.long)
    
    return {
        "images": images,
        "labels": labels,
        "video_uids": video_uids,
        "frame_counts": frame_counts,
        "idx": torch.tensor([s.get("idx", 0) for s in batch[:len(video_uids)]]),
    }
