"""
Temporal Adapter for video consistency detection.

This module processes sequences of frame features to capture temporal dynamics
and inconsistencies that appear in motion, not in still frames.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalTransformerAdapter(nn.Module):
    """
    Lightweight Transformer-based temporal adapter for processing video frame sequences.
    
    Takes feature vectors from consecutive frames and processes them to capture
    temporal inconsistencies like flickering eyes, unstable textures, or mouth movements.
    
    Args:
        feature_dim: Dimension of input features from the frozen encoder
        num_frames: Number of frames in the sequence (default: 16 or 32)
        hidden_dim: Hidden dimension for the transformer (default: same as feature_dim)
        num_layers: Number of transformer layers (default: 2)
        num_heads: Number of attention heads (default: 8)
        dropout: Dropout probability (default: 0.1)
        use_cls_token: Whether to use a learnable CLS token for aggregation (default: True)
    """

    def __init__(
        self,
        feature_dim: int,
        num_frames: int = 16,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_cls_token: bool = True,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_frames = num_frames
        self.hidden_dim = hidden_dim if hidden_dim is not None else feature_dim
        self.use_cls_token = use_cls_token

        # Project input features to hidden dimension if needed
        if self.hidden_dim != feature_dim:
            self.input_proj = nn.Linear(feature_dim, self.hidden_dim)
        else:
            self.input_proj = nn.Identity()

        # Learnable CLS token for sequence-level representation
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
            self.pos_embed = nn.Parameter(torch.randn(1, num_frames + 1, self.hidden_dim))
        else:
            self.pos_embed = nn.Parameter(torch.randn(1, num_frames, self.hidden_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=num_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection back to feature dimension
        if self.hidden_dim != feature_dim:
            self.output_proj = nn.Linear(self.hidden_dim, feature_dim)
        else:
            self.output_proj = nn.Identity()

        self.dropout = nn.Dropout(dropout)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Process a sequence of frame features.
        
        Args:
            frame_features: Tensor of shape (batch_size, num_frames, feature_dim)
                          or (batch_size, seq_len, feature_dim) where seq_len <= num_frames
        
        Returns:
            Tensor of shape (batch_size, feature_dim) - aggregated temporal features
        """
        batch_size, seq_len, _ = frame_features.shape

        # Project input features
        x = self.input_proj(frame_features)  # (B, seq_len, hidden_dim)

        # Add CLS token if used
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, hidden_dim)
            x = torch.cat([cls_tokens, x], dim=1)  # (B, seq_len + 1, hidden_dim)
            seq_len_with_cls = seq_len + 1
        else:
            seq_len_with_cls = seq_len

        # Add positional embeddings
        # Handle variable sequence lengths by truncating or padding pos_embed
        if seq_len_with_cls <= self.pos_embed.size(1):
            pos_emb = self.pos_embed[:, :seq_len_with_cls, :]
        else:
            # If sequence is longer than expected, pad pos_embed with zeros
            padding = torch.zeros(
                1, seq_len_with_cls - self.pos_embed.size(1), self.hidden_dim,
                device=self.pos_embed.device, dtype=self.pos_embed.dtype
            )
            pos_emb = torch.cat([self.pos_embed, padding], dim=1)

        x = x + pos_emb
        x = self.dropout(x)

        # Process through transformer
        x = self.transformer(x)  # (B, seq_len_with_cls, hidden_dim)

        # Extract output
        if self.use_cls_token:
            # Use CLS token as the sequence representation
            output = x[:, 0, :]  # (B, hidden_dim)
        else:
            # Use mean pooling over sequence
            output = x.mean(dim=1)  # (B, hidden_dim)

        # Project back to feature dimension
        output = self.output_proj(output)  # (B, feature_dim)

        return output


class TemporalMambaAdapter(nn.Module):
    """
    Mamba-based temporal adapter (state space model) for processing video frame sequences.
    
    Note: This requires the mamba-ssm package. Falls back to Transformer if not available.
    
    Args:
        feature_dim: Dimension of input features from the frozen encoder
        num_frames: Number of frames in the sequence (default: 16 or 32)
        hidden_dim: Hidden dimension for Mamba (default: same as feature_dim)
        num_layers: Number of Mamba layers (default: 2)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        feature_dim: int,
        num_frames: int = 16,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_frames = num_frames
        self.hidden_dim = hidden_dim if hidden_dim is not None else feature_dim

        try:
            from mamba_ssm import Mamba
            self.mamba_available = True
        except ImportError:
            self.mamba_available = False
            raise ImportError(
                "mamba-ssm package is required for TemporalMambaAdapter. "
                "Install it with: pip install mamba-ssm"
            )

        # Project input features to hidden dimension if needed
        if self.hidden_dim != feature_dim:
            self.input_proj = nn.Linear(feature_dim, self.hidden_dim)
        else:
            self.input_proj = nn.Identity()

        # Mamba layers
        self.mamba_layers = nn.ModuleList([
            Mamba(
                d_model=self.hidden_dim,
                d_state=16,  # State dimension
                d_conv=4,   # Convolution dimension
                expand=2,   # Expansion factor
            )
            for _ in range(num_layers)
        ])

        # Layer norms
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim)
            for _ in range(num_layers)
        ])

        # Output projection back to feature dimension
        if self.hidden_dim != feature_dim:
            self.output_proj = nn.Linear(self.hidden_dim, feature_dim)
        else:
            self.output_proj = nn.Identity()

        self.dropout = nn.Dropout(dropout)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        """
        Process a sequence of frame features using Mamba.
        
        Args:
            frame_features: Tensor of shape (batch_size, num_frames, feature_dim)
        
        Returns:
            Tensor of shape (batch_size, feature_dim) - aggregated temporal features
        """
        # Project input features
        x = self.input_proj(frame_features)  # (B, seq_len, hidden_dim)

        # Process through Mamba layers
        for mamba_layer, layer_norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = layer_norm(x)
            x = mamba_layer(x)
            x = self.dropout(x)
            x = x + residual  # Residual connection

        # Use the last frame's output as the sequence representation
        # Alternatively, could use mean pooling
        output = x[:, -1, :]  # (B, hidden_dim)

        # Project back to feature dimension
        output = self.output_proj(output)  # (B, feature_dim)

        return output
