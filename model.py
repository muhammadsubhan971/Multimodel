"""
Model architecture for Multimodal Sequential Story Reasoning.
Includes CNN visual encoder, LSTM text encoder, cross-modal attention fusion,
sequence modeling, and dual decoders.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Tuple, Optional
import math


class CNNVisualEncoder(nn.Module):
    """
    CNN Visual Encoder using pretrained ResNet backbone.
    Extracts image feature embeddings with optional fine-tuning.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        embedding_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        # Load pretrained ResNet-50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Remove final classification layers
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # Conv + GlobalPool -> (B, 2048, 1, 1)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Projection layers
        self.projector = nn.Sequential(
            nn.Flatten(),  # (B, 2048)
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        
        self.embedding_dim = embedding_dim
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W) or (B, K, C, H, W)
        Returns:
            features: (B, embedding_dim) or (B, K, embedding_dim)
        """
        # Handle sequence input
        original_shape = images.shape
        if len(original_shape) == 5:  # (B, K, C, H, W)
            B, K, C, H, W = original_shape
            images = images.view(B * K, C, H, W)
        
        # Extract features
        features = self.backbone(images)  # (B*K, 2048, 1, 1)
        features = self.projector(features)  # (B*K, embedding_dim)
        
        # Restore sequence shape
        if len(original_shape) == 5:
            features = features.view(B, K, self.embedding_dim)
        
        return features


class LSTMTextEncoder(nn.Module):
    """
    LSTM-based text encoder with embedding layer.
    Supports bidirectional encoding.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 512,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, 
            embedding_dim, 
            padding_idx=padding_idx
        )
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Projection to match embedding dim
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.projector = nn.Linear(lstm_output_dim, embedding_dim)
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
    
    def forward(
        self, 
        text: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            text: (B, seq_len) or (B, K, seq_len)
            lengths: Optional sequence lengths for packing
        Returns:
            features: (B, embedding_dim) or (B, K, embedding_dim)
            hidden: (num_layers * num_directions, B, hidden_dim)
        """
        # Handle sequence input
        original_shape = text.shape
        if len(original_shape) == 3:  # (B, K, seq_len)
            B, K, seq_len = original_shape
            text = text.view(B * K, seq_len)
            # Repeat lengths if needed
            if lengths is not None and len(lengths) == B:
                lengths = lengths.repeat_interleave(K)
        
        # Embed
        embedded = self.embedding(text)  # (B*K, seq_len, embedding_dim)
        embedded = self.dropout(embedded)
        
        # LSTM encoding - skip packing for now to avoid shape issues
        outputs, (hidden, cell) = self.lstm(embedded)
        
        # Get final hidden state
        if self.bidirectional:
            # Concatenate forward and backward from last layer
            # hidden shape: (num_layers * 2, B, hidden_dim)
            hidden_fwd = hidden[-2, :, :]  # Last layer forward
            hidden_bwd = hidden[-1, :, :]  # Last layer backward
            hidden = torch.cat([hidden_fwd, hidden_bwd], dim=-1)  # (B, hidden*2)
        else:
            hidden = hidden[-1, :, :]  # (B, hidden_dim)
        
        # Project to embedding dim
        features = self.projector(hidden)  # (B*K, embedding_dim)
        
        # Restore sequence shape
        if len(original_shape) == 3:
            features = features.view(B, K, self.embedding_dim)
        else:
            # For 2D input (B, seq_len), output should be (B, embedding_dim)
            pass
        
        return features, hidden


class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention Fusion Module.
    
    INNOVATION: Instead of simple concatenation, this module uses
    cross-attention to allow visual and textual modalities to attend
    to each other, capturing richer inter-modal relationships.
    
    Uses multi-head attention where:
    - Query comes from one modality
    - Key and Value come from the other modality
    """
    
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,
        dropout: float = 0.3,
        fusion_type: str = 'cross_attention'  # 'cross_attention' or 'concat' (baseline)
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.fusion_type = fusion_type
        
        if fusion_type == 'cross_attention':
            # Cross-attention: image attends to text
            self.image_to_text_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            
            # Cross-attention: text attends to image
            self.text_to_image_attention = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            
            # Gating mechanism for adaptive fusion
            self.image_gate = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.Sigmoid()
            )
            self.text_gate = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.Sigmoid()
            )
            
            # Final fusion
            self.fusion_layer = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        
        elif fusion_type == 'concat':
            # Baseline: simple concatenation
            self.fusion_layer = nn.Sequential(
                nn.Linear(embedding_dim * 2, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        
        self.layer_norm = nn.LayerNorm(embedding_dim)
    
    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            image_features: (B, K, embedding_dim)
            text_features: (B, K, embedding_dim)
            attention_mask: Optional mask for padding
        Returns:
            fused: (B, K, embedding_dim)
        """
        # Ensure 3D tensors
        if len(image_features.shape) == 2:
            image_features = image_features.unsqueeze(1)  # (B, 1, emb)
        if len(text_features.shape) == 2:
            text_features = text_features.unsqueeze(1)  # (B, 1, emb)
        
        if self.fusion_type == 'cross_attention':
            # Image attends to text
            image_attn, _ = self.image_to_text_attention(
                query=image_features,
                key=text_features,
                value=text_features,
                key_padding_mask=attention_mask
            )
            
            # Text attends to image
            text_attn, _ = self.text_to_image_attention(
                query=text_features,
                key=image_features,
                value=image_features,
                key_padding_mask=attention_mask
            )
            
            # Simple fusion with residual connections
            fused_image = image_features + image_attn
            fused_text = text_features + text_attn
            
            # Final fusion
            fused = torch.cat([fused_image, fused_text], dim=-1)
            fused = self.fusion_layer(fused)
        
        else:
            # Baseline concatenation
            fused = torch.cat([image_features, text_features], dim=-1)
            fused = self.fusion_layer(fused)
        
        # Residual connection
        fused = self.layer_norm(fused + image_features + text_features)
        
        return fused


class SequenceModel(nn.Module):
    """
    Sequence model for temporal narrative dynamics.
    Uses Bidirectional LSTM with attention mechanism.
    """
    
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_attention: bool = True,
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.use_attention = use_attention
        
        if use_attention:
            # Attention mechanism to focus on relevant past elements
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1)
            )
        
        self.dropout = nn.Dropout(dropout)
        
        # Output projection
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.embedding_dim = embedding_dim
    
    def forward(
        self,
        sequence: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            sequence: (B, K, embedding_dim)
            lengths: Optional sequence lengths
        Returns:
            output: (B, embedding_dim) - context vector
            all_hidden: (B, K, hidden_dim*2) - all hidden states for attention
        """
        # LSTM
        outputs, (hidden, cell) = self.lstm(sequence)  # (B, K, hidden*2)
        
        if self.use_attention:
            # Compute attention weights
            attn_scores = self.attention(outputs).squeeze(-1)  # (B, K)
            
            # Mask padding if lengths provided
            if lengths is not None:
                mask = torch.arange(outputs.shape[1], device=outputs.device).unsqueeze(0) >= lengths.unsqueeze(1)
                attn_scores = attn_scores.masked_fill(mask, -1e9)
            
            attn_weights = F.softmax(attn_scores, dim=1)  # (B, K)
            
            # Weighted sum using element-wise multiplication
            context = (outputs * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, hidden*2)
        else:
            # Use last hidden state or mean pooling
            context = outputs[:, -1, :]
        
        # Project
        output = self.projector(self.dropout(context))
        
        return output, outputs


class ImageDecoder(nn.Module):
    """
    Decoder for generating next image features.
    Uses MLP with optional GAN-based refinement.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 2048,  # ResNet feature dim
        hidden_dim: int = 1024,
        dropout: float = 0.3,
        use_gan: bool = False,
    ):
        super().__init__()
        
        self.use_gan = use_gan
        
        # Main decoder
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # GAN discriminator (optional)
        if use_gan:
            self.discriminator = nn.Sequential(
                nn.Linear(output_dim, hidden_dim // 2),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            )
        
        self.output_dim = output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate image features."""
        return self.decoder(x)
    
    def discriminate(self, x: torch.Tensor) -> torch.Tensor:
        """Discriminate real vs generated features."""
        if self.use_gan:
            return self.discriminator(x)
        else:
            raise ValueError("GAN not enabled")


class TextDecoder(nn.Module):
    """
    Decoder for generating next text description.
    Uses LSTM with language modeling head.
    """
    
    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        
        self.lstm = nn.LSTM(
            input_size=input_dim + embedding_dim,  # Context + embedding
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
    
    def forward(
        self,
        context: torch.Tensor,
        target_text: torch.Tensor,
        teacher_forcing: bool = True
    ) -> torch.Tensor:
        """
        Args:
            context: (B, input_dim) - context vector from sequence model
            target_text: (B, seq_len) - target text for teacher forcing
            teacher_forcing: Whether to use teacher forcing
        Returns:
            logits: (B, seq_len, vocab_size)
        """
        batch_size = context.shape[0]
        
        # Handle case where context might be (B, K, dim) instead of (B, dim)
        if len(context.shape) == 3:
            # Take the last timestep or mean pool
            context = context[:, -1, :]  # (B, dim)
        
        seq_len = target_text.shape[1]
        
        # Expand context for each timestep
        context = context.unsqueeze(1).expand(-1, seq_len, -1)  # (B, seq_len, input_dim)
        
        # Initialize hidden state
        hidden = None
        
        # Embed target text
        embedded = self.embedding(target_text)  # (B, seq_len, embedding_dim)
        embedded = self.dropout(embedded)
        
        # Concatenate context and embeddings
        decoder_input = torch.cat([context, embedded], dim=-1)  # (B, seq_len, input_dim+embedding)
        
        # LSTM decoding
        outputs, _ = self.lstm(decoder_input, hidden)  # (B, seq_len, hidden_dim)
        
        # Project to vocabulary
        logits = self.fc(self.dropout(outputs))  # (B, seq_len, vocab_size)
        
        return logits
    
    def generate(
        self,
        context: torch.Tensor,
        max_length: int = 50,
        sos_idx: int = 2,
        eos_idx: int = 3,
        pad_idx: int = 0,
        temperature: float = 1.0,
    ) -> List[int]:
        """
        Autoregressive text generation.
        """
        batch_size = context.shape[0]
        
        # Start token
        current_token = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=context.device)
        
        generated = []
        hidden = None
        
        for _ in range(max_length):
            # Embed
            embedded = self.embedding(current_token)  # (B, 1, embedding_dim)
            embedded = self.dropout(embedded)
            
            # Concatenate with context
            decoder_input = torch.cat([context.unsqueeze(1), embedded], dim=-1)
            
            # LSTM step
            output, hidden = self.lstm(decoder_input, hidden)  # (B, 1, hidden_dim)
            
            # Project
            logits = self.fc(output).squeeze(1)  # (B, vocab_size)
            
            # Sample
            if temperature != 1.0:
                logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)  # (B, 1)
            
            # Check for EOS
            if next_token.item() == eos_idx:
                break
            
            generated.append(next_token.item())
            current_token = next_token
        
        return generated


class MultimodalStoryteller(nn.Module):
    """
    Complete multimodal sequential story reasoning model.
    
    Architecture:
    1. CNN Visual Encoder
    2. LSTM Text Encoder
    3. Cross-Modal Attention Fusion (Innovation)
    4. Sequence Model (BiLSTM + Attention)
    5. Dual Decoders (Image + Text)
    """
    
    def __init__(
        self,
        vocab_size: int,
        image_embedding_dim: int = 512,
        text_embedding_dim: int = 512,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.3,
        fusion_type: str = 'cross_attention',  # 'cross_attention' or 'concat'
        use_gan: bool = False,
        freeze_visual_encoder: bool = False,
    ):
        super().__init__()
        
        # Visual encoder
        self.visual_encoder = CNNVisualEncoder(
            pretrained=True,
            freeze_backbone=freeze_visual_encoder,
            embedding_dim=image_embedding_dim,
            dropout=dropout
        )
        
        # Text encoder
        self.text_encoder = LSTMTextEncoder(
            vocab_size=vocab_size,
            embedding_dim=text_embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            bidirectional=True,
            dropout=dropout
        )
        
        # Cross-modal fusion
        self.fusion = CrossModalAttention(
            embedding_dim=image_embedding_dim,  # Assume image and text have same dim
            num_heads=num_heads,
            dropout=dropout,
            fusion_type=fusion_type
        )
        
        # Sequence model
        self.sequence_model = SequenceModel(
            embedding_dim=image_embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=dropout,
            use_attention=True
        )
        
        # Decoders
        self.image_decoder = ImageDecoder(
            input_dim=image_embedding_dim,
            output_dim=2048,  # ResNet feature dim
            hidden_dim=hidden_dim * 2,
            dropout=dropout,
            use_gan=use_gan
        )
        
        self.text_decoder = TextDecoder(
            input_dim=image_embedding_dim,
            vocab_size=vocab_size,
            embedding_dim=300,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=dropout
        )
        
        # For contrastive loss
        self.image_projection = nn.Sequential(
            nn.Linear(image_embedding_dim, image_embedding_dim),
            nn.ReLU(),
            nn.Linear(image_embedding_dim, image_embedding_dim)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(text_embedding_dim, text_embedding_dim),
            nn.ReLU(),
            nn.Linear(text_embedding_dim, text_embedding_dim)
        )
    
    def encode_multimodal(
        self,
        images: torch.Tensor,
        texts: torch.Tensor,
        text_lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode image-text pairs with cross-modal fusion.
        """
        # Encode images: (B, K, emb_dim)
        image_features = self.visual_encoder(images)
        
        # Encode texts: (B, K, emb_dim)
        text_features, _ = self.text_encoder(texts, text_lengths)
        
        # Cross-modal fusion
        fused = self.fusion(image_features, text_features)
        
        return fused, image_features, text_features
    
    def forward(
        self,
        images: torch.Tensor,
        texts: torch.Tensor,
        text_lengths: Optional[torch.Tensor] = None,
        target_texts: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.
        
        Args:
            images: (B, K, C, H, W)
            texts: (B, K, seq_len)
            text_lengths: (B, K) or (B,)
            target_texts: (B, seq_len) - for text decoder
        Returns:
            Dictionary with predictions
        """
        # Encode and fuse
        fused, image_features, text_features = self.encode_multimodal(
            images, texts, text_lengths
        )
        
        # Sequence modeling
        context, all_hidden = self.sequence_model(fused, text_lengths)
        
        # Decode
        predicted_image_features = self.image_decoder(context)  # (B, 2048)
        
        outputs = {
            'context': context,
            'predicted_image_features': predicted_image_features,
            'fused_features': fused,
            'image_features': image_features,
            'text_features': text_features,
        }
        
        if target_texts is not None:
            # Text decoding with teacher forcing
            text_logits = self.text_decoder(context, target_texts)
            outputs['text_logits'] = text_logits
        
        return outputs
    
    def predict_next(
        self,
        images: torch.Tensor,
        texts: torch.Tensor,
        text_lengths: Optional[torch.Tensor] = None,
        max_text_length: int = 50,
        sos_idx: int = 2,
        eos_idx: int = 3,
    ) -> Dict[str, any]:
        """
        Predict next image and text in sequence.
        """
        self.eval()
        with torch.no_grad():
            # Encode and fuse
            fused, _, _ = self.encode_multimodal(images, texts, text_lengths)
            
            # Sequence modeling
            context, _ = self.sequence_model(fused, text_lengths)
            
            # Predict image features
            predicted_image = self.image_decoder(context)
            
            # Generate text
            predicted_text = self.text_decoder.generate(
                context,
                max_length=max_text_length,
                sos_idx=sos_idx,
                eos_idx=eos_idx
            )
        
        return {
            'predicted_image_features': predicted_image,
            'predicted_text': predicted_text,
            'context': context
        }
    
    def contrastive_loss(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        temperature: float = 0.07
    ) -> torch.Tensor:
        """
        Compute InfoNCE contrastive loss for multimodal alignment.
        """
        # Project to common space
        image_proj = F.normalize(self.image_projection(image_features), dim=-1)
        text_proj = F.normalize(self.text_projection(text_features), dim=-1)
        
        # Similarity matrix
        logits = torch.matmul(image_proj, text_proj.T) / temperature
        
        # Labels: diagonal is positive
        batch_size = logits.shape[0]
        labels = torch.arange(batch_size, device=logits.device)
        
        # Cross entropy loss (bidirectional)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        
        return (loss_i2t + loss_t2i) / 2


class BaselineMultimodalStoryteller(MultimodalStoryteller):
    """
    Baseline model using simple concatenation fusion instead of cross-attention.
    For comparison with the innovative cross-modal attention model.
    """
    
    def __init__(self, vocab_size: int, **kwargs):
        # Override fusion type to use baseline concatenation
        super().__init__(
            vocab_size=vocab_size,
            fusion_type='concat',
            use_gan=False,
            **kwargs
        )


if __name__ == "__main__":
    # Test model
    vocab_size = 10000
    batch_size = 2
    sequence_length = 3
    seq_len = 50
    
    model = MultimodalStoryteller(vocab_size=vocab_size)
    
    # Dummy input
    images = torch.randn(batch_size, sequence_length, 3, 224, 224)
    texts = torch.randint(0, vocab_size, (batch_size, sequence_length, seq_len))
    target_texts = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # Forward pass
    outputs = model(images, texts, target_texts=target_texts)
    
    print("Model output shapes:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    # Test prediction
    pred = model.predict_next(images, texts)
    print(f"\nPredicted text length: {len(pred['predicted_text'])}")
    print(f"Predicted image features: {pred['predicted_image_features'].shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
