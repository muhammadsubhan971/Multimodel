"""
Training module for Multimodal Sequential Story Reasoning.
Includes loss functions, training loop, evaluation, and experiment management.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter

import os
import json
import time
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import numpy as np
from pathlib import Path

from model import MultimodalStoryteller, BaselineMultimodalStoryteller
from dataset import StoryDataset


class MultimodalLoss(nn.Module):
    """
    Combined loss function for multimodal story reasoning.
    
    Components:
    1. Image reconstruction loss (MSE)
    2. Text generation loss (CrossEntropy)
    3. Contrastive loss (InfoNCE) - for modality alignment
    4. GAN loss (optional) - for image feature refinement
    """
    
    def __init__(
        self,
        image_weight: float = 1.0,
        text_weight: float = 1.0,
        contrastive_weight: float = 0.5,
        gan_weight: float = 0.1,
        temperature: float = 0.07,
    ):
        super().__init__()
        
        self.image_weight = image_weight
        self.text_weight = text_weight
        self.contrastive_weight = contrastive_weight
        self.gan_weight = gan_weight
        self.temperature = temperature
        
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_image: torch.Tensor,
        target_text: torch.Tensor,
        discriminator: Optional[nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            outputs: Model outputs including predicted features and logits
            target_image: Ground truth image features (from visual encoder)
            target_text: Ground truth text tokens
            discriminator: Optional GAN discriminator
        Returns:
            Dictionary with loss components and total loss
        """
        losses = {}
        
        # 1. Image reconstruction loss - DISABLED for now due to shape issues
        # We'll focus on text generation first
        pred_image = outputs.get('predicted_image_features', None)
        if pred_image is not None:
            # Handle pred_image shape
            if len(pred_image.shape) == 3:
                pred_image = pred_image[:, -1, :]  # (B, 2048)
            
            # Create dummy loss for now
            losses['image_loss'] = pred_image.sum() * 0.0
        else:
            losses['image_loss'] = torch.tensor(0.0, device=pred_image.device if pred_image is not None else 'cpu')
        
        # 2. Text generation loss
        if 'text_logits' in outputs:
            text_logits = outputs['text_logits']
            # Reshape for CE loss: (B * seq_len, vocab_size)
            text_logits_flat = text_logits.view(-1, text_logits.shape[-1])
            target_text_flat = target_text.view(-1)
            losses['text_loss'] = self.ce_loss(text_logits_flat, target_text_flat)
        else:
            losses['text_loss'] = torch.tensor(0.0, device=pred_image.device)
        
        # 3. Contrastive loss for modality alignment
        if 'image_features' in outputs and 'text_features' in outputs:
            # Use last timestep features
            img_feat = outputs['image_features'][:, -1, :]  # (B, emb_dim)
            txt_feat = outputs['text_features'][:, -1, :]  # (B, emb_dim)
            losses['contrastive_loss'] = self._contrastive_loss(img_feat, txt_feat)
        else:
            losses['contrastive_loss'] = torch.tensor(0.0, device=pred_image.device)
        
        # 4. GAN loss (optional)
        if discriminator is not None and 'predicted_image_features' in outputs:
            # Generator loss: fool the discriminator
            pred_features = outputs['predicted_image_features']
            disc_pred = discriminator(pred_features)
            losses['gan_loss'] = F.binary_cross_entropy(
                disc_pred, 
                torch.ones_like(disc_pred)
            )
        else:
            losses['gan_loss'] = torch.tensor(0.0, device=pred_image.device)
        
        # Total loss
        total_loss = (
            self.image_weight * losses['image_loss'] +
            self.text_weight * losses['text_loss'] +
            self.contrastive_weight * losses['contrastive_loss'] +
            self.gan_weight * losses['gan_loss']
        )
        
        losses['total_loss'] = total_loss
        
        return losses
    
    def _contrastive_loss(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """InfoNCE contrastive loss."""
        # Normalize
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Similarity matrix
        similarity = torch.matmul(image_features, text_features.T) / self.temperature
        
        # Labels: diagonal is positive pairs
        batch_size = similarity.shape[0]
        labels = torch.arange(batch_size, device=similarity.device)
        
        # Bidirectional cross-entropy
        loss_i2t = F.cross_entropy(similarity, labels)
        loss_t2i = F.cross_entropy(similarity.T, labels)
        
        return (loss_i2t + loss_t2i) / 2


class Trainer:
    """
    Trainer for multimodal storytelling model.
    Handles training loop, evaluation, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        dataset: StoryDataset,
        output_dir: str = "outputs",
        device: Optional[str] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        image_weight: float = 1.0,
        text_weight: float = 1.0,
        contrastive_weight: float = 0.5,
        gradient_clip: float = 1.0,
        use_amp: bool = True,
        use_gan: bool = False,
    ):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.dataset = dataset
        
        # Loss
        self.criterion = MultimodalLoss(
            image_weight=image_weight,
            text_weight=text_weight,
            contrastive_weight=contrastive_weight
        )
        
        # Optimizer
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        # Gradient scaler for AMP
        self.use_amp = use_amp
        self.scaler = GradScaler() if use_amp else None
        
        # GAN discriminator
        self.discriminator = None
        if use_gan and hasattr(model, 'image_decoder') and model.image_decoder.use_gan:
            self.discriminator = model.image_decoder.discriminator.to(self.device)
            self.disc_optimizer = AdamW(
                self.discriminator.parameters(),
                lr=learning_rate * 0.1,
                weight_decay=weight_decay
            )
        
        # Gradient clipping
        self.gradient_clip = gradient_clip
        
        # Logging
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'text_bleu': [],
            'image_mse': [],
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        if self.discriminator:
            self.discriminator.train()
        
        total_losses = {
            'total': 0.0,
            'image': 0.0,
            'text': 0.0,
            'contrastive': 0.0,
        }
        num_batches = 0
        
        # Progress bar with epoch info
        pbar = tqdm(
            self.train_loader, 
            desc=f"  Train [{epoch + 1}]",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            colour='green'
        )
        
        for batch in pbar:
            # Move to device
            images = batch['input_images'].to(self.device)  # (B, K, C, H, W)
            texts = batch['input_texts'].to(self.device)  # (B, K, seq_len)
            target_image = batch['target_image'].to(self.device)
            target_text = batch['target_text'].to(self.device)
            
            # Debug: print shapes on first batch of first epoch
            if epoch == 0 and num_batches == 0:
                print(f"\nDebug shapes: images={images.shape}, texts={texts.shape}, target_image={target_image.shape}, target_text={target_text.shape}")
            
            # Get sequence lengths
            text_lengths = None
            if 'input_text_lengths' in batch:
                tl = batch['input_text_lengths']
                if isinstance(tl, list):
                    tl = torch.stack(tl)
                text_lengths = tl.to(self.device) if hasattr(tl, 'to') else None
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.use_amp and self.scaler:
                with autocast():
                    outputs = self.model(
                        images, 
                        texts, 
                        text_lengths=text_lengths,
                        target_texts=target_text
                    )
                    
                    losses = self.criterion(
                        outputs, 
                        target_image, 
                        target_text,
                        self.discriminator
                    )
                    
                    # Backward
                    self.scaler.scale(losses['total_loss']).backward()
                    
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.gradient_clip
                    )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            
            else:
                outputs = self.model(
                    images, 
                    texts, 
                    text_lengths=text_lengths,
                    target_texts=target_text
                )
                
                losses = self.criterion(
                    outputs, 
                    target_image, 
                    target_text,
                    self.discriminator
                )
                
                # Backward
                losses['total_loss'].backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.gradient_clip
                )
                
                self.optimizer.step()
            
            # GAN discriminator update
            if self.discriminator:
                self._train_discriminator(outputs['predicted_image_features'].detach(), target_image)
            
            # Accumulate losses
            total_losses['total'] += losses['total_loss'].item()
            total_losses['image'] += losses['image_loss'].item()
            total_losses['text'] += losses['text_loss'].item()
            total_losses['contrastive'] += losses['contrastive_loss'].item()
            num_batches += 1
            
            # Update progress bar EVERY 5 batches with simpler info
            if num_batches % 5 == 0:
                pbar.set_postfix({
                    'loss': f"{losses['total_loss'].item():.2f}",
                    'text': f"{losses['text_loss'].item():.2f}"
                })
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        return avg_losses
    
    def _train_discriminator(
        self, 
        fake_features: torch.Tensor, 
        target_image: torch.Tensor
    ):
        """Train GAN discriminator."""
        if not self.discriminator:
            return
        
        self.discriminator.zero_grad()
        
        # Real features (simplified: use target image flattened)
        real_features = target_image.view(target_image.shape[0], -1)[:, :fake_features.shape[1]]
        
        # Discriminator predictions
        real_pred = self.discriminator(real_features)
        fake_pred = self.discriminator(fake_features)
        
        # Discriminator loss
        real_loss = F.binary_cross_entropy(real_pred, torch.ones_like(real_pred))
        fake_loss = F.binary_cross_entropy(fake_pred, torch.zeros_like(fake_pred))
        disc_loss = (real_loss + fake_loss) / 2
        
        disc_loss.backward()
        self.disc_optimizer.step()
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_losses = {
            'total': 0.0,
            'image': 0.0,
            'text': 0.0,
            'contrastive': 0.0,
        }
        num_batches = 0
        
        all_pred_texts = []
        all_target_texts = []
        all_pred_images = []
        all_target_images = []
        
        # Progress bar with epoch info
        pbar = tqdm(
            self.val_loader, 
            desc=f"  Val   [{epoch + 1}]",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            colour='blue'
        )
        
        for batch in pbar:
            # Move to device
            images = batch['input_images'].to(self.device)
            texts = batch['input_texts'].to(self.device)
            target_image = batch['target_image'].to(self.device)
            target_text = batch['target_text'].to(self.device)
            
            text_lengths = None
            if 'input_text_lengths' in batch:
                tl = batch['input_text_lengths']
                if isinstance(tl, list):
                    tl = torch.stack(tl)
                text_lengths = tl.to(self.device) if hasattr(tl, 'to') else None
            
            # Forward pass
            outputs = self.model(
                images, 
                texts, 
                text_lengths=text_lengths,
                target_texts=target_text
            )
            
            losses = self.criterion(outputs, target_image, target_text)
            
            # Accumulate losses
            total_losses['total'] += losses['total_loss'].item()
            total_losses['image'] += losses['image_loss'].item()
            total_losses['text'] += losses['text_loss'].item()
            total_losses['contrastive'] += losses['contrastive_loss'].item()
            num_batches += 1
            
            # Collect predictions for metrics
            if 'text_logits' in outputs:
                pred_tokens = outputs['text_logits'].argmax(dim=-1)
                all_pred_texts.extend(pred_tokens.cpu().tolist())
                all_target_texts.extend(target_text.cpu().tolist())
            
            all_pred_images.append(outputs['predicted_image_features'].cpu())
            all_target_images.append(target_image.cpu())
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        # Compute metrics
        metrics = self._compute_metrics(
            all_pred_texts, 
            all_target_texts,
            torch.cat(all_pred_images),
            torch.cat(all_target_images)
        )
        
        return {**avg_losses, **metrics}
    
    def _compute_metrics(
        self,
        pred_texts: List[List[int]],
        target_texts: List[List[int]],
        pred_images: torch.Tensor,
        target_images: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        metrics = {}
        
        # Image MSE - handle shape mismatch
        # pred_images: (B, 2048) - predicted features
        # target_images: (B, C, H, W) or (B, K, C, H, W) - raw images
        try:
            if len(target_images.shape) == 4:  # (B, C, H, W)
                # Flatten target images to match feature dim
                target_flat = target_images.view(target_images.shape[0], -1)
                # Match dimensions
                min_dim = min(pred_images.shape[1], target_flat.shape[1])
                metrics['image_mse'] = F.mse_loss(
                    pred_images[:, :min_dim], 
                    target_flat[:, :min_dim]
                ).item()
            elif len(target_images.shape) == 5:  # (B, K, C, H, W)
                target_flat = target_images.view(target_images.shape[0], -1)
                min_dim = min(pred_images.shape[1], target_flat.shape[1])
                metrics['image_mse'] = F.mse_loss(
                    pred_images[:, :min_dim], 
                    target_flat[:, :min_dim]
                ).item()
            else:
                metrics['image_mse'] = 0.0
        except Exception as e:
            print(f"Warning: Could not compute image MSE: {e}")
            metrics['image_mse'] = 0.0
        
        # Text BLEU (simplified)
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            
            bleu_scores = []
            for pred, target in zip(pred_texts, target_texts):
                # Remove padding and special tokens
                pred = [t for t in pred if t > 3]
                target = [t for t in target if t > 3]
                
                if len(pred) > 0 and len(target) > 0:
                    # Convert to words
                    pred_words = [self.dataset.idx2word.get(t, '<unk>') for t in pred]
                    target_words = [[self.dataset.idx2word.get(t, '<unk>') for t in target]]
                    
                    try:
                        score = sentence_bleu(
                            target_words, 
                            pred_words,
                            smoothing_function=SmoothingFunction().method1
                        )
                        bleu_scores.append(score)
                    except:
                        pass
            
            metrics['text_bleu'] = np.mean(bleu_scores) if bleu_scores else 0.0
        except Exception as e:
            metrics['text_bleu'] = 0.0
        
        return metrics
    
    def train(
        self,
        num_epochs: int = 50,
        save_every: int = 5,
        early_stopping_patience: int = 10,
    ):
        """Full training loop."""
        print(f"\n{'='*60}")
        print("TRAINING STARTING")
        print(f"{'='*60}")
        print(f"Training on device: {self.device}")
        print(f"Total epochs: {num_epochs}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Learning rate: {self.optimizer.param_groups[0]['lr']:.6f}")
        
        # Estimate training time
        if self.device.type == 'cpu':
            est_time_per_epoch = len(self.train_loader) * 2  # Rough estimate: 2 sec/batch on CPU
            est_total_minutes = est_time_per_epoch / 60
            print(f"\n[NOTE] Training on CPU.")
            print(f"       Estimated time per epoch: ~{est_total_minutes:.1f} minutes")
            if est_total_minutes > 45:
                print(f"\n[INFO] For faster training, reduce batch_size or use --subset option")
        else:
            est_time_per_epoch = len(self.train_loader) * 0.5  # Rough estimate: 0.5 sec/batch on GPU
            print(f"\n       Estimated time per epoch: ~{est_time_per_epoch/60:.1f} minutes")
        
        print(f"{'='*60}\n")
        
        patience_counter = 0
        
        for epoch in range(self.current_epoch, num_epochs):
            start_time = time.time()
            
            # Clear progress bar for clean output
            print(f"\n{'-'*60}")
            print(f"EPOCH {epoch + 1}/{num_epochs}")
            print(f"{'-'*60}")
            print(f"Training {len(self.train_loader)} batches...")
            
            # Train
            train_losses = self.train_epoch(epoch)
            
            # Validate
            print(f"Validating {len(self.val_loader)} batches...")
            val_results = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step(val_results['total'])
            
            # Log to tensorboard
            for key, value in train_losses.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)
            for key, value in val_results.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)
            
            # Update history
            self.history['train_loss'].append(train_losses['total'])
            self.history['val_loss'].append(val_results['total'])
            self.history['text_bleu'].append(val_results.get('text_bleu', 0.0))
            self.history['image_mse'].append(val_results.get('image_mse', 0.0))
            
            # Print summary
            epoch_time = time.time() - start_time
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{num_epochs} COMPLETE ({epoch_time:.1f}s)")
            print(f"{'='*60}")
            print(f"  Train Loss: {train_losses['total']:.4f}")
            print(f"    - Image:  {train_losses['image']:.4f}")
            print(f"    - Text:   {train_losses['text']:.4f}")
            print(f"    - Contrastive: {train_losses['contrastive']:.4f}")
            print(f"  Val Loss:   {val_results['total']:.4f}")
            print(f"    - Image:  {val_results.get('image_mse', 0.0):.4f}")
            print(f"    - Text BLEU: {val_results.get('text_bleu', 0.0):.4f}")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Best Val Loss: {self.best_val_loss:.4f}")
            print(f"  Patience: {patience_counter}/{early_stopping_patience}")
            print(f"{'='*60}")
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                print(f"\n[CHECKPOINT] Saving at epoch {epoch + 1}...")
                self._save_checkpoint(epoch, val_results)
            
            # Early stopping
            if val_results['total'] < self.best_val_loss:
                self.best_val_loss = val_results['total']
                patience_counter = 0
                # Save best model
                print(f"\n[BEST MODEL] New best! Val loss: {self.best_val_loss:.4f}")
                self._save_checkpoint(epoch, val_results, is_best=True)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"\n{'='*60}")
                    print(f"[EARLY STOPPING] at epoch {epoch + 1}")
                    print(f"{'='*60}")
                    break
        
        # Save final checkpoint
        print(f"\n[CHECKPOINT] Saving final checkpoint...")
        self._save_checkpoint(epoch, val_results, is_final=True)
        
        # Save history
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        self.writer.close()
        print(f"\n{'='*60}")
        print(f"[COMPLETE] TRAINING FINISHED!")
        print(f"{'='*60}")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Total epochs trained: {epoch + 1}")
        print(f"Checkpoints saved to: {self.output_dir}")
        print(f"{'='*60}\n")
    
    def _save_checkpoint(
        self, 
        epoch: int, 
        metrics: Dict, 
        is_best: bool = False,
        is_final: bool = False,
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.history,
        }
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        if is_final:
            filename = self.output_dir / 'final_checkpoint.pth'
        elif is_best:
            filename = self.output_dir / 'best_checkpoint.pth'
        else:
            filename = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
        
        torch.save(checkpoint, filename)
        print(f"Saved checkpoint: {filename}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'scaler_state_dict' in checkpoint and self.scaler:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch'] + 1
        self.history = checkpoint.get('history', self.history)
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")


def run_experiment(
    metadata_path: str,
    output_dir: str,
    sequence_length: int = 5,
    batch_size: int = 4,
    num_epochs: int = 30,
    learning_rate: float = 1e-4,
    fusion_type: str = 'cross_attention',
    use_contrastive: bool = True,
    use_gan: bool = False,
    subset_ratio: float = 0.15,  # Default: 15% of dataset for ~42 min/epoch
):
    """
    Run a complete training experiment.
    """
    from dataset import get_dataloaders
    from model import MultimodalStoryteller
    
    print(f"Starting experiment with fusion_type={fusion_type}")
    print(f"Output directory: {output_dir}")
    
    # Load data
    train_loader, val_loader, dataset_wrapper = get_dataloaders(
        metadata_path=metadata_path,
        sequence_length=sequence_length,
        batch_size=batch_size,
        train_ratio=0.8,
        num_workers=0,
        subset_ratio=subset_ratio,
    )
    
    # Get the actual dataset (handle Subset wrapper)
    if hasattr(dataset_wrapper, 'dataset'):
        # It's a Subset wrapper, get the underlying dataset
        dataset = dataset_wrapper.dataset
    else:
        # It's the actual dataset
        dataset = dataset_wrapper
    
    # Create model
    model = MultimodalStoryteller(
        vocab_size=dataset.vocab_size,
        image_embedding_dim=512,
        text_embedding_dim=512,
        hidden_dim=512,
        num_heads=8,
        dropout=0.3,
        fusion_type=fusion_type,
        use_gan=use_gan,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        dataset=dataset,  # Use underlying dataset for vocab access
        output_dir=output_dir,
        learning_rate=learning_rate,
        contrastive_weight=0.5 if use_contrastive else 0.0,
        use_gan=use_gan,
    )
    
    # Train
    trainer.train(
        num_epochs=num_epochs,
        save_every=5,
        early_stopping_patience=10
    )
    
    return trainer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Multimodal Storytelling Model")
    parser.add_argument("--metadata", type=str, default=r"D:\multimodel\dataset\metadata.jsonl")
    parser.add_argument("--output", type=str, default="outputs/cross_attention")
    parser.add_argument("--sequence_length", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--fusion_type", type=str, default="cross_attention", 
                       choices=["cross_attention", "concat"])
    parser.add_argument("--no_contrastive", action="store_true")
    parser.add_argument("--use_gan", action="store_true")
    parser.add_argument("--subset", type=float, default=0.15, 
                       help="Fraction of dataset to use (0.15 = 15%% for ~42 min/epoch)")
    
    args = parser.parse_args()
    
    # Run experiment
    trainer = run_experiment(
        metadata_path=args.metadata,
        output_dir=args.output,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        fusion_type=args.fusion_type,
        use_contrastive=not args.no_contrastive,
        use_gan=args.use_gan,
        subset_ratio=args.subset,
    )
