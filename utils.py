"""
Utility functions for Multimodal Sequential Story Reasoning.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
import random
from PIL import Image


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable,
        'total_millions': total / 1e6,
        'trainable_millions': trainable / 1e6,
    }


def get_device() -> torch.device:
    """Get best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple MPS")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def save_sample_predictions(
    predictions: List[Dict],
    output_path: str,
    dataset: any,
):
    """Save sample predictions to JSON for qualitative analysis."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    samples = []
    for pred in predictions:
        sample = {
            'story_id': pred.get('story_id', 'unknown'),
            'input_texts': pred.get('input_text_raw', []),
            'generated_text': pred.get('generated_text', ''),
            'target_text': pred.get('target_text', ''),
        }
        samples.append(sample)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(samples)} sample predictions to {output_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    """Load model checkpoint."""
    if device is None:
        device = get_device()
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def extract_image_features(
    image_paths: List[str],
    visual_encoder: torch.nn.Module,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """Extract image features from a list of images."""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    visual_encoder.eval()
    visual_encoder.to(device)
    
    features = []
    
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            
            # Load and transform images
            images = []
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    img = transform(img)
                    images.append(img)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    images.append(torch.zeros(3, 224, 224))
            
            images = torch.stack(images).to(device)
            
            # Extract features
            batch_features = visual_encoder(images)
            features.append(batch_features.cpu())
    
    return torch.cat(features, dim=0)


def compute_similarity_matrix(
    features1: torch.Tensor,
    features2: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute similarity matrix between two sets of features."""
    if normalize:
        features1 = F.normalize(features1, dim=-1)
        features2 = F.normalize(features2, dim=-1)
    
    return torch.matmul(features1, features2.T)


def visualize_attention(
    attention_weights: torch.Tensor,
    labels: Optional[List[str]] = None,
    output_path: Optional[str] = None,
):
    """
    Visualize attention weights.
    Requires matplotlib.
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("matplotlib and seaborn required for visualization")
        return
    
    attention_weights = attention_weights.cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    
    if labels is not None:
        sns.heatmap(attention_weights, 
                   xticklabels=labels,
                   yticklabels=labels,
                   cmap='viridis')
    else:
        sns.heatmap(attention_weights, cmap='viridis')
    
    plt.title('Attention Weights')
    plt.xlabel('Sequence Position')
    plt.ylabel('Sequence Position')
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved attention visualization to {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    output_path: str,
    metrics: Optional[List[str]] = None,
):
    """Plot training history."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for plotting")
        return
    
    if metrics is None:
        metrics = ['train_loss', 'val_loss', 'text_bleu']
    
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4*len(metrics)))
    
    if len(metrics) == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics):
        if metric in history:
            values = history[metric]
            epochs = list(range(len(values)))
            ax.plot(epochs, values, label=metric, marker='o')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_title(metric.replace('_', ' ').title())
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved training history plot to {output_path}")
    
    plt.close()


def generate_text_from_logits(
    logits: torch.Tensor,
    idx2word: Dict[int, str],
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> List[int]:
    """Generate text from logits with optional temperature and top-k sampling."""
    logits = logits / temperature
    
    if top_k is not None:
        # Top-k sampling
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = float('-inf')
    
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, 1)
    
    return next_token.squeeze().tolist()


def mask_pad_tokens(
    tokens: torch.Tensor,
    pad_idx: int = 0,
) -> torch.Tensor:
    """Create mask for padding tokens."""
    return tokens != pad_idx


def create_sequence_mask(
    lengths: torch.Tensor,
    max_length: Optional[int] = None,
) -> torch.Tensor:
    """Create mask from sequence lengths."""
    if max_length is None:
        max_length = lengths.max().item()
    
    batch_size = lengths.shape[0]
    positions = torch.arange(max_length, device=lengths.device).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    
    return mask


def nested_dict_to_device(nested: Dict, device: torch.device) -> Dict:
    """Move nested dictionary of tensors to device."""
    result = {}
    for key, value in nested.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        elif isinstance(value, dict):
            result[key] = nested_dict_to_device(value, device)
        elif isinstance(value, list):
            result[key] = [
                v.to(device) if isinstance(v, torch.Tensor) else v
                for v in value
            ]
        else:
            result[key] = value
    return result


def print_model_summary(model: torch.nn.Module, input_shapes: Dict[str, Tuple]):
    """Print model summary with parameter counts per module."""
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    
    print(f"\n{model.__class__.__name__}")
    print("\nModules:")
    print("-"*60)
    
    total_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf module
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                print(f"  {name}: {params:,} parameters")
                total_params += params
    
    print("-"*60)
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\nInput shapes:")
    for name, shape in input_shapes.items():
        print(f"  {name}: {shape}")
    
    print("="*60)


if __name__ == "__main__":
    # Test utilities
    set_seed(42)
    
    device = get_device()
    print(f"Device: {device}")
    
    # Test parameter counting
    from model import MultimodalStoryteller
    model = MultimodalStoryteller(vocab_size=1000)
    params = count_parameters(model)
    print(f"\nModel parameters: {params}")
