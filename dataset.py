"""
Dataset module for Multimodal Sequential Story Reasoning.
Handles loading and preprocessing of image-text sequence pairs.
"""

import json
import re
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence


class StoryDataset(Dataset):
    """
    Dataset for multimodal story reasoning.
    Loads sequences of K image-text pairs and returns the (K+1)th pair as target.
    """

    def __init__(
        self,
        metadata_path: str,
        sequence_length: int = 5,
        image_transform=None,
        max_text_length: int = 512,
        min_sequence_length: int = 6,
        cache_size: int = 1000,
    ):
        """
        Args:
            metadata_path: Path to metadata.jsonl file
            sequence_length: Number of context frames (K) to use as input
            image_transform: torchvision transforms for images
            max_text_length: Maximum text tokens/characters
            min_sequence_length: Minimum frames required in story
            cache_size: Number of images to cache in memory
        """
        self.metadata_path = metadata_path
        self.sequence_length = sequence_length
        self.image_transform = image_transform
        self.max_text_length = max_text_length
        self.min_sequence_length = min_sequence_length

        self.samples = self._load_metadata()
        self.image_cache = {}
        self.cache_size = cache_size

        self.word2idx, self.idx2word, self.vocab_size = self._build_vocabulary()

    def _load_metadata(self) -> List[Dict]:
        """Load and filter metadata."""
        samples = []

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                if data.get('frame_count', 0) >= self.min_sequence_length:
                    samples.append(data)

        print(f"Loaded {len(samples)} valid stories with >= {self.min_sequence_length} frames")
        return samples

    def _build_vocabulary(self, min_freq: int = 2) -> Tuple[Dict, Dict, int]:
        """Build word vocabulary from story texts."""
        word_freq = {}
        special_tokens = ['<pad>', '<unk>', '<sos>', '<eos>']

        for sample in tqdm(self.samples, desc="Building vocabulary"):
            text = sample.get('story', '')
            tokens = self._tokenize_text(text)
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1

        word2idx = {token: idx for idx, token in enumerate(special_tokens)}
        for word, freq in word_freq.items():
            if freq >= min_freq:
                word2idx[word] = len(word2idx)

        idx2word = {idx: word for word, idx in word2idx.items()}
        print(f"Vocabulary size: {len(word2idx)}")
        return word2idx, idx2word, len(word2idx)

    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words."""
        text = re.sub(r'<[^>]+>', '', text)
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens[:self.max_text_length]

    def _load_image(self, image_path: str) -> Optional[torch.Tensor]:
        """Load and transform an image."""
        if image_path in self.image_cache:
            return self.image_cache[image_path]

        try:
            image = Image.open(image_path).convert('RGB')

            if self.image_transform:
                image = self.image_transform(image)
            else:
                default_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
                ])
                image = default_transform(image)

            if len(self.image_cache) < self.cache_size:
                self.image_cache[image_path] = image

            return image

        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None

    def text_to_indices(self, text: str) -> List[int]:
        """Convert text to word indices."""
        tokens = self._tokenize_text(text)
        indices = [self.word2idx.get(token, self.word2idx['<unk>']) for token in tokens]
        return indices

    def indices_to_text(self, indices: List[int]) -> str:
        """Convert word indices back to text."""
        words = [self.idx2word.get(idx, '<unk>') for idx in indices]
        words = [w for w in words if w not in ['<pad>', '<sos>', '<eos>']]
        return ' '.join(words)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        """
        Returns a sample with:
        - input_images: List of K images
        - input_texts: List of K text sequences (as indices)
        - target_image: (K+1)th image
        - target_text: (K+1)th text (as indices)
        - story_id: Story identifier
        """
        sample = self.samples[idx]

        images = sample.get('images', [])
        story_text = sample.get('story', '')

        text_segments = self._split_story_text(story_text, sample.get('frame_count', len(images)))

        max_start = len(images) - self.sequence_length - 1
        if max_start < 0:
            start_idx = 0
            seq_length = min(len(images) - 1, self.sequence_length)
        else:
            start_idx = 0
            seq_length = self.sequence_length

        input_images = []
        input_texts = []

        for i in range(seq_length):
            img_idx = start_idx + i
            if img_idx < len(images):
                img = self._load_image(images[img_idx])
                if img is not None:
                    input_images.append(img)
                else:
                    input_images.append(torch.zeros(3, 224, 224))

            if img_idx < len(text_segments):
                input_texts.append(self.text_to_indices(text_segments[img_idx]))
            else:
                input_texts.append([self.word2idx['<pad>']])

        target_img_idx = start_idx + seq_length
        if target_img_idx < len(images):
            target_image = self._load_image(images[target_img_idx])
            if target_image is None:
                target_image = torch.zeros(3, 224, 224)
        else:
            target_image = torch.zeros(3, 224, 224)

        if target_img_idx < len(text_segments):
            target_text = self.text_to_indices(text_segments[target_img_idx])
        else:
            target_text = [self.word2idx['<pad>']]

        return {
            'input_images': input_images,
            'input_texts': input_texts,
            'target_image': target_image,
            'target_text': target_text,
            'story_id': sample.get('story_id', str(idx)),
            'input_text_raw': text_segments[:seq_length],
            'target_text_raw': text_segments[target_img_idx] if target_img_idx < len(text_segments) else ''
        }

    def _split_story_text(self, story: str, num_segments: int) -> List[str]:
        """Split continuous story text into segments approximating frames."""
        story = re.sub(r'<[^>]+>', '', story)
        sentences = re.split(r'(?<=[.!?])\s+', story)

        if len(sentences) <= num_segments:
            return sentences + [''] * (num_segments + 1 - len(sentences))

        segment_length = len(sentences) // (num_segments + 1)
        segments = []

        for i in range(num_segments + 1):
            start = i * segment_length
            end = len(sentences) if i == num_segments else start + segment_length
            segments.append(' '.join(sentences[start:end]).strip())

        return segments


def collate_fn(batch: List[Dict], pad_value: int = 0) -> Dict:
    """
    Custom collate function to batch samples.
    Pads text sequences and stacks images.
    """
    batch_dict = {
        'input_images': [],
        'input_texts': [],
        'input_text_lengths': [],
        'target_image': [],
        'target_text': [],
        'target_text_lengths': [],
        'story_id': [],
        'input_text_raw': [],
        'target_text_raw': []
    }

    for sample in batch:
        if len(sample['input_images']) > 0:
            batch_dict['input_images'].append(torch.stack(sample['input_images']))

        input_text_tensors = [torch.tensor(t, dtype=torch.long) for t in sample['input_texts']]
        input_text_padded = pad_sequence(input_text_tensors, batch_first=True, padding_value=pad_value)
        batch_dict['input_texts'].append(input_text_padded)
        batch_dict['input_text_lengths'].append(torch.tensor([len(t) for t in sample['input_texts']]))

        batch_dict['target_image'].append(sample['target_image'])

        target_text_tensor = torch.tensor(sample['target_text'], dtype=torch.long)
        batch_dict['target_text'].append(target_text_tensor)
        batch_dict['target_text_lengths'].append(torch.tensor(len(sample['target_text'])))

        batch_dict['story_id'].append(sample['story_id'])
        batch_dict['input_text_raw'].append(sample['input_text_raw'])
        batch_dict['target_text_raw'].append(sample['target_text_raw'])

    batch_dict['input_images'] = torch.stack(batch_dict['input_images'])

    K = max(t.shape[0] for t in batch_dict['input_texts'])
    max_seq_len = max(t.shape[1] for t in batch_dict['input_texts'])

    B = len(batch_dict['input_texts'])
    input_texts_batch = torch.full((B, K, max_seq_len), pad_value, dtype=torch.long)
    for i, t in enumerate(batch_dict['input_texts']):
        input_texts_batch[i, :t.shape[0], :t.shape[1]] = t
    batch_dict['input_texts'] = input_texts_batch

    batch_dict['target_image'] = torch.stack(batch_dict['target_image'])

    batch_dict['target_text'] = pad_sequence(
        batch_dict['target_text'],
        batch_first=True,
        padding_value=pad_value
    )
    batch_dict['target_text_lengths'] = torch.stack(batch_dict['target_text_lengths'])

    return batch_dict


def get_dataloaders(
    metadata_path: str,
    sequence_length: int = 5,
    batch_size: int = 8,
    train_ratio: float = 0.8,
    num_workers: int = 0,
    subset_ratio: float = 1.0,
) -> Tuple[DataLoader, DataLoader, StoryDataset]:
    """
    Create train and validation dataloaders.

    Args:
        subset_ratio: Fraction of dataset to use (0.1 = 10% for fast testing)
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    dataset = StoryDataset(
        metadata_path=metadata_path,
        sequence_length=sequence_length,
        image_transform=val_transform,
        cache_size=500
    )

    if subset_ratio < 1.0:
        subset_size = int(len(dataset) * subset_ratio)
        dataset = torch.utils.data.Subset(dataset, range(subset_size))
        print(f"Using subset: {subset_size}/{int(len(dataset)/subset_ratio)} samples ({subset_ratio*100:.0f}%)")

    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataset.dataset.image_transform = train_transform
    val_dataset.dataset.image_transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_loader, val_loader, dataset


if __name__ == "__main__":
    metadata_path = r"D:\multimodel\dataset\metadata.jsonl"

    train_loader, val_loader, dataset = get_dataloaders(
        metadata_path=metadata_path,
        sequence_length=3,
        batch_size=2
    )

    print(f"\nDataset size: {len(dataset)}")
    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    batch = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"  Input images: {batch['input_images'].shape}")
    print(f"  Input texts: {batch['input_texts'].shape}")
    print(f"  Target image: {batch['target_image'].shape}")
    print(f"  Target text: {batch['target_text'].shape}")
