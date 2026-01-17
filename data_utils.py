import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from typing import Tuple, Optional


class TextClassificationDataset(Dataset):
    """Dataset for text classification with byte-level tokenization."""
    
    def __init__(self, texts: list, labels: Optional[list] = None, max_length: int = 512):
        """
        Args:
            texts: List of text strings
            labels: Optional list of integer labels (0 or 1)
            max_length: Maximum sequence length (truncate/pad to this)
        """
        self.texts = texts
        self.labels = labels
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Byte-level tokenization: convert string to bytes, then to integers
        text_bytes = text.encode('utf-8')
        tokens = list(text_bytes[:self.max_length])  # Truncate if too long
        
        # Pad to max_length
        if len(tokens) < self.max_length:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        
        # Convert to tensor
        tokens = torch.tensor(tokens, dtype=torch.long)
        
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return tokens, label
        else:
            return tokens


def load_train_data(csv_path: str, max_length: int = 512) -> Tuple[list, list]:
    """Load and preprocess training data from CSV.
    
    Args:
        csv_path: Path to train.csv
        max_length: Maximum sequence length
    
    Returns:
        texts: List of combined text strings (caption + content)
        labels: List of integer labels (0=consistent, 1=contradict)
    """
    df = pd.read_csv(csv_path)
    
    # Combine caption and content fields
    texts = []
    for _, row in df.iterrows():
        caption = str(row.get('caption', '')) if pd.notna(row.get('caption')) else ''
        content = str(row.get('content', '')) if pd.notna(row.get('content')) else ''
        combined = f"{caption} {content}".strip()
        if not combined:
            combined = " "  # At least one space to avoid empty text
        texts.append(combined)
    
    # Convert labels to integers
    label_map = {'consistent': 0, 'contradict': 1}
    labels = [label_map[label] for label in df['label'].values]
    
    return texts, labels


def load_test_data(csv_path: str, max_length: int = 512) -> Tuple[list, list]:
    """Load test data from CSV (no labels).
    
    Args:
        csv_path: Path to test.csv
        max_length: Maximum sequence length
    
    Returns:
        texts: List of combined text strings
        ids: List of sample IDs
    """
    df = pd.read_csv(csv_path)
    
    texts = []
    for _, row in df.iterrows():
        caption = str(row.get('caption', '')) if pd.notna(row.get('caption')) else ''
        content = str(row.get('content', '')) if pd.notna(row.get('content')) else ''
        combined = f"{caption} {content}".strip()
        if not combined:
            combined = " "
        texts.append(combined)
    
    ids = df['id'].values.tolist()
    
    return texts, ids


def create_data_loaders(
    texts: list,
    labels: list,
    batch_size: int = 32,
    max_length: int = 512,
    val_split: float = 0.2,
    random_seed: int = 42,
    stratify: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation data loaders with stratified split.
    
    Args:
        texts: List of text strings
        labels: List of integer labels
        batch_size: Batch size for data loaders
        max_length: Maximum sequence length
        val_split: Fraction of data for validation
        random_seed: Random seed for reproducibility
        stratify: Whether to use stratified splitting
    
    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
    """
    # Stratified train/val split
    if stratify:
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels,
            test_size=val_split,
            random_state=random_seed,
            stratify=labels
        )
    else:
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels,
            test_size=val_split,
            random_state=random_seed
        )
    
    train_dataset = TextClassificationDataset(train_texts, train_labels, max_length)
    val_dataset = TextClassificationDataset(val_texts, val_labels, max_length)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=0
    )
    
    return train_loader, val_loader


def create_cv_splits(
    texts: list,
    labels: list,
    n_splits: int = 5,
    random_seed: int = 42
) -> list:
    """Create cross-validation splits.
    
    Args:
        texts: List of text strings
        labels: List of integer labels
        n_splits: Number of CV folds
        random_seed: Random seed
    
    Returns:
        List of (train_indices, val_indices) tuples
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    splits = []
    for train_idx, val_idx in skf.split(texts, labels):
        splits.append((train_idx, val_idx))
    return splits

