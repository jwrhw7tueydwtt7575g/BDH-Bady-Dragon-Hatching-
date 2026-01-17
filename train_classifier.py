import os
import argparse
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from optuna.trial import TrialState
import bdh
from data_utils import load_train_data, create_data_loaders, create_cv_splits, TextClassificationDataset
from torch.utils.data import DataLoader, Subset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    torch.amp.autocast(device_type=device.type, dtype=ptdtype)
    if "cuda" in device.type
    else nullcontext()
)
scaler = torch.amp.GradScaler(device=device.type, enabled=(dtype == "float16"))
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"Using device: {device} with dtype {dtype}")


def train_epoch(model, train_loader, optimizer, max_grad_norm=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for tokens, labels in train_loader:
        tokens = tokens.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with ctx:
            logits, loss = model(tokens, labels)
        
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        
        # Calculate accuracy
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, val_loader):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for tokens, labels in val_loader:
        tokens = tokens.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with ctx:
            logits, loss = model(tokens, labels)
        
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def train_with_config(
    config: bdh.BDHConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    max_grad_norm: float = 1.0
):
    """Train model with given configuration."""
    model = bdh.BDHClassifier(config, num_classes=2).to(device)
    if torch.cuda.is_available():
        model = torch.compile(model)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(max_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, max_grad_norm)
        val_loss, val_acc = evaluate(model, val_loader)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if patience_counter >= early_stopping_patience:
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_acc


def objective(trial, texts, labels, max_length=512, n_cv_folds=5):
    """Optuna objective function for hyperparameter optimization."""
    # Suggest hyperparameters
    n_layer = trial.suggest_int("n_layer", 2, 8)
    n_embd = trial.suggest_int("n_embd", 128, 512, step=64)
    n_head = trial.suggest_int("n_head", 2, 8)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.3)
    
    # Create config
    config = bdh.BDHConfig(
        n_layer=n_layer,
        n_embd=n_embd,
        dropout=dropout,
        n_head=n_head,
        mlp_internal_dim_multiplier=128,
        vocab_size=256
    )
    
    # Cross-validation
    cv_splits = create_cv_splits(texts, labels, n_splits=n_cv_folds, random_seed=42)
    cv_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        # Create datasets for this fold
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        val_labels = [labels[i] for i in val_idx]
        
        train_dataset = TextClassificationDataset(train_texts, train_labels, max_length)
        val_dataset = TextClassificationDataset(val_texts, val_labels, max_length)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=torch.cuda.is_available(),
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            num_workers=0
        )
        
        # Train and evaluate
        model, val_acc = train_with_config(
            config,
            train_loader,
            val_loader,
            learning_rate,
            weight_decay,
            max_epochs=50,
            early_stopping_patience=10
        )
        
        cv_scores.append(val_acc)
        
        # Report intermediate value for pruning
        trial.report(val_acc, fold)
        if trial.should_prune():
            raise optuna.TrialPruned()
    
    # Return mean CV accuracy
    mean_cv_acc = np.mean(cv_scores)
    return mean_cv_acc


def main():
    parser = argparse.ArgumentParser(description="Train BDH classifier with Optuna HPO")
    parser.add_argument("--train_csv", type=str, default="train.csv", help="Path to train.csv")
    parser.add_argument("--n_trials", type=int, default=30, help="Number of Optuna trials")
    parser.add_argument("--n_cv_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--max_length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory for models")
    parser.add_argument("--study_name", type=str, default="bdh_classifier", help="Optuna study name")
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("Loading training data...")
    texts, labels = load_train_data(args.train_csv, max_length=args.max_length)
    print(f"Loaded {len(texts)} samples")
    print(f"Label distribution: {np.bincount(labels)}")
    
    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        study_name=args.study_name,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )
    
    print(f"Starting hyperparameter optimization with {args.n_trials} trials...")
    study.optimize(
        lambda trial: objective(trial, texts, labels, args.max_length, args.n_cv_folds),
        n_trials=args.n_trials,
        show_progress_bar=True
    )
    
    # Print best results
    print("\n" + "="*50)
    print("Hyperparameter Optimization Complete")
    print("="*50)
    print(f"Best trial:")
    trial = study.best_trial
    print(f"  Value (CV Accuracy): {trial.value:.4f}")
    print(f"  Params:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
    
    # Train final model on full training set with best hyperparameters
    print("\nTraining final model on full training set...")
    best_config = bdh.BDHConfig(
        n_layer=trial.params["n_layer"],
        n_embd=trial.params["n_embd"],
        dropout=trial.params["dropout"],
        n_head=trial.params["n_head"],
        mlp_internal_dim_multiplier=128,
        vocab_size=256
    )
    
    train_loader, val_loader = create_data_loaders(
        texts,
        labels,
        batch_size=trial.params["batch_size"],
        max_length=args.max_length,
        val_split=0.2,
        random_seed=42
    )
    
    final_model, final_val_acc = train_with_config(
        best_config,
        train_loader,
        val_loader,
        trial.params["learning_rate"],
        trial.params["weight_decay"],
        max_epochs=100,
        early_stopping_patience=15
    )
    
    print(f"Final validation accuracy: {final_val_acc:.4f}")
    
    # Save best model
    model_path = os.path.join(args.output_dir, "best_model.pt")
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'config': best_config,
        'hyperparams': trial.params,
        'val_accuracy': final_val_acc
    }, model_path)
    print(f"Saved best model to {model_path}")
    
    # Save study results
    study_path = os.path.join(args.output_dir, "optuna_study.pkl")
    import pickle
    with open(study_path, 'wb') as f:
        pickle.dump(study, f)
    print(f"Saved Optuna study to {study_path}")


if __name__ == "__main__":
    main()

