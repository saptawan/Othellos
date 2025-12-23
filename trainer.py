# trainer.py
"""
Simplified training script for Othello Glimpse Model.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, List
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import get_config, Config
from modules import create_model


# ============================================================================
# Dataset
# ============================================================================

class OthelloDataset(Dataset):
    """Load Othello positions from JSON."""
    
    def __init__(self, json_path: str, value_scale: float = 64.0):
        self.data = json.loads(Path(json_path).read_text())
        self.value_scale = value_scale
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Parse board (64 chars) + side (1 char)
        problem = item['problem']
        if len(problem) == 65:
            board_str, side_char = problem[:64], problem[64]
        else:
            board_str, side_char = problem, 'X'
        
        # Parse move (64 chars: 'B'=best, 'O'=legal, '-'=illegal)
        move_str = item['move']
        
        # Create board planes
        current = torch.tensor([1.0 if c == 'X' else 0.0 for c in board_str]).view(8, 8)
        opponent = torch.tensor([1.0 if c == 'O' else 0.0 for c in board_str]).view(8, 8)
        side = torch.full((8, 8), 1.0 if side_char == 'X' else 0.0)
        legal = torch.tensor([1.0 if c in 'BO' else 0.0 for c in move_str]).view(8, 8)
        
        # Stack into input
        x = torch.stack([current, opponent, side, legal], dim=0)
        
        # Get target action
        best_idx = move_str.index('B')
        action = torch.tensor(best_idx, dtype=torch.long)
        
        # Get target value (normalized)
        value = torch.tensor(float(item.get('answer', 0.0)) / self.value_scale)
        
        return {'x': x, 'action': action, 'value': value}


def collate_batch(batch):
    """Collate function for dataloader."""
    return {
        'x': torch.stack([b['x'] for b in batch]),
        'action': torch.stack([b['action'] for b in batch]),
        'value': torch.stack([b['value'] for b in batch]),
    }


def split_dataset(dataset, val_split=0.1):
    """Split dataset into train and validation."""
    n = len(dataset)
    n_val = max(1, int(n * val_split))
    indices = list(range(n))
    
    # Simple split without random shuffle to avoid importing random
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    return (torch.utils.data.Subset(dataset, train_indices),
            torch.utils.data.Subset(dataset, val_indices))


# ============================================================================
# Training utilities
# ============================================================================

class CosineScheduler:
    """Simple cosine learning rate schedule with warmup."""
    
    def __init__(self, optimizer, warmup_steps, total_steps, base_lr):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.step_count = 0
    
    def step(self):
        self.step_count += 1
        
        if self.step_count < self.warmup_steps:
            lr = self.base_lr * (self.step_count / self.warmup_steps)
        else:
            progress = (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.base_lr * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']


def compute_loss(outputs, targets, config: Config):
    """Compute policy and value loss."""
    policy_logits = outputs['policy_logits']
    value_pred = outputs['value']
    
    action = targets['action']
    value_target = targets['value']
    
    # Policy loss (cross entropy)
    policy_loss = F.cross_entropy(policy_logits, action)
    
    # Value loss (MSE)
    value_loss = F.mse_loss(value_pred, value_target)
    
    # Total loss
    total_loss = config.policy_weight * policy_loss + config.value_weight * value_loss
    
    return {
        'total': total_loss,
        'policy': policy_loss,
        'value': value_loss
    }


def compute_accuracy(outputs, targets):
    """Compute policy accuracy."""
    pred = outputs['policy_logits'].argmax(dim=-1)
    return (pred == targets['action']).float().mean().item()


# ============================================================================
# Main training loop
# ============================================================================

def train(config: Config, data_path: str, save_dir: str = 'checkpoints'):
    """Main training function."""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print(f"\nLoading data from {data_path}")
    dataset = OthelloDataset(data_path, config.value_scale)
    train_ds, val_ds = split_dataset(dataset, config.validation_split)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0,  # Avoid multiprocessing complexity
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
    )
    
    print(f"Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"Val: {len(val_ds)} samples, {len(val_loader)} batches")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    total_steps = config.num_epochs * len(train_loader)
    scheduler = CosineScheduler(optimizer, config.warmup_steps, total_steps, config.learning_rate)
    
    # Training loop
    print(f"\nStarting training for {config.num_epochs} epochs...")
    global_step = 0
    best_val_loss = float('inf')
    
    for epoch in range(1, config.num_epochs + 1):
        # Training
        model.train()
        train_loss_sum = 0
        train_acc_sum = 0
        train_count = 0
        
        epoch_start = time.time()
        
        for batch in train_loader:
            # Move to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward
            outputs = model(batch['x'])
            losses = compute_loss(outputs, batch, config)
            
            # Backward
            optimizer.zero_grad()
            losses['total'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            
            optimizer.step()
            scheduler.step()
            
            # Track metrics
            train_loss_sum += losses['total'].item() * batch['x'].size(0)
            train_acc_sum += compute_accuracy(outputs, batch) * batch['x'].size(0)
            train_count += batch['x'].size(0)
            
            global_step += 1
            
            # Logging
            if global_step % config.log_every == 0:
                avg_loss = train_loss_sum / train_count
                avg_acc = train_acc_sum / train_count
                lr = scheduler.get_lr()
                print(f"[Epoch {epoch:3d}] [Step {global_step:5d}] "
                      f"Loss: {avg_loss:.4f} Acc: {avg_acc:.3f} LR: {lr:.2e}")
            
            # Evaluation
            if global_step % config.eval_every == 0:
                val_metrics = evaluate(model, val_loader, config, device)
                print(f"[Validation] Loss: {val_metrics['loss']:.4f} "
                      f"Acc: {val_metrics['acc']:.3f}")
                
                # Save best model
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    torch.save(model.state_dict(), save_dir / 'best_model.pt')
                    print("✓ Saved best model")
                
                model.train()
            
            # Save checkpoint
            if global_step % config.save_every == 0:
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': global_step,
                }, save_dir / f'checkpoint_{global_step}.pt')
                print(f"✓ Saved checkpoint at step {global_step}")
        
        # End of epoch
        epoch_time = time.time() - epoch_start
        avg_train_loss = train_loss_sum / train_count
        avg_train_acc = train_acc_sum / train_count
        
        val_metrics = evaluate(model, val_loader, config, device)
        
        print(f"\n[Epoch {epoch} Summary] Time: {epoch_time:.1f}s")
        print(f"  Train - Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.3f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['acc']:.3f}\n")
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), save_dir / 'best_model.pt')
            print("✓ Saved best model")
    
    # Save final model
    torch.save(model.state_dict(), save_dir / 'final_model.pt')
    print(f"\n✓ Training complete! Best val loss: {best_val_loss:.4f}")


def evaluate(model, val_loader, config, device):
    """Evaluate model on validation set."""
    model.eval()
    
    total_loss = 0
    total_acc = 0
    total_count = 0
    
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(batch['x'])
            losses = compute_loss(outputs, batch, config)
            
            total_loss += losses['total'].item() * batch['x'].size(0)
            total_acc += compute_accuracy(outputs, batch) * batch['x'].size(0)
            total_count += batch['x'].size(0)
    
    return {
        'loss': total_loss / total_count,
        'acc': total_acc / total_count
    }


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train Othello Glimpse Model')
    parser.add_argument('data_path', type=str, help='Path to JSON training data')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    
    args = parser.parse_args()
    
    # Load config
    config = get_config()
    
    # Apply overrides
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    
    # Run training
    train(config, args.data_path, args.save_dir)


if __name__ == '__main__':
    main()