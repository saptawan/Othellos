# visualizer.py
"""
Test and visualize trained Othello Glimpse Model.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from config import get_config
from modules import create_model


# ============================================================================
# Data Processing
# ============================================================================

def parse_board(problem: str):
    """Parse board string into tensor."""
    if len(problem) == 65:
        board_str, side_char = problem[:64], problem[64]
    else:
        board_str, side_char = problem, 'X'
    
    current = torch.tensor([1.0 if c == 'X' else 0.0 for c in board_str]).view(8, 8)
    opponent = torch.tensor([1.0 if c == 'O' else 0.0 for c in board_str]).view(8, 8)
    side = torch.full((8, 8), 1.0 if side_char == 'X' else 0.0)
    
    return current, opponent, side


def parse_move(move: str):
    """Parse move string to get best move and legal mask."""
    best_idx = move.index('B')
    legal = torch.tensor([1.0 if c in 'BO' else 0.0 for c in move]).view(8, 8)
    return best_idx, legal


def idx_to_pos(idx):
    """Convert flat index to (row, col)."""
    return idx // 8, idx % 8


def pos_to_name(row, col):
    """Convert position to chess notation like 'A1'."""
    return f"{chr(65 + col)}{row + 1}"


def normalize_to_board(gx, gy):
    """Convert normalized coords [-1,1] to board coords [0,7]."""
    col = int(round((gx + 1) / 2 * 7))
    row = int(round((gy + 1) / 2 * 7))
    return max(0, min(7, row)), max(0, min(7, col))


# ============================================================================
# Visualization
# ============================================================================

def visualize_game(test_case, prediction, save_path=None):
    """Create visualization of board, moves, and attention."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Test Case - Expected Value: {test_case.get('answer', 'N/A')}", 
                 fontsize=16, fontweight='bold')
    
    # Parse data
    current, opponent, side = parse_board(test_case['problem'])
    best_idx, legal = parse_move(test_case['move'])
    
    # Colors
    colors = {
        'X': '#2E86AB',
        'O': '#E63946', 
        'empty': '#F1FAEE',
        'legal': '#A8DADC',
        'correct': '#06D6A0',
        'predicted': '#F77F00',
    }
    
    # Plot 1: Current board
    ax1 = axes[0]
    ax1.set_title("Current Board", fontsize=14, fontweight='bold')
    plot_board(ax1, current, opponent, legal, colors)
    
    # Plot 2: Moves comparison
    ax2 = axes[1]
    ax2.set_title("Predicted vs Correct", fontsize=14, fontweight='bold')
    plot_board(ax2, current, opponent, legal, colors)
    
    best_row, best_col = idx_to_pos(best_idx)
    pred_idx = prediction['predicted_move']
    pred_row, pred_col = idx_to_pos(pred_idx)
    
    # Mark correct move
    rect = patches.Rectangle((best_col-0.4, best_row-0.4), 0.8, 0.8,
                            linewidth=3, edgecolor=colors['correct'], 
                            facecolor=colors['correct'])
    ax2.add_patch(rect)
    ax2.text(best_col, best_row, '✓', ha='center', va='center', 
            fontsize=20, color='white', fontweight='bold')
    
    # Mark predicted move if different
    if pred_idx != best_idx:
        rect = patches.Rectangle((pred_col-0.4, pred_row-0.4), 0.8, 0.8,
                                linewidth=3, edgecolor=colors['predicted'],
                                facecolor=colors['predicted'])
        ax2.add_patch(rect)
        ax2.text(pred_col, pred_row, '?', ha='center', va='center',
                fontsize=20, color='white', fontweight='bold')
    
    # Plot 3: Attention
    ax3 = axes[2]
    centers_list = prediction.get('centers', [])
    ax3.set_title(f"Attention ({len(centers_list)} steps)", fontsize=14, fontweight='bold')
    plot_board(ax3, current, opponent, legal, colors)
    
    # Draw attention centers
    if centers_list:
        step_colors = plt.cm.Set3(np.linspace(0, 1, len(centers_list)))
        
        for step_idx, centers in enumerate(centers_list):
            color = step_colors[step_idx]
            
            for k_idx in range(centers.size(0)):
                gx, gy = centers[k_idx].tolist()
                row, col = normalize_to_board(gx, gy)
                
                circle = patches.Circle((col, row), 0.3,
                                       linewidth=2, edgecolor=color,
                                       facecolor=color, alpha=0.6)
                ax3.add_patch(circle)
                ax3.text(col, row, f"S{step_idx}", ha='center', va='center',
                        fontsize=8, fontweight='bold')
    
    # Add info text
    is_correct = pred_idx == best_idx
    conf = prediction.get('confidence', 0.0)
    value = prediction.get('value', 0.0)
    
    info = f"Result: {'✓ CORRECT' if is_correct else '✗ INCORRECT'}\n"
    info += f"Confidence: {conf:.4f}\n"
    info += f"Value: {value:.2f}\n"
    info += f"Predicted: {pos_to_name(*idx_to_pos(pred_idx))}\n"
    info += f"Correct: {pos_to_name(best_row, best_col)}"
    
    fig.text(0.02, 0.02, info, fontsize=10, family='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.9),
             verticalalignment='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_board(ax, current, opponent, legal, colors):
    """Helper to plot board state."""
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(-0.5, 7.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Draw cells
    for i in range(8):
        for j in range(8):
            # Determine color
            if current[i, j] > 0.5:
                color = colors['X']
                symbol = 'X'
            elif opponent[i, j] > 0.5:
                color = colors['O']
                symbol = 'O'
            elif legal[i, j] > 0.5:
                color = colors['legal']
                symbol = None
            else:
                color = colors['empty']
                symbol = None
            
            rect = patches.Rectangle((j-0.4, i-0.4), 0.8, 0.8,
                                    linewidth=1, edgecolor='black', 
                                    facecolor=color)
            ax.add_patch(rect)
            
            if symbol:
                ax.text(j, i, symbol, ha='center', va='center',
                       fontsize=16, color='white', fontweight='bold')
    
    # Grid lines
    for i in range(9):
        ax.axhline(i-0.5, color='black', linewidth=0.5)
        ax.axvline(i-0.5, color='black', linewidth=0.5)
    
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels('ABCDEFGH')
    ax.set_yticklabels('12345678')


# ============================================================================
# Testing
# ============================================================================

def test_model(model_path, test_json, num_cases=None, save_dir=None, device='cuda'):
    """Test model on JSON data."""
    
    # Setup device
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    config = get_config()
    model = create_model(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✓ Loaded model from {model_path}")
    
    # Load test data
    with open(test_json) as f:
        test_data = json.load(f)
    
    if num_cases:
        test_data = test_data[:num_cases]
    
    print(f"✓ Testing on {len(test_data)} cases")
    
    # Setup save directory
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
    
    # Test each case
    correct = 0
    total = 0
    
    for i, test_case in enumerate(test_data):
        # Prepare input
        current, opponent, side = parse_board(test_case['problem'])
        best_idx, legal = parse_move(test_case['move'])
        
        x = torch.stack([current, opponent, side, legal], dim=0).unsqueeze(0)
        x = x.to(device)
        
        # Run model
        with torch.no_grad():
            output = model(x)
        
        # Extract predictions
        pred_idx = output['policy_logits'].argmax().item()
        conf = output['policy_probs'].max().item()
        value = output['value'].item()
        confidence_history = [c.item() for c in output.get('confidence_history', [])]
        # Extract attention history
        centers = []
        if 'history' in output:
            for step_centers in output['history']['centers']:
                centers.append(step_centers.squeeze(0).cpu())
        if "conf" in output['history']:
            confidence_history = [c.item() for c in output['history']['conf']]
        prediction = {
            'predicted_move': pred_idx,
            'confidence': conf,
            'value': value,
            'centers': centers
        }
        
        # Check correctness
        is_correct = (pred_idx == best_idx)
        if is_correct:
            correct += 1
        total += 1
        
        # Print summary
        pred_pos = pos_to_name(*idx_to_pos(pred_idx))
        correct_pos = pos_to_name(*idx_to_pos(best_idx))
        symbol = '✓' if is_correct else '✗'
        print(f"{symbol} Case {i+1}: Pred={pred_pos} Correct={correct_pos} "
              f"Conf={conf:.4f} Steps={len(centers)}")
        print(f"    Confidence History: {['{:.4f}'.format(c) for c in confidence_history]}")
        
        # Visualize
        if save_dir:
            save_path = save_dir / f"case_{i+1}.png"
            visualize_game(test_case, prediction, save_path)
        else:
            visualize_game(test_case, prediction)
        
    
    # Print final results
    accuracy = correct / total if total > 0 else 0
    print(f"\n{'='*50}")
    print(f"RESULTS: {correct}/{total} correct ({accuracy:.1%})")
    print(f"{'='*50}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Test Othello Glimpse Model')
    parser.add_argument('model_path', type=str, help='Path to model checkpoint')
    parser.add_argument('test_json', type=str, help='Path to test JSON')
    parser.add_argument('--num_cases', type=int, help='Number of cases to test')
    parser.add_argument('--save_dir', type=str, help='Directory to save visualizations')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    test_model(
        args.model_path,
        args.test_json,
        num_cases=args.num_cases,
        save_dir=args.save_dir,
        device=args.device
    )


if __name__ == '__main__':
    main()