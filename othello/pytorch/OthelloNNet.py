import sys
sys.path.append('..')
from utils import *

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Import the OthelloGlimpseModel from modules.py
sys.path.append('../..')
from modules import OthelloGlimpseModel
from config import Config


class OthelloNNet(nn.Module):
    """
    Wrapper around OthelloGlimpseModel to maintain compatibility with the
    existing NNet interface while using the attention-based model from modules.py.
    """

    def __init__(self, game, args):
        """
        Initialize the network using OthelloGlimpseModel.

        Args:
            game: Game object with getBoardSize() and getActionSize() methods
            args: dotdict with training arguments (dropout, num_channels, etc.)
        """
        super(OthelloNNet, self).__init__()

        # Store game parameters and reference
        self.game = game
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.args = args

        # Create Config for OthelloGlimpseModel
        # Map args parameters to Config parameters where applicable
        config = Config()
        if hasattr(args, 'dropout'):
            config.dropout = args.dropout
        if hasattr(args, 'num_channels'):
            # Use num_channels as embed_dim if available
            config.embed_dim = args.num_channels

        # Initialize the OthelloGlimpseModel
        self.model = OthelloGlimpseModel(config)
        self.config = config

    def forward(self, s):
        """
        Forward pass that maintains compatibility with the original interface.

        Args:
            s: Input tensor of shape (batch_size, board_x, board_y)
               Represents the board state for the current player

        Returns:
            pi: Log probabilities of actions, shape (batch_size, action_size)
            v: Value estimate, shape (batch_size, 1)
        """
        # Original input: s is (batch_size, board_x, board_y)
        # OthelloGlimpseModel expects: (batch_size, 4, 8, 8)
        # Channels: [current_player, opponent, side_to_move, legal_moves]

        batch_size = s.size(0)
        device = s.device

        # Ensure input is the right shape
        if s.dim() == 4:
            s = s.squeeze(1)  # Remove channel dimension if present

        # Get actual board size
        actual_h, actual_w = s.size(1), s.size(2)

        # Convert single-channel board to 4-channel format
        # Assuming s contains: 1 for current player, -1 for opponent, 0 for empty
        x = self._convert_board_format(s)

        # Forward through the model
        output = self.model(x)

        # Extract policy probabilities and value
        # Use policy_probs directly (already sums to 1.0)
        policy_probs_8x8 = output['policy_probs']  # (batch_size, 64)
        value = output['value']  # (batch_size,)

        # Extract the relevant action probabilities for the actual board size
        # Note: action_size = actual_h * actual_w + 1 (the +1 is for pass action)
        # The model outputs probabilities that sum to 1.0 over the 64 board positions
        # We need to add a pass action and renormalize

        if actual_h != 8 or actual_w != 8:
            policy_probs = self._extract_valid_actions_probs(policy_probs_8x8, actual_h, actual_w)
        else:
            # For 8x8 board, add pass action
            # Renormalize: scale existing probs and add pass prob so total = 1.0
            pass_prob_value = 0.01  # Small probability for pass
            scale_factor = (1.0 - pass_prob_value)

            policy_probs_scaled = policy_probs_8x8 * scale_factor
            pass_prob = torch.full((batch_size, 1), pass_prob_value, device=device)
            policy_probs = torch.cat([policy_probs_scaled, pass_prob], dim=1)

        # Add small epsilon to avoid exact zeros (which cause issues in MCTS masking)
        # Even though we add epsilon before log, the model's policy_probs can have exact zeros
        # from the PolicyHead's masking, so we ensure minimum probability
        policy_probs = torch.clamp(policy_probs, min=1e-8)

        # Convert probabilities to log probabilities (expected by loss function)
        pi = torch.log(policy_probs)  # Now safe since we clamped to min=1e-8

        # Value should be in range [-1, 1], apply tanh
        v = torch.tanh(value).unsqueeze(1)  # (batch_size, 1)

        return pi, v

    def _extract_valid_actions_probs(self, probs_8x8, actual_h, actual_w):
        """
        Extract action probabilities for the valid board positions from 8x8 output.

        The game uses action_size = n*n + 1, where the extra action is a "pass" move.
        This method extracts the n*n board positions and adds a pass action probability.

        Args:
            probs_8x8: (batch_size, 64) - probabilities for all 64 positions
            actual_h, actual_w: actual board dimensions

        Returns:
            probs: (batch_size, actual_h * actual_w + 1) - probabilities for valid positions + pass
        """
        batch_size = probs_8x8.size(0)
        device = probs_8x8.device

        # Reshape to spatial format
        probs_spatial = probs_8x8.view(batch_size, 8, 8)

        # Calculate padding used in _convert_board_format
        pad_h = (8 - actual_h) // 2
        pad_w = (8 - actual_w) // 2

        # Extract valid region
        valid_probs = probs_spatial[:, pad_h:pad_h+actual_h, pad_w:pad_w+actual_w]

        # Flatten back to action space
        board_probs = valid_probs.reshape(batch_size, actual_h * actual_w)

        # Add pass action probability (small value)
        pass_prob_value = 0.01
        pass_prob = torch.full((batch_size, 1), pass_prob_value, device=device)

        # Scale board probs to ensure sum = 1.0 with pass action
        scale_factor = (1.0 - pass_prob_value)
        board_probs_scaled = board_probs * scale_factor

        # Concatenate board actions with pass action
        return torch.cat([board_probs_scaled, pass_prob], dim=1)

    def _convert_board_format(self, s):
        """
        Convert single-channel board format to 4-channel format expected by OthelloGlimpseModel.

        Args:
            s: (batch_size, board_x, board_y) with values in {-1, 0, 1}
               1 = current player, -1 = opponent, 0 = empty

        Returns:
            x: (batch_size, 4, 8, 8) with channels:
               [current_player, opponent, side_to_move, legal_moves]
               If board is smaller than 8x8, it will be padded with zeros.
        """
        batch_size = s.size(0)
        device = s.device

        # Ensure input is the right shape
        if s.dim() == 4:
            # Already has channel dimension, remove it
            s = s.squeeze(1)  # (batch_size, board_x, board_y)

        # Get actual board size
        actual_h, actual_w = s.size(1), s.size(2)

        # Create 4-channel representation (always 8x8 for the model)
        x = torch.zeros(batch_size, 4, 8, 8, device=device)

        # Calculate padding to center the board
        pad_h = (8 - actual_h) // 2
        pad_w = (8 - actual_w) // 2

        # Channel 0: Current player pieces (where s == 1)
        x[:, 0, pad_h:pad_h+actual_h, pad_w:pad_w+actual_w] = (s == 1).float()

        # Channel 1: Opponent pieces (where s == -1)
        x[:, 1, pad_h:pad_h+actual_h, pad_w:pad_w+actual_w] = (s == -1).float()

        # Channel 2: Side to move (all 1s in the valid board area)
        x[:, 2, pad_h:pad_h+actual_h, pad_w:pad_w+actual_w] = 1.0

        # Channel 3: Legal moves - compute actual legal moves for current player (player 1)
        # This helps the model learn to focus on legal moves and prevents wasted probability
        for b in range(batch_size):
            # Convert tensor board back to numpy for game logic
            board_np = s[b].cpu().numpy()

            # Get valid moves from the game (for player 1, since board is canonical)
            valid_moves = self.game.getValidMoves(board_np, 1)  # Returns array of size action_size

            # Convert valid moves to 8x8 spatial format (excluding pass action)
            # valid_moves has shape (n*n + 1), we need first n*n positions
            n_positions = actual_h * actual_w
            valid_spatial = valid_moves[:n_positions].reshape(actual_h, actual_w)

            # Place in the padded 8x8 tensor
            x[b, 3, pad_h:pad_h+actual_h, pad_w:pad_w+actual_w] = torch.from_numpy(valid_spatial).float()

        return x
