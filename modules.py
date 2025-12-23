# modules.py
"""
Simplified model architecture for glimpse-based attention on Othello.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from config import Config


# ============================================================================
# Helper Functions
# ============================================================================

def normalize_coords_to_grid(gx: torch.Tensor, gy: torch.Tensor, H: int, W: int) -> tuple:
    """Convert normalized [-1,1] coords to grid indices."""
    col = ((gx + 1) / 2 * (W - 1)).round().long().clamp(0, W - 1)
    row = ((gy + 1) / 2 * (H - 1)).round().long().clamp(0, H - 1)
    return row, col


def compute_confidence(probs: torch.Tensor) -> torch.Tensor:
    """Compute confidence from policy probabilities using entropy."""
    eps = 1e-8
    ent = -torch.sum(probs * torch.log(probs + eps), dim=-1)
    ent_max = torch.log(torch.tensor(probs.size(-1), dtype=probs.dtype))
    conf = 1 - (ent / ent_max)  # normalize to [0,1]
    return conf


# ============================================================================
# Model Components
# ============================================================================

class InputProcessor(nn.Module):
    """Convert board to token embeddings."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.embed = nn.Conv2d(4, config.embed_dim, kernel_size=1)  # Per-cell embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 65, config.embed_dim))  # 64 cells + CLS
    
    def forward(self, x):
        """
        Args:
            x: (B, 4, 8, 8) - [current_player, opponent, side_to_move, legal_moves]
        Returns:
            tokens: (B, 65, D) - [CLS, cell_tokens...]
            legal_mask: (B, 64) - legal move mask
        """
        B = x.size(0)
        
        # Extract legal mask from last channel
        legal_mask = x[:, -1].view(B, -1)  # (B, 64)
        
        # Embed board to tokens
        feats = self.embed(x)  # (B, D, 8, 8)
        tokens = rearrange(feats, "b d h w -> b (h w) d")  # (B, 64, D)
        
        # Add CLS token
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, 65, D)
        
        # Add positional embeddings
        tokens = tokens + self.pos_embed
        
        return tokens, legal_mask


class TransformerBlock(nn.Module):
    """Standard transformer block."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.attn = nn.MultiheadAttention(
            config.embed_dim, config.n_heads, 
            dropout=config.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(config.embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim * config.mlp_ratio),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embed_dim * config.mlp_ratio, config.embed_dim),
            nn.Dropout(config.dropout),
        )
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class GlobalEncoder(nn.Module):
    """Stack of transformer blocks."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(config.embed_dim)
    
    def forward(self, tokens):
        x = tokens
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class GlimpseExtractor(nn.Module):
    """Extract and process glimpses from the board."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.K = config.num_glimpses
        self.gh, self.gw = config.glimpse_size
        D = config.embed_dim
        
        
        # Local processing
        self.local_conv = nn.Sequential(
            nn.Conv2d(D, D, 3, padding=1, groups=D),  # Depthwise
            nn.Conv2d(D, D * 2, 1),                    # Pointwise expand
            nn.GELU(),
            nn.Conv2d(D * 2, D, 1),                    # Pointwise project
        )
        self.local_norm = nn.LayerNorm(D)
        
        # Cross attention: global attends to glimpse tokens
        self.to_query = nn.Linear(D, D)
        self.cross_attn = nn.MultiheadAttention(D, config.n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D * 4),
            nn.GELU(),
            nn.Linear(D * 4, D),
        )
    
    def forward(self, global_token, cell_tokens, proposal_probs, query, attended_mask=None):
        """
        Args:
            global_token: (B, D)
            cell_tokens: (B, 64, D)
            proposal_probs: (B, 64)
            attended_mask: (B, 8, 8) - cumulative attention mask (optional)
        Returns:
            updated_global: (B, D)
            centers: (B, K, 2) in normalized coords
            updated_mask: (B, 8, 8) - updated attention mask
        """
        B, _, D = cell_tokens.shape
        device = cell_tokens.device

        if attended_mask is None:
            attended_mask = torch.zeros(B, 8, 8, device=device)
        
        # Select top-K centers
        topk_indices = torch.topk(proposal_probs, k=self.K, dim=-1).indices  # (B, K)
        
        # Convert indices to normalized coordinates [-1, 1]
        row = topk_indices // 8
        col = topk_indices % 8
        gx = (col.float() / 7.0) * 2 - 1
        gy = (row.float() / 7.0) * 2 - 1
        centers = torch.stack([gx, gy], dim=-1)  # (B, K, 2)

        # Update attended mask
        updated_mask = attended_mask.clone()
        for b in range(B):
            for k in range(self.K):
                center_row = row[b, k].item()
                center_col = col[b, k].item()
                
                # Mark glimpse region
                # r_start = max(0, center_row - self.gh // 2)
                # r_end = min(8, center_row + self.gh // 2 + 1)
                # c_start = max(0, center_col - self.gw // 2)
                # c_end = min(8, center_col + self.gw // 2 + 1)
                
                updated_mask[b, center_row, center_col] = 1.0
        
        # Reshape cell tokens to spatial map
        fmap = cell_tokens.transpose(1, 2).view(B, D, 8, 8)  # (B, D, 8, 8)
        
        # Create sampling grids for each glimpse
        # Build grids for bilinear sampling
        grid_base = self._make_grids(centers, self.gh, self.gw)  # (B*K, gh, gw, 2)
        
        # Extract glimpses via grid_sample
        fmap_rep = fmap.unsqueeze(1).repeat(1, self.K, 1, 1, 1).view(B * self.K, D, 8, 8)
        patches = F.grid_sample(fmap_rep, grid_base, align_corners=True)  # (B*K, D, gh, gw)
        
        # Process locally
        patches = self.local_conv(patches)  # (B*K, D, gh, gw)
        local_tokens = rearrange(patches, "bk d h w -> bk (h w) d")
        local_tokens = self.local_norm(local_tokens)  # (B*K, gh*gw, D)
        local_tokens = local_tokens.view(B, self.K * self.gh * self.gw, D)
        
        # Cross attention: global queries glimpse tokens
        query = query.unsqueeze(1)  # (B, 1, D
        out = self.cross_attn(query, local_tokens, local_tokens)[0]  # (B, 1, D)
        
        # Update global
        updated = global_token + out.squeeze(1)
        updated = updated + self.ffn(updated)
        
        return updated, centers, updated_mask
    
    def _make_grids(self, centers, gh, gw):
        """Create sampling grids centered at given positions."""
        B, K, _ = centers.shape
        device = centers.device
        
        # Create offset grid
        step_x = 2.0 / 7.0  # Board is 8x8, coords span [-1, 1]
        step_y = 2.0 / 7.0
        
        xs = torch.arange(gw, device=device).float() - (gw - 1) / 2
        ys = torch.arange(gh, device=device).float() - (gh - 1) / 2
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        
        off_x = grid_x * step_x  # (gh, gw)
        off_y = grid_y * step_y  # (gh, gw)
        
        # Add centers
        grid = torch.zeros(B * K, gh, gw, 2, device=device)
        c = centers.view(B * K, 1, 1, 2)
        grid[..., 0] = c[..., 0] + off_x
        grid[..., 1] = c[..., 1] + off_y
        
        return grid


class ToQuery(nn.Module):
    """Recurrent ToQuery for managing attention."""
    
    def __init__(self, config: Config):
        super().__init__()
        D = config.embed_dim
        # self.gru = nn.GRUCell(D, D)
        self.make_state = nn.Linear(D, D)
        self.to_query = nn.Linear(D, D)
    
    def init_state(self, batch_size, device):
        return torch.zeros(batch_size, self.gru.hidden_size, device=device)
    
    def forward(self, global_token):
        query = self.to_query(global_token)
        return query


class PolicyHead(nn.Module):
    """Predict move policy."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.fc = nn.Linear(config.embed_dim, 64)
    
    def forward(self, global_token, legal_mask):
        logits = self.fc(global_token)  # (B, 64)
        
        # Mask illegal moves
        logits = logits.masked_fill(legal_mask < 0.5, float('-inf'))
        probs = F.softmax(logits, dim=-1)
        
        return logits, probs


class ValueHead(nn.Module):
    """Predict position value."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.fc = nn.Linear(config.embed_dim, 1)
    
    def forward(self, global_token):
        return self.fc(global_token).squeeze(-1)  # (B,)


class ProposalHead(nn.Module):
    """Predict next glimpse locations."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.fc = nn.Linear(config.embed_dim, 64)
    
    def forward(self, query, attended_mask):
        
        logits = self.fc(query)  # (B, 64)

        # Mask already attended locations
        attended_mask = attended_mask.flatten(1)  # (B, 64)
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(attended_mask > 0.5, neg_inf)
        probs = F.softmax(masked_logits, dim=-1)
        return logits, probs


# ============================================================================
# Complete Model
# ============================================================================

class OthelloGlimpseModel(nn.Module):
    """Complete glimpse-based attention model for Othello."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        self.input_proc = InputProcessor(config)
        self.encoder = GlobalEncoder(config)
        self.glimpse = GlimpseExtractor(config)
        self.toquery = ToQuery(config)
        self.policy = PolicyHead(config)
        self.value = ValueHead(config)
        self.proposal = ProposalHead(config)
        
        # Initial proposal from global token
        self.init_proposal = nn.Linear(config.embed_dim, 64)
    
    def forward(self, x):
        """
        Args:
            x: (B, 4, 8, 8) board state
        Returns:
            dict with 'policy_logits', 'policy_probs', 'value', 'history'
        """
        B = x.size(0)
        device = x.device
        
        # Process input
        tokens, legal_mask = self.input_proc(x)  # (B, 65, D), (B, 64)
        
        # Global encoding
        tokens = self.encoder(tokens)  # (B, 65, D)
        global_token = tokens[:, 0]    # (B, D)
        cell_tokens = tokens[:, 1:]    # (B, 64, D)
        
        # Initial proposal
        init_logits = self.init_proposal(global_token)
        proposal_probs = F.softmax(init_logits, dim=-1)
        
        policy_logits, policy_probs = self.policy(global_token, legal_mask)
        value = self.value(global_token)
        conf = compute_confidence(policy_probs)
            

        # Initialize controller
        query = self.toquery(global_token)
        
        # Glimpse loop
        history = {'centers': [], 'conf': []}
        history['conf'].append(conf)
        attended_mask = torch.zeros(B, 8, 8, device=device)
        if (conf >= self.config.conf_threshold).all():
                return {
                    'policy_logits': policy_logits,
                    'policy_probs': policy_probs,
                    'value': value,
                    'history': history
                }
        
        for t in range(self.config.max_steps):
            # Extract and process glimpses
            global_token, centers, attended_mask = self.glimpse(global_token, cell_tokens, proposal_probs, query, attended_mask)
            history['centers'].append(centers)
            
            # Predict policy and value
            policy_logits, policy_probs = self.policy(global_token, legal_mask)
            value = self.value(global_token)
            
            # Check confidence for early stopping
            conf = compute_confidence(policy_probs)
            history['conf'].append(conf)
            
            if (conf >= self.config.conf_threshold).all():
                break
            
            # Get next proposal
            query = self.toquery(global_token)
            logits, proposal_probs = self.proposal(query, attended_mask)
        
        return {
            'policy_logits': policy_logits,
            'policy_probs': policy_probs,
            'value': value,
            'history': history
        }


def create_model(config: Config = None):
    """Create model from config."""
    if config is None:
        from config import get_config
        config = get_config()
    return OthelloGlimpseModel(config)