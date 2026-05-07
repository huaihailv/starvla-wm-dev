# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025]. 
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT



from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from starVLA.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit_dynamic_v0 import DiT

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple

class GEGLU(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        a, b = x.chunk(2, dim=self.dim)
        return a * F.gelu(b)

class PerLayerHeadGating(nn.Module):
    def __init__(self, num_layers: int, num_heads: int, init_bias: float = 0.0):
        super().__init__()
        self.logits = nn.Parameter(torch.full((num_layers, num_heads), init_bias))

    def forward(self, feats, layer_idx: int | None = None):
        if isinstance(feats, (list, tuple)):
            feats = torch.stack(feats, dim=0)  # (T,B,S,D)

        if layer_idx is not None:
            w = torch.sigmoid(self.logits[layer_idx]).view(-1, 1, 1, 1)  # (T,1,1,1)
            return (w * feats).sum(dim=0)  # (B,S,D)

        # layer_idx=None -> 返回所有层: (L,B,S,D)
        # w_all: (L,T) -> (L,T,1,1,1)
        w_all = torch.sigmoid(self.logits).view(self.logits.shape[0], self.logits.shape[1], 1, 1, 1)

        # feats: (T,B,S,D) -> (1,T,B,S,D) 方便广播
        feats_ = feats.unsqueeze(0)  # (1,T,B,S,D)

        # (L,T,B,S,D) 在 T 上 sum -> (L,B,S,D)
        cond_all = (w_all * feats_).sum(dim=1)
        return cond_all

class GatedMLP(nn.Module):
    def __init__(self, hidden_dim: int, expand_ratio: int = 4, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        H = hidden_dim
        E = expand_ratio * H

        blocks = []
        for _ in range(depth):
            blocks += [
                nn.LayerNorm(H),
                nn.Linear(H, 2 * E),   # 2E for GEGLU
                GEGLU(),
                nn.Dropout(dropout),
                nn.Linear(E, H),
            ]
        self.blocks = nn.Sequential(*blocks)

        self.out = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H),
        )

    def forward(self, x):
        # residual stack
        x = x + self.blocks(x)
        return self.out(x)
#new  
class ActionProjectorMLP(nn.Module):
    def __init__(
        self,
        action_dim: int,
        hidden_dim: int,
        max_action_tokens: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_action_tokens = max_action_tokens
        self.mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pos_emb = nn.Embedding(max_action_tokens, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        # actions: [B, K, action_dim]
        B, K, _ = actions.shape
        if K > self.max_action_tokens:
            raise ValueError(f"Expected K <= {self.max_action_tokens}, got {K}")

        pos_ids = torch.arange(K, device=actions.device)
        x = self.mlp(actions) + self.pos_emb(pos_ids)[None]
        return self.norm(x)   # [B, K, H]

class ActionConditionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_dim, max_action_tokens, num_layers=2, num_heads=16, dropout=0.0):
        super().__init__()
        self.max_action_tokens = max_action_tokens
        self.in_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pos_emb = nn.Embedding(max_action_tokens, hidden_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, actions):
        B, K, _ = actions.shape
        if K > self.max_action_tokens:
            raise ValueError(...)
        pos_ids = torch.arange(K, device=actions.device)
        x = self.in_proj(actions) + self.pos_emb(pos_ids)[None]
        x = self.temporal_encoder(x)
        return self.norm(x)


class MultiStepGatedMLP(nn.Module):
    """
    Shared backbone + n step-specific heads.
    Input:  x [N, H]  (or [B, L, H] if you keep 3D)
    Output: y [n_steps, N, H]  (or [n_steps, B, L, H])
    """
    def __init__(
        self,
        hidden_dim: int,
        n_steps: int,
        expand_ratio: int = 4,
        depth: int = 2,
        dropout: float = 0.0,
        head_depth: int = 1,          # keep heads small
        head_dropout: float | None = None,
        share_out: bool = False,      # if True: shared final projection, per-step only affine
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_steps = n_steps

        self.backbone = GatedMLP(hidden_dim, expand_ratio=expand_ratio, depth=depth, dropout=dropout)

        if head_dropout is None:
            head_dropout = dropout

        if not share_out:
            # n small independent heads: each maps H->H
            self.heads = nn.ModuleList([
                nn.Sequential(*self._make_head(hidden_dim, head_depth, head_dropout))
                for _ in range(n_steps)
            ])
            self.shared_out = None
            self.step_affine = None
        else:
            # shared H->H and per-step affine (super cheap) to differentiate outputs
            self.shared_out = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.step_affine = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, 2 * hidden_dim),  # produce (gamma, beta)
                )
                for _ in range(n_steps)
            ])
            self.heads = None

    def _make_head(self, H: int, head_depth: int, dropout: float):
        layers = []
        for _ in range(max(0, head_depth - 1)):
            layers += [
                nn.LayerNorm(H),
                nn.Linear(H, H),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
        layers += [
            nn.LayerNorm(H),
            nn.Linear(H, H),
        ]
        return layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, H] or [B, L, H]
        return: [n_steps, ...same as x...]
        """
        h = self.backbone(x)  # same shape as x

        outs = []
        if self.heads is not None:
            for head in self.heads:
                outs.append(head(h))
        else:
            # shared_out + per-step affine modulation (FiLM-like)
            base = self.shared_out(h)
            # base: [..., H]
            for aff in self.step_affine:
                gb = aff(h)  # [..., 2H]
                gamma, beta = gb.chunk(2, dim=-1)
                outs.append(base * (1.0 + gamma) + beta)

        return torch.stack(outs, dim=0)  # [n_steps, ...]


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x



class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}

class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.hidden_size = config.hidden_size # @JinhuiYE
        self.full_config = full_config
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = MLP(
            input_dim=config.state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        ) if config.state_dim else None

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    @staticmethod
    def _to_additive_attention_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if attention_mask is None:
            return None
        mask = attention_mask.to(dtype=dtype)
        return (1.0 - mask)[:, None, :] * torch.finfo(dtype).min

    def forward(self, vl_embs: torch.Tensor, actions: torch.Tensor, nfpm_embs: torch.Tensor, state: torch.Tensor = None, encoder_attention_mask=None):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, future_action_window_size, D_action)
        """
        device = vl_embs.device

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)


        # embed state
        state_features = self.state_encoder(state) if state is not None else None


        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
            if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

        if nfpm_embs.ndim == 3:
            repeat_times = self.model.config.num_layers // 4
            encoder_hidden_states = [vl_embs] * repeat_times + [nfpm_embs] * repeat_times
            vl_attention_mask = self._to_additive_attention_mask(encoder_attention_mask, vl_embs.dtype)
            encoder_attention_masks = [vl_attention_mask] * repeat_times + [None] * repeat_times
        else:
            future_steps = nfpm_embs.shape[0]
            vl_embs_repeat_times = self.model.config.num_layers // 2 - future_steps
            encoder_hidden_states = [vl_embs] * vl_embs_repeat_times + [nfpm_embs[i] for i in range(future_steps)]
            vl_attention_mask = self._to_additive_attention_mask(encoder_attention_mask, vl_embs.dtype)
            encoder_attention_masks = [vl_attention_mask] * vl_embs_repeat_times + [None] * future_steps

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_masks,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        loss = ((pred_actions - velocity) ** 2).mean()
        return loss

    @torch.no_grad()
    def predict_action(self, vl_embs: torch.Tensor, nfpm_embs: torch.Tensor, state: torch.Tensor = None, encoder_attention_mask=None) -> torch.Tensor:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn( # yes, here make sure action_horizon align with data loader? or share from clinet?
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        
        state_features = self.state_encoder(state) if state is not None else None

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1) \
                if state_features is not None else torch.cat((future_tokens, action_features), dim=1)

            if nfpm_embs.ndim == 3:
                repeat_times = self.model.config.num_layers // 4
                encoder_hidden_states = [vl_embs] * repeat_times + [nfpm_embs] * repeat_times
                vl_attention_mask = self._to_additive_attention_mask(encoder_attention_mask, vl_embs.dtype)
                encoder_attention_masks = [vl_attention_mask] * repeat_times + [None] * repeat_times
            else:
                future_steps = nfpm_embs.shape[0]
                vl_embs_repeat_times = self.model.config.num_layers // 2 - future_steps
                encoder_hidden_states = [vl_embs] * vl_embs_repeat_times + [nfpm_embs[i] for i in range(future_steps)]
                vl_attention_mask = self._to_additive_attention_mask(encoder_attention_mask, vl_embs.dtype)
                encoder_attention_masks = [vl_attention_mask] * vl_embs_repeat_times + [None] * future_steps

            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_masks,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.
    
    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(
        full_config=config
    )


if __name__ == "__main__":
    # TODO make each backbone.py can be debug independently

    pass
