# Includes code from THUML's Transolver++ model. See LICENSE-THUML.
import torch
import numpy as np
import torch.nn as nn
from timm.layers import trunc_normal_
from einops import rearrange
from torch_geometric.nn import GraphConv, GATConv, GATv2Conv
import torch.distributed as dist 
import torch.distributed.nn as dist_nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F


ACTIVATION = {'gelu': nn.GELU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU(0.1),
              'softplus': nn.Softplus, 'ELU': nn.ELU, 'silu': nn.SiLU}

def matmul_single(fx_mid, slice_weights):
    return fx_mid.T @ slice_weights

def gumbel_softmax(logits, tau=1, hard=False, training=True):
    # Gumbel noise is a *training-time* stochastic regularizer.  At eval/inference
    # it must be disabled so the forward pass is deterministic and reproducible.
    # (Leaving it on also desynchronizes the global RNG across sequence-parallel
    # ranks, since each rank draws on a different-sized shard.)
    if training:
        u = torch.rand_like(logits)
        gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)
        y = logits + gumbel_noise
    else:
        y = logits
    y = y / tau
    
    y = F.softmax(y, dim=-1)

    
    if hard:
        _, y_hard = y.max(dim=-1)
        y_one_hot = torch.zeros_like(y).scatter_(-1, y_hard.unsqueeze(-1), 1.0)
        y = (y_one_hot - y).detach() + y
    return y

class Physics_Attention_1D_Eidetic(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64, use_distributed=False):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.use_distributed = use_distributed
        self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.proj_temperature = nn.Sequential(
            nn.Linear(dim_head, slice_num),
            nn.GELU(),
            nn.Linear(slice_num, 1),
            nn.GELU()
        )

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        for l in [self.in_project_slice]:
            torch.nn.init.orthogonal_(l.weight)  # use a principled initialization
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # B N C
        B, N, C = x.shape

        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()  # B H N C
        
        temperature = self.proj_temperature(x_mid) + self.bias
        temperature = torch.clamp(temperature, min=0.01)
        slice_weights = gumbel_softmax(self.in_project_slice(x_mid), temperature,
                                       training=self.training)
        self.slice_weights = slice_weights
        slice_norm = slice_weights.sum(2)  # B H G
        distributed = self.use_distributed and dist.is_initialized()
        if distributed:
            slice_norm = dist_nn.all_reduce(slice_norm, op=dist.ReduceOp.SUM)
        slice_token = torch.einsum("bhnc,bhng->bhgc", x_mid, slice_weights).contiguous()
        if distributed:
            slice_token = dist_nn.all_reduce(slice_token, op=dist.ReduceOp.SUM)
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None].repeat(1, 1, 1, self.dim_head))

        q_slice_token = self.to_q(slice_token)
        k_slice_token = self.to_k(slice_token)
        v_slice_token = self.to_v(slice_token)
        out_slice_token = F.scaled_dot_product_attention(q_slice_token, k_slice_token, v_slice_token)

        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice_token, slice_weights)
        out_x = rearrange(out_x, 'b h n d -> b n (h d)')
        return self.to_out(out_x)


# class Physics_Attention_1D_Eidetic_Tiled(nn.Module):
#     def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64, tile_size=100_000, use_distributed=False, use_gumbel=True, hard_gumbel=False):
#         super().__init__()
#         inner_dim = dim_head * heads
#         self.dim_head = dim_head
#         self.heads = heads
#         self.scale = dim_head ** -0.5
#         self.slice_num = slice_num
#         self.tile_size = tile_size
#         self.use_distributed = use_distributed
#         self.use_gumbel = use_gumbel
#         self.hard_gumbel = hard_gumbel
        
#         self.dropout = nn.Dropout(dropout)
#         self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
#         self.proj_temperature = nn.Sequential(
#             nn.Linear(dim_head, slice_num),
#             nn.GELU(),
#             nn.Linear(slice_num, 1),
#             nn.GELU()
#         )

#         self.in_project_x = nn.Linear(dim, inner_dim)
#         self.in_project_slice = nn.Linear(dim_head, slice_num)
#         torch.nn.init.orthogonal_(self.in_project_slice.weight)
        
#         self.to_q = nn.Linear(dim_head, dim_head, bias=False)
#         self.to_k = nn.Linear(dim_head, dim_head, bias=False)
#         self.to_v = nn.Linear(dim_head, dim_head, bias=False)
#         self.to_out = nn.Sequential(
#             nn.Linear(inner_dim, dim),
#             nn.Dropout(dropout)
#         )
    
#     def _get_slice_weights_tile(self, x_tile, tile_idx):
#         B, Nt, _ = x_tile.shape
#         x_mid_tile = self.in_project_x(x_tile).reshape(B, Nt, self.heads, self.dim_head).permute(0, 2, 1, 3).contiguous()
#         temperature = self.proj_temperature(x_mid_tile) + self.bias
#         temperature = torch.clamp(temperature, min=0.01)
#         logits = self.in_project_slice(x_mid_tile)
        
#         if self.use_gumbel:
#             # Lock the seed for this specific spatial tile to align slice and deslice
#             old_rng_state = torch.cuda.get_rng_state()
#             torch.cuda.manual_seed(42 + tile_idx)
            
#             w_tile = gumbel_softmax(logits, tau=temperature, hard=self.hard_gumbel)
            
#             # Restore the main random state tracker
#             torch.cuda.set_rng_state(old_rng_state)
#         else:
#             w_tile = F.softmax(logits / temperature, dim=-1)
            
#         return x_mid_tile, w_tile

#     def _forward_slice_tile(self, x_tile, tile_idx):
#         x_mid_tile, w_tile = self._get_slice_weights_tile(x_tile, tile_idx)
#         norm_tile = w_tile.sum(dim=2)
#         token_tile = torch.einsum("bhnd,bhng->bhgd", x_mid_tile, w_tile)
#         return token_tile, norm_tile

#     def _forward_deslice_tile(self, x_tile, out_slice_token, tile_idx):
#         _, w_tile = self._get_slice_weights_tile(x_tile, tile_idx)
#         out_x_tile = torch.einsum("bhgd,bhng->bhnd", out_slice_token, w_tile)
#         return out_x_tile

#     def forward(self, x):
#         B, N, C = x.shape
#         G, D = self.slice_num, self.dim_head
        
#         slice_token = torch.zeros(B, self.heads, G, D, device=x.device, dtype=x.dtype)
#         slice_norm = torch.zeros(B, self.heads, G, device=x.device, dtype=x.dtype)

#         # 1) Slicing Phase (Looping Chunk by Chunk)
#         tile_idx = 0
#         for start in range(0, N, self.tile_size):
#             end = min(start + self.tile_size, N)
#             x_tile = x[:, start:end, :]
            
#             # use_reentrant=False saves tile_idx internally for the backward recomputation pass
#             token_tile, norm_tile = checkpoint(
#                 self._forward_slice_tile, x_tile, tile_idx, use_reentrant=False
#             )
#             slice_token += token_tile
#             slice_norm += norm_tile
#             tile_idx += 1

#         slice_token = slice_token / (slice_norm[..., None] + 1e-5)

#         # 2) Attention Bottleneck Bridge
#         q = self.to_q(slice_token)
#         k = self.to_k(slice_token)
#         v = self.to_v(slice_token)
#         out_slice_token = F.scaled_dot_product_attention(q, k, v)

#         # 3) Deslicing Phase
#         out_tiles = []
#         tile_idx = 0  # Reset index to reuse identical seeds
#         for start in range(0, N, self.tile_size):
#             end = min(start + self.tile_size, N)
#             x_tile = x[:, start:end, :]
            
#             out_x_tile = checkpoint(
#                 self._forward_deslice_tile, x_tile, out_slice_token, tile_idx, use_reentrant=False
#             )
            
#             out_tiles.append(out_x_tile)
#             tile_idx += 1
            
#         out_x = torch.cat(out_tiles, dim=2)  # B H N C

#         out_x = rearrange(out_x, 'b h n d -> b n (h d)')
#         return self.to_out(out_x)

class MLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()

        if act in ACTIVATION.keys():
            act = ACTIVATION[act]
        else:
            raise NotImplementedError
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class Transolver_plus_block(nn.Module):
    def __init__(
            self,
            num_heads: int,
            hidden_dim: int,
            dropout: float,
            act='gelu',
            mlp_ratio=4,
            last_layer=False,
            out_dim=1,
            slice_num=32,
            use_distributed=False,
            split_heads=False,
            head_cp_dim=1,
            head_hidden_dim=0,
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = Physics_Attention_1D_Eidetic(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                         dropout=dropout, slice_num=slice_num, use_distributed=use_distributed)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.split_heads = split_heads
            if split_heads:
                # separate projections so pressure and shear stop competing for the same output weights
                wss_dim = out_dim - head_cp_dim
                if head_hidden_dim > 0:
                    self.head_cp = MLP(hidden_dim, head_hidden_dim, head_cp_dim, n_layers=0, res=False, act=act)
                    self.head_wss = MLP(hidden_dim, head_hidden_dim, wss_dim, n_layers=0, res=False, act=act)
                else:
                    self.head_cp = nn.Linear(hidden_dim, head_cp_dim)
                    self.head_wss = nn.Linear(hidden_dim, wss_dim)
            else:
                self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        if self.training:
            fx = checkpoint(self.Attn, self.ln_1(fx), use_reentrant=True) + fx
        else:
            fx += self.Attn(self.ln_1(fx))
        if self.training:
            fx = checkpoint(self.mlp, self.ln_2(fx), use_reentrant=True) + fx
        else:
            fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            h = self.ln_3(fx)
            if self.split_heads:
                return torch.cat([self.head_cp(h), self.head_wss(h)], dim=-1)
            return self.mlp2(h)
        else:
            return fx


 # The GNN is not being used in the default configuration, but can be easily enabled by passing a gnn_dict with the desired GNN parameters to the Model constructor.

class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.1, conv='gatv2', heads=4):
        super().__init__()
        self.convs = nn.ModuleList()
        self.skips = nn.ModuleList() # Layer-wise residuals
        
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        
        for i in range(len(dims) - 1):
            in_c, out_c = dims[i], dims[i + 1]
            
            # 1. Choose Layer
            if conv.lower() == 'gatv2':
                # Use concat=True for better feature superposition
                self.convs.append(GATv2Conv(in_c, out_c // heads, heads=heads, concat=True))
            else:
                self.convs.append(GraphConv(in_c, out_c))
                
            # 2. Add projection for skip connection if dims don't match
            if in_c != out_c:
                self.skips.append(nn.Linear(in_c, out_c))
            else:
                self.skips.append(nn.Identity())

        self.act = nn.GELU()
        self.norm = nn.LayerNorm(out_dim) # Crucial for deep GNNs

    def forward(self, x, edge_index):
        for conv, skip in zip(self.convs, self.skips):
            # Layer-wise residual: x = Activation(Conv(x) + Projection(x))
            x = self.act(conv(x, edge_index) + skip(x))
        return self.norm(x)

class Model(nn.Module):
    def __init__(self,
                 space_dim=3,
                 n_layers=5,
                 n_hidden=256,
                 dropout=0,
                 n_head=8,
                 act='gelu',
                 mlp_ratio=4,
                 fun_dim=3,
                 out_dim=4,
                 slice_num=32,
                 gnn_dict = None,
                 use_distributed=False,
                 tile_size = 100_000,
                 predict_drag=False,
                 drag_hidden=128,
                 split_heads=False,
                 head_cp_dim=1,
                 head_hidden_dim=0,
                 branch_blocks=0,
                 cond_dim=0,
                 ):
        super(Model, self).__init__()
        self.__name__ = 'UniPDE_3D'
        self.use_gnn = False if gnn_dict is None else gnn_dict.get("use_gnn", False)
        self.use_distributed = use_distributed
        self.predict_drag = predict_drag
        self.cond_dim = cond_dim

        if split_heads and branch_blocks > 0:
            raise ValueError(
                "model.split_heads and model.branch_blocks are mutually exclusive: "
                "branch_blocks already gives pressure/shear independent output projections."
            )
        if not (0 <= branch_blocks <= n_layers):
            raise ValueError(f"model.branch_blocks must be in [0, n_layers={n_layers}], got {branch_blocks}")

        self.preprocess = MLP(fun_dim + space_dim, n_hidden * 2, n_hidden, n_layers=0, res=False, act=act)
        self.cond_embedding = nn.Linear(cond_dim, n_hidden) if cond_dim > 0 else None

        self.n_hidden = n_hidden
        self.space_dim = space_dim
        self.branch_blocks = branch_blocks
        wss_dim = out_dim - head_cp_dim

        def _block(block_out_dim, is_last):
            # out_dim is only read by the block when is_last=True, so passing it on
            # non-last blocks (e.g. the shared trunk) is harmless.
            return Transolver_plus_block(num_heads=n_head, hidden_dim=n_hidden,
                                          dropout=dropout,
                                          act=act,
                                          mlp_ratio=mlp_ratio,
                                          out_dim=block_out_dim,
                                          slice_num=slice_num,
                                          use_distributed=use_distributed,
                                          last_layer=is_last,
                                          split_heads=split_heads,
                                          head_cp_dim=head_cp_dim,
                                          head_hidden_dim=head_hidden_dim)

        if branch_blocks > 0:
            # Two independent field-specific stacks, warm-started as identical
            # copies of the pretrained trunk-tail blocks (see load_pretrained).
            trunk_len = n_layers - branch_blocks
            self.blocks = nn.ModuleList([_block(out_dim, False) for _ in range(trunk_len)])
            self.blocks_cp = nn.ModuleList([_block(head_cp_dim, j == branch_blocks - 1) for j in range(branch_blocks)])
            self.blocks_wss = nn.ModuleList([_block(wss_dim, j == branch_blocks - 1) for j in range(branch_blocks)])
        else:
            trunk_len = n_layers
            self.blocks = nn.ModuleList([_block(out_dim, _ == trunk_len - 1) for _ in range(trunk_len)])
        if self.use_gnn:
            self.gnn_encoder = GNNEncoder(n_hidden, n_hidden * 2, n_hidden, **gnn_dict)
        if self.predict_drag:
            # The node latent is pooled with a global mean into an n_hidden
            # vector that feeds the regression MLP directly -- no input
            # normalization, so the pooled magnitude/level is preserved.
            self.drag_head = nn.Sequential(
                nn.Linear(n_hidden, drag_hidden),
                ACTIVATION[act](),
                nn.Linear(drag_hidden, 1),
            )
        self.initialize_weights()
        if self.predict_drag:
            # Zero-init the final layer so the head starts by predicting a zero
            # residual -- the initial Cd equals the physics-integrated baseline
            # (Cd_pred = integrated_Cd + residual).  Training then only learns a
            # correction on top of an already-strong estimator.
            nn.init.zeros_(self.drag_head[-1].weight)
            nn.init.zeros_(self.drag_head[-1].bias)
        self.placeholder = nn.Parameter((1 / (n_hidden)) * torch.rand(n_hidden, dtype=torch.float))

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def forward(self, data):
        x, pos, condition, edge_index = data

        if x.dim() == 2:
            x = x.unsqueeze(0)
        if pos.dim() == 2:
            pos = pos.unsqueeze(0)

        # --- SEQUENCE PARALLEL SHARDING ---
        if self.use_distributed and dist.is_initialized():
            # assert the dimensions of x and pos are as expected before sharding

            # Add batch dimension if needed
            assert x.dim() == 3, "Input x must be of shape [B, N, C]"
            assert pos.dim() == 3, "Input pos must be of shape [B, N, D]"
            N = x.shape[1] # Sequence length dimension
            
            P = dist.get_world_size()
            rank = dist.get_rank()
            
            # Use the exact same CEIL formula from your LightningModule
            shard_size = (N + P - 1) // P          
            start_idx = rank * shard_size
            end_idx = min(start_idx + shard_size, N)
            
            # Slice the sequence dimension locally for this GPU rank
            x = x[:, start_idx:end_idx, :]
            pos = pos[:, start_idx:end_idx, :]
            assert x.shape[1] == pos.shape[1], "x and pos sequence lengths must match after sharding"
        # ----------------------------------------
        # ----------------------------------

        x = torch.cat((x, pos), dim = -1)

        if self.use_gnn and edge_index is not None:
            fx = fx.squeeze(0)
            fx = self.preprocess(fx)
            fx = self.gnn_encoder(fx, edge_index)
            fx = fx.unsqueeze(0)
        else:
            fx = self.preprocess(x)

        fx = fx + self.placeholder[None, None, :]

        # condition is a whole-sample scalar/vector (e.g. bbox scale); embed once
        # per sample and add as a broadcast residual, mirroring the placeholder bias.
        if self.cond_embedding is not None and condition is not None:
            if condition.dim() == 1:
                condition = condition.unsqueeze(0)  # [cond_dim] -> [B, cond_dim]
            fx = fx + self.cond_embedding(condition).unsqueeze(1)  # [B, 1, n_hidden]

        # Shared trunk -> hidden latent [B, N, n_hidden]. When not branching, the
        # trunk excludes the last block (it performs the final field projection).
        if self.branch_blocks > 0:
            for block in self.blocks:
                fx = block(fx)
        else:
            for block in self.blocks[:-1]:
                fx = block(fx)

        drag = None
        if self.predict_drag:
            # Pool the node latent into a per-sample descriptor with a global
            # mean over the mesh nodes -> [B, n_hidden].
            distributed = self.use_distributed and dist.is_initialized()

            local_count = fx.new_tensor(float(fx.shape[1]))
            local_sum = fx.sum(dim=1)             # [B, C]

            if distributed:
                # Sum partial statistics across shards so every rank pools over
                # the full mesh and predicts an identical drag.  The autograd-
                # aware collective keeps gradients flowing into each rank's
                # sharded trunk; the count is a non-differentiable constant.
                local_sum = dist_nn.all_reduce(local_sum, op=dist_nn.ReduceOp.SUM)
                dist.all_reduce(local_count, op=dist.ReduceOp.SUM)

            pooled = local_sum / local_count  # [B, C]
            drag = self.drag_head(pooled)  # [B, 1]

        if self.branch_blocks > 0:
            # Two independent per-field branches from the same shared latent, each
            # ending in its own out_dim slice (pressure vs shear x/y/z).
            fx_cp = fx
            for block in self.blocks_cp:
                fx_cp = block(fx_cp)
            fx_wss = fx
            for block in self.blocks_wss:
                fx_wss = block(fx_wss)
            fx = torch.cat([fx_cp, fx_wss], dim=-1)
        else:
            # Last block maps the hidden latent to the per-node field output [B, N, out_dim].
            fx = self.blocks[-1](fx)

        if self.predict_drag:
            return fx, drag
        return fx

    
