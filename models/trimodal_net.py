import torch
import torch.nn as nn


class SubstructureEncoder(nn.Module):
    def __init__(self, vocab_size: int = 2600, embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(tokens)
        mask_exp = mask.unsqueeze(-1)
        pooled = (emb * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)


class SignatureEncoder(nn.Module):
    def __init__(self, gene_dim: int = 165, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(gene_dim * 3, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, expr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([expr * mask, expr, mask], dim=-1)
        return self.net(x)


class CellMultiOmicsEncoder(nn.Module):
    def __init__(self, num_genes: int = 4079, num_omics: int = 6, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.omics_mixer = nn.Sequential(
            nn.Linear(num_omics, 8),
            nn.GELU(),
            nn.Linear(8, 1),
        )
        self.gene_proj = nn.Sequential(
            nn.Linear(num_genes, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, cell_x: torch.Tensor) -> torch.Tensor:
        gene_vec = self.omics_mixer(cell_x).squeeze(-1)
        return self.gene_proj(gene_vec)


class TriModalGatedAttention(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, 3),
            nn.Softmax(dim=-1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, h_struct: torch.Tensor, h_ds: torch.Tensor, h_drs: torch.Tensor):
        tokens = torch.stack([h_struct, h_ds, h_drs], dim=1)
        attn_out, _ = self.attn(tokens, tokens, tokens)
        tokens = self.norm(tokens + attn_out)

        weights = self.gate(torch.cat([tokens[:, 0], tokens[:, 1], tokens[:, 2]], dim=-1))
        fused = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        return self.out_proj(fused), weights


class FastTriModalSynergyNet(nn.Module):
    """Encodes all 86 drugs and 168 cells once per batch, then indexes pairs."""
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.25, mode: str = "trimodal"):
        super().__init__()
        assert mode in ("trimodal", "struct", "ds", "drs")
        self.mode = mode
        self.struct_enc = SubstructureEncoder(vocab_size=2600, embed_dim=hidden_dim, dropout=dropout)
        self.ds_enc = SignatureEncoder(gene_dim=165, hidden_dim=hidden_dim, dropout=dropout)
        self.drs_enc = SignatureEncoder(gene_dim=165, hidden_dim=hidden_dim, dropout=dropout)
        self.fusion = TriModalGatedAttention(hidden_dim=hidden_dim, num_heads=4, dropout=dropout)
        self.cell_enc = CellMultiOmicsEncoder(num_genes=4079, num_omics=6, hidden_dim=hidden_dim, dropout=dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_all_drugs(self, tables: dict):
        N = tables["struct_tokens"].size(0)
        dev = tables["struct_tokens"].device
        if self.mode == "struct":
            return (
                self.struct_enc(tables["struct_tokens"], tables["struct_mask"]),
                torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(N, 3),
            )
        if self.mode == "ds":
            return (
                self.ds_enc(tables["ds_expr"], tables["ds_mask"]),
                torch.tensor([[0.0, 1.0, 0.0]], device=dev).expand(N, 3),
            )
        if self.mode == "drs":
            return (
                self.drs_enc(tables["drs_expr"], tables["drs_mask"]),
                torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(N, 3),
            )

        h_s = self.struct_enc(tables["struct_tokens"], tables["struct_mask"])
        h_ds = self.ds_enc(tables["ds_expr"], tables["ds_mask"])
        h_drs = self.drs_enc(tables["drs_expr"], tables["drs_mask"])
        return self.fusion(h_s, h_ds, h_drs)

    def forward(self, d1_idx: torch.Tensor, d2_idx: torch.Tensor, cell_idx: torch.Tensor, tables: dict):
        all_drugs_z, all_drugs_w = self.encode_all_drugs(tables)
        all_cells_z = self.cell_enc(tables["cell"])

        z_a, w_a = all_drugs_z[d1_idx], all_drugs_w[d1_idx]
        z_b, w_b = all_drugs_z[d2_idx], all_drugs_w[d2_idx]
        z_cell = all_cells_z[cell_idx]

        z_pair = torch.cat([z_a + z_b, torch.abs(z_a - z_b), z_a * z_b], dim=-1)
        pred = self.head(torch.cat([z_pair, z_cell], dim=-1)).squeeze(-1)
        return pred, (w_a + w_b) * 0.5
