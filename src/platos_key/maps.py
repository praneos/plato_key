"""Closed-form cross-model maps, baselines, controls, and mKNN alignment.

Implements the Plato's Key map from:
    https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

Row-vector form in PyTorch (X in R^{N x d_A}, Y in R^{N x d_B}):
    mu_A = mean(X), mu_B = mean(Y)
    Xc = X - mu_A, Yc = Y - mu_B
    U, Sigma, Vt = thin_svd(Xc^T Yc)
    R_row = U @ Vt
    s = ||Yc||_F / ||Xc||_F
    z_hat_B = mu_B + s * (z_A - mu_A) @ R_row
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
import torch


@dataclass
class LinearMap:
    """Affine map z_hat_B = mu_B + (z_A - mu_A) @ W (row-vector form)."""

    name: str
    mu_a: torch.Tensor  # [d_A], float32
    mu_b: torch.Tensor  # [d_B], float32
    weight: torch.Tensor  # [d_A, d_B], float32 (already includes scale `s`)
    scale: float = 1.0

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Map donor key(s) x ([d_A] or [N, d_A]) into recipient space ([d_B] or [N, d_B])."""
        x32 = x.to(dtype=torch.float32, device=self.mu_a.device)
        return self.mu_b + (x32 - self.mu_a) @ self.weight


def save_linear_map(
    path: Path,
    linear_map: LinearMap,
    metadata: dict[str, str | int | float] | None = None,
    weight_dtype: torch.dtype = torch.float16,
) -> Path:
    """Save a LinearMap and string metadata to a safe `.safetensors` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": linear_map.name,
        "scale": repr(float(linear_map.scale)),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)

    tensors = {
        "mu_a": linear_map.mu_a.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "mu_b": linear_map.mu_b.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "weight": linear_map.weight.detach().to(device="cpu", dtype=weight_dtype).contiguous(),
    }
    save_file(tensors, str(path), metadata=meta)
    return path


def load_linear_map(path: Path) -> tuple[LinearMap, dict[str, str]]:
    """Load a LinearMap and metadata dict from a `.safetensors` file (or `.pt` fallback)."""
    if path.suffix == ".pt":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        meta = {
            k: str(v)
            for k, v in ckpt.items()
            if k not in {"mu_a", "mu_b", "weight"}
        }
        return (
            LinearMap(
                name=str(ckpt.get("name", "procrustes_frobenius")),
                mu_a=ckpt["mu_a"].float().cpu(),
                mu_b=ckpt["mu_b"].float().cpu(),
                weight=ckpt["weight"].float().cpu(),
                scale=float(ckpt.get("scale", 1.0)),
            ),
            meta,
        )

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        mu_a = f.get_tensor("mu_a").float()
        mu_b = f.get_tensor("mu_b").float()
        weight = f.get_tensor("weight").float()

    linear_map = LinearMap(
        name=meta.get("name", "procrustes_frobenius"),
        mu_a=mu_a,
        mu_b=mu_b,
        weight=weight,
        scale=float(meta.get("scale", 1.0)),
    )
    return linear_map, meta


def _to_cpu_float32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32)


def fit_procrustes(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    scale_mode: str = "frobenius",
    use_cuda_svd: bool | None = None,
) -> LinearMap:
    """Fit Plato's Key: Orthogonal Procrustes rotation + one global scale factor.

    Args:
        x_donor: [N, d_A] donor keys on training facts.
        y_recipient: [N, d_B] recipient keys on the exact same training facts.
        scale_mode:
            - "frobenius": exact blog formula s = ||Yc||_F / ||Xc||_F
            - "least_squares": optimal least-squares scalar s = tr(Sigma) / ||Xc @ R||_F^2
            - "none": s = 1.0
        use_cuda_svd: If None, run SVD on CUDA when available for fast Colab sweeps.
    """
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    mu_a = x.mean(dim=0)
    mu_b = y.mean(dim=0)
    xc = x - mu_a
    yc = y - mu_b

    # C = Xc^T Yc in R^{d_A x d_B}  (transpose of Z_B Z_A^T)
    # Thin SVD: C = U_c @ diag(S) @ Vt_c  =>  R_row = U_c @ Vt_c in R^{d_A x d_B}
    # Note: R_row = (U V^T)^T from the blog's column-vector formula, so (z - mu_A) @ R_row == R (z - mu_A).
    c = xc.T @ yc
    run_on_cuda = torch.cuda.is_available() if use_cuda_svd is None else (use_cuda_svd and torch.cuda.is_available())
    svd_input = c.cuda() if run_on_cuda else c
    u, s_vals, vt = torch.linalg.svd(svd_input, full_matrices=False)
    r_row = (u @ vt).cpu()  # [d_A, d_B], semi-orthogonal
    s_vals = s_vals.cpu()

    if scale_mode == "frobenius":
        denom = xc.norm().clamp_min(1e-12)
        scale = float((yc.norm() / denom).item())
        name = "procrustes_frobenius"
    elif scale_mode == "least_squares":
        rotated_norm_sq = ((xc @ r_row) ** 2).sum().clamp_min(1e-12)
        scale = float((s_vals.sum() / rotated_norm_sq).item())
        name = "procrustes_ls_scale"
    elif scale_mode == "none":
        scale = 1.0
        name = "procrustes_unscaled"
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    return LinearMap(name=name, mu_a=mu_a, mu_b=mu_b, weight=scale * r_row, scale=scale)


def fit_ridge(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    alpha: float | None = None,
    rescale: bool = False,
) -> LinearMap:
    """Fit Ridge regression baseline (and optional post-hoc spread rescaling from Fig. 2b)."""
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    mu_a = x.mean(dim=0)
    mu_b = y.mean(dim=0)
    xc = x - mu_a
    yc = y - mu_b

    d_a = xc.shape[1]
    if alpha is None:
        # Scale-adaptive ridge regularization proportional to average feature variance
        alpha = float((xc ** 2).sum().item() / max(1, d_a)) * 0.1

    gram = xc.T @ xc + alpha * torch.eye(d_a, dtype=torch.float32)
    w = torch.linalg.solve(gram, xc.T @ yc)  # [d_A, d_B]

    scale = 1.0
    name = "ridge"
    if rescale:
        pred_norm = (xc @ w).norm().clamp_min(1e-12)
        scale = float((yc.norm() / pred_norm).item())
        w = scale * w
        name = "ridge_rescaled"

    return LinearMap(name=name, mu_a=mu_a, mu_b=mu_b, weight=w, scale=scale)


def fit_whitened_rotation(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    reg: float = 1e-2,
) -> LinearMap:
    """Fit a VecMap-style whitened orthogonal rotation (Fig. 2b baseline).

    Whiten Xc and Yc, solve Procrustes in whitened space, and unwhiten into Yc space.
    """
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    mu_a = x.mean(dim=0)
    mu_b = y.mean(dim=0)
    xc = x - mu_a
    yc = y - mu_b
    n = xc.shape[0]

    # Covariance matrices with mild Tikhonov regularization for stability when N < d
    cov_x = (xc.T @ xc) / max(1, n - 1)
    cov_y = (yc.T @ yc) / max(1, n - 1)
    eps_x = reg * float(torch.trace(cov_x).item() / cov_x.shape[0])
    eps_y = reg * float(torch.trace(cov_y).item() / cov_y.shape[0])

    ex, vx = torch.linalg.eigh(cov_x + eps_x * torch.eye(cov_x.shape[0]))
    ey, vy = torch.linalg.eigh(cov_y + eps_y * torch.eye(cov_y.shape[0]))
    ex = ex.clamp_min(1e-8)
    ey = ey.clamp_min(1e-8)

    wx_inv_sqrt = (vx * ex.rsqrt()) @ vx.T
    wy_inv_sqrt = (vy * ey.rsqrt()) @ vy.T
    wy_sqrt = (vy * ey.sqrt()) @ vy.T

    xw = xc @ wx_inv_sqrt
    yw = yc @ wy_inv_sqrt
    u, _, vt = torch.linalg.svd(xw.T @ yw, full_matrices=False)
    r_w = u @ vt

    w = wx_inv_sqrt @ r_w @ wy_sqrt
    # Rescale to match recipient overall spread (consistent with VecMap / Plato's Key)
    pred_norm = (xc @ w).norm().clamp_min(1e-12)
    scale = float((yc.norm() / pred_norm).item())
    return LinearMap(name="whitened_rotation", mu_a=mu_a, mu_b=mu_b, weight=scale * w, scale=scale)


def fit_random_rotation(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    seed: int = 42,
) -> LinearMap:
    """Control: random semi-orthogonal rotation with the exact same global scale s."""
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    mu_a = x.mean(dim=0)
    mu_b = y.mean(dim=0)
    xc = x - mu_a
    yc = y - mu_b

    g = torch.Generator().manual_seed(seed)
    rand_mat = torch.randn(x.shape[1], y.shape[1], generator=g, dtype=torch.float32)
    u, _, vt = torch.linalg.svd(rand_mat, full_matrices=False)
    r_rand = u @ vt

    scale = float((yc.norm() / xc.norm().clamp_min(1e-12)).item())
    return LinearMap(name="control_random_rotation", mu_a=mu_a, mu_b=mu_b, weight=scale * r_rand, scale=scale)


def fit_shuffled_procrustes(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    seed: int = 42,
) -> LinearMap:
    """Control: Procrustes fit on randomly mismatched (donor, recipient) training pairs."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(y_recipient.shape[0], generator=g)
    m = fit_procrustes(x_donor, y_recipient[perm], scale_mode="frobenius")
    m.name = "control_shuffled_procrustes"
    return m


def fit_pca_procrustes(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    n_components: int,
) -> LinearMap:
    """Fit Procrustes restricted to the top-k principal components of each model (Fig. 4b)."""
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    mu_a = x.mean(dim=0)
    mu_b = y.mean(dim=0)
    xc = x - mu_a
    yc = y - mu_b

    k = min(n_components, xc.shape[0], xc.shape[1], yc.shape[1])
    _, _, vx_t = torch.linalg.svd(xc, full_matrices=False)
    _, _, vy_t = torch.linalg.svd(yc, full_matrices=False)
    px = vx_t[:k].T  # [d_A, k]
    py = vy_t[:k].T  # [d_B, k]

    x_low = xc @ px  # [N, k]
    y_low = yc @ py  # [N, k]
    u, _, vt = torch.linalg.svd(x_low.T @ y_low, full_matrices=False)
    r_low = u @ vt  # [k, k]

    w = px @ r_low @ py.T  # [d_A, d_B]
    scale = float((yc.norm() / x_low.norm().clamp_min(1e-12)).item())
    return LinearMap(name=f"procrustes_pca_{k}", mu_a=mu_a, mu_b=mu_b, weight=scale * w, scale=scale)


def chain_maps(map_ab: LinearMap, map_bc: LinearMap) -> LinearMap:
    """Compose A -> B and B -> C directly into A -> C without running model B (Fig. 4a)."""
    # y_B = mu_B_ab + (x_A - mu_A) @ W_ab
    # y_C = mu_C + (y_B - mu_B_bc) @ W_bc
    #     = (mu_C + (mu_B_ab - mu_B_bc) @ W_bc) + (x_A - mu_A) @ (W_ab @ W_bc)
    mu_c_eff = map_bc.mu_b + (map_ab.mu_b - map_bc.mu_a) @ map_bc.weight
    w_ac = map_ab.weight @ map_bc.weight
    return LinearMap(
        name=f"chain({map_ab.name}->{map_bc.name})",
        mu_a=map_ab.mu_a,
        mu_b=mu_c_eff,
        weight=w_ac,
        scale=map_ab.scale * map_bc.scale,
    )


def compute_mknn(
    x_donor: torch.Tensor,
    y_recipient: torch.Tensor,
    k: int = 10,
    center: bool = True,
) -> float:
    """Compute Mutual k-Nearest-Neighbor (mKNN) alignment score from the PRH paper."""
    x = _to_cpu_float32(x_donor)
    y = _to_cpu_float32(y_recipient)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)
    x = torch.nn.functional.normalize(x, dim=-1)
    y = torch.nn.functional.normalize(y, dim=-1)
    n = x.shape[0]
    k_eff = min(k, n - 1)

    sim_x = x @ x.T
    sim_y = y @ y.T
    sim_x.fill_diagonal_(-1e9)
    sim_y.fill_diagonal_(-1e9)

    nn_x = torch.topk(sim_x, k=k_eff, dim=-1).indices  # [N, k]
    nn_y = torch.topk(sim_y, k=k_eff, dim=-1).indices  # [N, k]

    # Count mutual neighbors per item
    matches = (nn_x.unsqueeze(2) == nn_y.unsqueeze(1)).any(dim=2).float().sum(dim=1)
    return float((matches / k_eff).mean().item())
