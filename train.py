from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BASE_POLICY_PATH, DATASET_PATH, PhysicsConfig, PruneConfig, TrainConfig
from oracle import RolloutOracle
from sim import FlappySim
from verify import Verifier, _numpy_predict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MaskedLinear(nn.Module):
    """Linear layer with permanent binary pruning masks on weights and bias."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.register_buffer("weight_mask", torch.ones_like(self.weight))
        self.register_buffer("bias_mask", torch.ones_like(self.bias))
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        nn.init.zeros_(self.bias)

    @property
    def effective_weight(self) -> torch.Tensor:
        return self.weight * self.weight_mask

    @property
    def effective_bias(self) -> torch.Tensor:
        return self.bias * self.bias_mask

    def apply_masks_inplace(self) -> None:
        with torch.no_grad():
            self.weight.mul_(self.weight_mask)
            self.bias.mul_(self.bias_mask)

    def active_params(self) -> int:
        return int(self.weight_mask.sum().item() + self.bias_mask.sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight, self.effective_bias)


class FlappyNet(nn.Module):
    """Prunable MLP with deterministic inference, NumPy export, and ReLU linear collapse."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        dims = (in_dim, *hidden_dims, 1)
        self.layers = nn.ModuleList(
            [MaskedLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x).squeeze(-1)

    def apply_masks_inplace(self) -> None:
        for layer in self.layers:
            layer.apply_masks_inplace()

    def active_params(self) -> int:
        return sum(layer.active_params() for layer in self.layers)

    def clone(self) -> FlappyNet:
        return copy.deepcopy(self)

    @torch.no_grad()
    def predict_action(self, state: np.ndarray) -> int:
        dev = next(self.parameters()).device
        x = torch.from_numpy(state).unsqueeze(0).to(dev)
        return int(self.forward(x).item() > 0.0)

    @torch.no_grad()
    def export_numpy_weights(self) -> list[tuple[np.ndarray, np.ndarray, bool]]:
        """Extract lightweight float32 NumPy weights for parallel CPU verification."""
        return [
            (
                layer.effective_weight.detach().cpu().numpy().astype(np.float32),
                layer.effective_bias.detach().cpu().numpy().astype(np.float32),
                idx < len(self.layers) - 1,
            )
            for idx, layer in enumerate(self.layers)
        ]

    @torch.no_grad()
    def try_collapse_linear(self, sample_states: np.ndarray) -> FlappyNet | None:
        """Fold hidden ReLUs into a single linear layer if all active ReLUs stay > 0."""
        if len(self.layers) == 1:
            return None

        dev = next(self.parameters()).device
        x = torch.from_numpy(sample_states).to(dev)
        for layer in self.layers[:-1]:
            pre_act = layer(x)
            active_rows = layer.weight_mask.sum(dim=1) > 0
            if active_rows.any() and (pre_act[:, active_rows] <= 0.0).any():
                return None
            x = F.relu(pre_act)

        w_acc = self.layers[0].effective_weight.clone()
        b_acc = self.layers[0].effective_bias.clone()
        for layer in self.layers[1:]:
            w = layer.effective_weight
            b = layer.effective_bias
            w_acc = w @ w_acc
            b_acc = w @ b_acc + b

        collapsed = FlappyNet(in_dim=w_acc.shape[1], hidden_dims=()).to(dev)
        collapsed.layers[0].weight.copy_(w_acc)
        collapsed.layers[0].bias.copy_(b_acc)
        collapsed.layers[0].weight_mask.copy_((w_acc.abs() > 1e-7).float())
        collapsed.layers[0].bias_mask.copy_((b_acc.abs() > 1e-7).float())
        collapsed.apply_masks_inplace()
        return collapsed


def save_checkpoint(model: FlappyNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hidden_dims = tuple(layer.weight.shape[0] for layer in model.layers[:-1])
    in_dim = model.layers[0].weight.shape[1]
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "in_dim": in_dim,
            "hidden_dims": hidden_dims,
            "state_dict": cpu_state,
        },
        path,
    )


def load_checkpoint(path: Path) -> FlappyNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = FlappyNet(in_dim=ckpt["in_dim"], hidden_dims=tuple(ckpt["hidden_dims"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def fit_model(
    model: FlappyNet,
    x_data: np.ndarray,
    y_data: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float = 0.0,
) -> None:
    """VRAM resident CUDA training loop with zero per batch CPU-GPU transfers."""
    model.to(DEVICE)
    x_gpu = torch.from_numpy(x_data).to(DEVICE, non_blocking=True)
    y_gpu = torch.from_numpy(y_data).to(DEVICE, non_blocking=True)
    n = x_gpu.shape[0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_gpu[idx]), y_gpu[idx])
            loss.backward()
            optimizer.step()
            model.apply_masks_inplace()
    model.eval()


def harvest_dagger_states(
    phys_cfg: PhysicsConfig,
    model: FlappyNet,
    oracle: RolloutOracle,
    verifier: Verifier,
    seed: int,
    episodes: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    weights = model.export_numpy_weights()

    for gaps in verifier.adversarial.values():
        sim = FlappySim(phys_cfg, scripted_gaps=gaps)
        while sim.alive and sim.score < len(gaps):
            s = sim.extract_features()
            xs.append(s)
            ys.append(float(oracle.decide(sim)))
            sim.step(flap=bool(_numpy_predict(weights, s)))

    for ep in range(episodes):
        sim = FlappySim(phys_cfg, seed=seed + ep)
        while sim.alive and sim.score < 150:
            s = sim.extract_features()
            xs.append(s)
            ys.append(float(oracle.decide(sim)))
            sim.step(flap=bool(_numpy_predict(weights, s)))

    return np.stack(xs), np.array(ys, dtype=np.float32)


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing {DATASET_PATH}. Run `python oracle.py` first.")

    phys_cfg, train_cfg, prune_cfg = PhysicsConfig(), TrainConfig(), PruneConfig()
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    data = np.load(DATASET_PATH)
    x_data, y_data = data["x"], data["y"]
    print(f"[Training] Device={DEVICE} | Loaded {len(x_data):,} samples from {DATASET_PATH}")

    verifier = Verifier(phys_cfg, prune_cfg)
    oracle = RolloutOracle()
    model = FlappyNet(in_dim=x_data.shape[1], hidden_dims=train_cfg.hidden_dims).to(DEVICE)

    for round_idx in range(1, train_cfg.dagger_rounds + 1):
        fit_model(
            model,
            x_data,
            y_data,
            epochs=train_cfg.epochs_per_round,
            lr=train_cfg.lr,
            batch_size=train_cfg.batch_size,
            weight_decay=train_cfg.weight_decay,
        )

        report = verifier.evaluate(model.export_numpy_weights(), quick=False)
        print(
            f"[DAgger {round_idx:02d}] passed={report.passed} "
            f"pipes={report.pipes_cleared:,} active_params={model.active_params()} "
            f"{report.failure_reason or ''}"
        )
        if report.passed:
            save_checkpoint(model, BASE_POLICY_PATH)
            np.savez_compressed(DATASET_PATH, x=x_data, y=y_data)
            print(f"[Trained] Saved 0 crash dense policy -> {BASE_POLICY_PATH}")
            return

        new_x, new_y = harvest_dagger_states(
            phys_cfg, model, oracle, verifier, seed=round_idx * 997
        )
        x_data = np.concatenate([x_data, new_x], axis=0)
        y_data = np.concatenate([y_data, new_y], axis=0)

    raise RuntimeError("Failed to reach 0 crashes within configured DAgger rounds.")


if __name__ == "__main__":
    main()
