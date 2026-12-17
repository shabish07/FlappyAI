from __future__ import annotations

import numpy as np
import torch

from config import (
    BASE_POLICY_PATH,
    DATASET_PATH,
    PRUNED_POLICY_PATH,
    PhysicsConfig,
    PruneConfig,
)
from sim import FEATURE_NAMES
from train import DEVICE, FlappyNet, fit_model, load_checkpoint, save_checkpoint
from verify import Verifier


class SurgicalPruner:
    """4-stage pruner that strictly enforces 0 crashes after every cut."""

    def __init__(
        self,
        cfg: PruneConfig,
        verifier: Verifier,
        x_train: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        self.cfg = cfg
        self.verifier = verifier
        self.x_train = x_train
        self.y_train = y_train

    def _finetune_and_verify(self, candidate: FlappyNet, full_check: bool = False) -> bool:
        fit_model(
            candidate,
            self.x_train,
            self.y_train,
            epochs=self.cfg.finetune_epochs,
            lr=self.cfg.finetune_lr,
            batch_size=self.cfg.batch_size,
        )
        weights = candidate.export_numpy_weights()
        if not self.verifier.evaluate(weights, quick=True).passed:
            return False
        if not full_check:
            return True
        return self.verifier.evaluate(weights, quick=False).passed

    def prune_input_features(self, model: FlappyNet) -> FlappyNet:
        first = model.layers[0]
        for feat_idx, name in enumerate(FEATURE_NAMES):
            if first.weight_mask[:, feat_idx].sum() == 0:
                continue
            cand = model.clone()
            cand.layers[0].weight_mask[:, feat_idx] = 0.0
            cand.apply_masks_inplace()
            if self._finetune_and_verify(cand, full_check=True):
                print(f"[Stage 1] Dropped input '{name}' -> {cand.active_params()} params")
                model = cand
            else:
                print(f"[Stage 1] Kept required input '{name}'")
        return model

    def prune_hidden_neurons(self, model: FlappyNet) -> FlappyNet:
        for layer_idx in range(len(model.layers) - 1):
            while True:
                layer = model.layers[layer_idx]
                norms = layer.effective_weight.abs().sum(dim=1)
                active_neurons = torch.where(layer.weight_mask.sum(dim=1) > 0)[0]
                if len(active_neurons) <= 1:
                    break

                order = active_neurons[torch.argsort(norms[active_neurons])]
                pruned_any = False
                for n_idx in order.tolist():
                    cand = model.clone()
                    cand.layers[layer_idx].weight_mask[n_idx, :] = 0.0
                    cand.layers[layer_idx].bias_mask[n_idx] = 0.0
                    cand.layers[layer_idx + 1].weight_mask[:, n_idx] = 0.0
                    cand.apply_masks_inplace()
                    if self._finetune_and_verify(cand, full_check=False):
                        model = cand
                        pruned_any = True
                        break
                if not pruned_any:
                    break
            print(f"[Stage 2] Layer {layer_idx} neuron pruning -> {model.active_params()} params")
        return model

    def prune_weights(self, model: FlappyNet) -> FlappyNet:
        while model.active_params() > self.cfg.greedy_threshold:
            entries = self._sorted_active_params(model)
            k = max(1, int(len(entries) * self.cfg.imp_step_fraction))
            cand = model.clone()
            for layer_i, is_bias, idx in entries[:k]:
                self._zero_param(cand, layer_i, is_bias, idx)
            if self._finetune_and_verify(cand, full_check=False):
                model = cand
                print(f"[Stage 3a IMP] Cut {k} weights -> {model.active_params()} params")
            else:
                break

        while True:
            entries = self._sorted_active_params(model)
            cut_made = False
            for layer_i, is_bias, idx in entries:
                cand = model.clone()
                self._zero_param(cand, layer_i, is_bias, idx)
                if self._finetune_and_verify(cand, full_check=True):
                    model = cand
                    cut_made = True
                    print(f"[Stage 3b Greedy] Cut 1 param -> {model.active_params()} params")
                    break
            if not cut_made:
                break
        return model

    def collapse_linear(self, model: FlappyNet) -> FlappyNet:
        collapsed = model.try_collapse_linear(self.x_train[:10_000])
        if collapsed is not None:
            if self.verifier.evaluate(collapsed.export_numpy_weights(), quick=False).passed:
                print(f"[Stage 4] Collapsed to 0 hidden layers -> {collapsed.active_params()} params")
                model = self.prune_weights(collapsed)
        return model

    def run(self, model: FlappyNet) -> FlappyNet:
        model = self.prune_input_features(model)
        model = self.prune_hidden_neurons(model)
        model = self.prune_weights(model)
        model = self.collapse_linear(model)

        final = self.verifier.evaluate(model.export_numpy_weights(), quick=False)
        if not final.passed:
            raise RuntimeError(f"Final verification failed: {final.failure_reason}")
        print(
            f"[Prune] Verified 100% accuracy over {final.pipes_cleared:,} pipes "
            f"with {model.active_params()} active parameters."
        )
        return model

    @staticmethod
    def _sorted_active_params(model: FlappyNet) -> list[tuple[int, bool, tuple[int, ...]]]:
        items: list[tuple[float, int, bool, tuple[int, ...]]] = []
        for l_idx, layer in enumerate(model.layers):
            for row, col in torch.nonzero(layer.weight_mask, as_tuple=False).tolist():
                items.append((abs(float(layer.weight[row, col].item())), l_idx, False, (row, col)))
            for (row,) in torch.nonzero(layer.bias_mask, as_tuple=False).tolist():
                items.append((abs(float(layer.bias[row].item())), l_idx, True, (row,)))
        items.sort(key=lambda t: t[0])
        return [(l_i, is_b, idx) for _, l_i, is_b, idx in items]

    @staticmethod
    def _zero_param(model: FlappyNet, layer_idx: int, is_bias: bool, idx: tuple[int, ...]) -> None:
        layer = model.layers[layer_idx]
        if is_bias:
            layer.bias_mask[idx[0]] = 0.0
        else:
            layer.weight_mask[idx[0], idx[1]] = 0.0
        layer.apply_masks_inplace()


def main() -> None:
    if not BASE_POLICY_PATH.exists():
        raise FileNotFoundError(f"Missing {BASE_POLICY_PATH}. Run `python train.py` first.")
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing {DATASET_PATH}. Run `python oracle.py` first.")

    phys_cfg, prune_cfg = PhysicsConfig(), PruneConfig()
    verifier = Verifier(phys_cfg, prune_cfg)
    data = np.load(DATASET_PATH)
    model = load_checkpoint(BASE_POLICY_PATH).to(DEVICE)

    print(
        f"[Prune] Device={DEVICE} | Workers={verifier.max_workers} | "
        f"Starting from {BASE_POLICY_PATH} ({model.active_params()} params)"
    )
    pruner = SurgicalPruner(prune_cfg, verifier, data["x"], data["y"])
    pruned = pruner.run(model)

    save_checkpoint(pruned, PRUNED_POLICY_PATH)
    print(f"[Prune] Saved pruned policy -> {PRUNED_POLICY_PATH}")


if __name__ == "__main__":
    main()