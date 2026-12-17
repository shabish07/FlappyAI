from __future__ import annotations

from config import PRUNED_AGENT_JS_PATH, PRUNED_POLICY_PATH
from export_base import export_browser_agent_js
from train import load_checkpoint


def main() -> None:
    if not PRUNED_POLICY_PATH.exists():
        raise FileNotFoundError(f"Missing {PRUNED_POLICY_PATH}. Run `python prune.py` first.")

    model = load_checkpoint(PRUNED_POLICY_PATH)
    PRUNED_AGENT_JS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRUNED_AGENT_JS_PATH.write_text(export_browser_agent_js(model, label="pruned"), encoding="utf-8")
    print(f"[Export] Pruned agent ({model.active_params()} params) -> {PRUNED_AGENT_JS_PATH}")


if __name__ == "__main__":
    main()