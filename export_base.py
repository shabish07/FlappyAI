from __future__ import annotations

import json

from config import BASE_AGENT_JS_PATH, BASE_POLICY_PATH
from sim import FEATURE_NAMES
from train import FlappyNet, load_checkpoint


def export_browser_agent_js(model: FlappyNet, label: str) -> str:
    """Export a single-paste browser agent for live flappybird.io."""
    layers_js = []
    for idx, layer in enumerate(model.layers):
        w = layer.effective_weight.detach().cpu().numpy().tolist()
        b = layer.effective_bias.detach().cpu().numpy().tolist()
        layers_js.append({"w": w, "b": b, "relu": idx < len(model.layers) - 1})

    layers_json = json.dumps(layers_js)

    return f"""// ============================================================================
// FlappyBird.io AI Agent ({label}) | Active Parameters: {model.active_params()}
// Features: {list(FEATURE_NAMES)}
//
// ONE-TIME DEVTOOLS HOOK (10 seconds):
// 1. Open https://flappybird.io -> DevTools (F12) -> Sources -> Ctrl+P -> index-*.js
// 2. Click {{}} (Pretty-print) -> Ctrl+F for `composeSnapshot(`
// 3. Right-click the line inside `composeSnapshot` -> "Add conditional breakpoint..."
// 4. Enter:  (window.__flappy = this, false)
// 5. Paste this entire file into Console and press Enter.
// ============================================================================
(() => {{
  if (window.__stopFlappyAI) window.__stopFlappyAI();
  if (!window.__flappy) {{
    console.error("window.__flappy not found. Add the composeSnapshot conditional breakpoint first.");
    return;
  }}

  const POLICY_LAYERS = {layers_json};
  const FP_SCALE = 1 << 20;
  const PIPE_HALF_W = Math.trunc((26 * Math.round(0.01 * FP_SCALE)) / 2);
  const BIRD_RADIUS = Math.round(0.068 * FP_SCALE);
  const CLEARANCE_X = -(PIPE_HALF_W + BIRD_RADIUS);
  const DEFAULT_Y = Math.trunc((Math.round(-0.2 * FP_SCALE) + Math.round(0.8 * FP_SCALE)) / 2);

  function shouldFlap(features) {{
    let x = features;
    for (const layer of POLICY_LAYERS) {{
      const next = new Array(layer.b.length);
      for (let i = 0; i < layer.b.length; i++) {{
        let sum = layer.b[i];
        for (let j = 0; j < x.length; j++) sum += layer.w[i][j] * x[j];
        next[i] = layer.relu ? Math.max(0, sum) : sum;
      }}
      x = next;
    }}
    return x[0] > 0;
  }}

  function extractFeatures(game) {{
    const active = game.pipes.filter((p) => p.x >= CLEARANCE_X);
    const p1 = active[0] || null;
    const p2 = active[1] || null;

    let dyGap, dxPipe, dyNextGap;
    if (!p1) {{
      dyGap = (DEFAULT_Y - game.birdY) / FP_SCALE;
      dxPipe = 1.2;
      dyNextGap = 0.0;
    }} else {{
      dyGap = (p1.gapY - game.birdY) / FP_SCALE;
      dxPipe = (p1.x + PIPE_HALF_W) / FP_SCALE;
      dyNextGap = p2 ? (p2.gapY - p1.gapY) / FP_SCALE : 0.0;
    }}

    return [dyGap, game.birdVy / FP_SCALE, dxPipe, dyNextGap];
  }}

  function triggerFlap() {{
    window.dispatchEvent(new KeyboardEvent("keydown", {{ code: "Space", key: " ", bubbles: true }}));
    window.dispatchEvent(new KeyboardEvent("keyup", {{ code: "Space", key: " ", bubbles: true }}));
  }}

  let lastStep = -1;
  let rafId = null;

  function loop() {{
    const game = window.__flappy;
    if (game && game.currentState === "play" && game.playStep !== lastStep) {{
      lastStep = game.playStep;
      if (shouldFlap(extractFeatures(game))) {{
        triggerFlap();
      }}
    }}
    rafId = requestAnimationFrame(loop);
  }}

  window.__stopFlappyAI = () => cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(loop);
  console.log("[FlappyAI] Attached ({label}, {model.active_params()} params). Run window.__stopFlappyAI() to stop.");
}})();
"""


def main() -> None:
    if not BASE_POLICY_PATH.exists():
        raise FileNotFoundError(f"Missing {BASE_POLICY_PATH}. Run `python train.py` first.")

    model = load_checkpoint(BASE_POLICY_PATH)
    BASE_AGENT_JS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASE_AGENT_JS_PATH.write_text(export_browser_agent_js(model, label="base"), encoding="utf-8")
    print(f"[Export] Base agent ({model.active_params()} params) -> {BASE_AGENT_JS_PATH}")


if __name__ == "__main__":
    main()