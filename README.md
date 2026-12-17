# FlappyAI

An AI policy that plays [flappybird.io](https://flappybird.io) with **100% accuracy** (0 crashes across 100,000+ pipes).

First, it trains a normal neural network until it never crashes. Then, it cuts away unused weights until only **7 weights** are left while still keeping 100% accuracy. Finally, it exports a single JavaScript file you can paste into Chrome to watch the AI play live.

---

## Results

| Model | Active Weights | Crashes (100,000+ pipes) |
| :--- | :---: | :---: |
| **Base Model** (`policy.pt`) | 1,249 | 0 |
| **Pruned Model** (`pruned_policy.pt`) | **7** | 0 |
| **Simplified Formula** | **2** | 0 |

After pruning, the AI only needs two numbers to play perfectly: how far below the next pipe gap the bird is (`dy_gap`) and how fast the bird is moving up or down (`vy`).

---

## How It Works

1. **Exact Game Copy (`sim.py`):** A Python copy of the real `flappybird.io` physics (120 updates per second) so the AI trains on the exact same game it plays in the browser.
2. **Expert Data (`oracle.py`):** A rule-based expert plays the game with 0 crashes and saves 60,000 examples of good moves (`oracle_dataset.npz`).
3. **Training (`train.py`):** Trains a `4 → 32 → 32 → 1` neural network on GPU (CUDA) using those examples. If the AI crashes during testing, it collects more examples from where it failed and retrains until it clears 100,000+ pipes with 0 crashes.
4. **Pruning (`prune.py`):** Removes unused inputs, neurons, and individual weights. After every cut, it tests the AI across all CPU cores if it crashes even once, that cut is undone.
5. **Browser Export (`export_base.py`, `export_pruned.py`):** Converts the PyTorch model into a standalone JavaScript file that plays directly on `flappybird.io`.

---

## Project Files

```text
FlappyAI
├── config.py          # Game physics settings and training options
├── sim.py             # Python copy of the flappybird.io game
├── verify.py          # Tests the AI on 100,000+ pipes using all CPU cores
├── oracle.py          # Step 1: Creates training data -> artifacts/oracle_dataset.npz
├── train.py           # Step 2: Trains base AI -> artifacts/policy.pt
├── prune.py           # Step 3: Shrinks the AI -> artifacts/pruned_policy.pt
├── export_base.py     # Step 4a: Exports base AI -> artifacts/agent_base.js
├── export_pruned.py   # Step 4b: Exports pruned AI -> artifacts/agent_pruned.js
├── requirements.txt
└── artifacts/         # Saved datasets, models, and browser scripts
```

---

## Setup

### 1. Clone the repo and create a virtual environment

```bash
git clone https://github.com/shabish07/FlappyAI.git
cd <FlappyAI>
python -m venv .venv
```

Activate it:
* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
* **Linux / macOS:** `source .venv/bin/activate`

### 2. Install packages

**With an NVIDIA GPU (faster):**
```bash
pip install --upgrade pip
pip install numpy
pip install torch --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
```

**CPU only:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

Run each script in order:

```bash
# 1. Generate expert training data
python oracle.py

# 2. Train the base AI until it gets 0 crashes
python train.py

# 3. Export the base AI to JavaScript (optional)
python export_base.py

# 4. Prune the AI down to as few weights as possible
python prune.py

# 5. Export the pruned AI to JavaScript
python export_pruned.py
```

---

## How to Run the AI on `flappybird.io`

`flappybird.io` hides its game variables inside a private script. You only need to do this quick Chrome DevTools trick once so the AI can read the bird and pipe positions:

1. Open [https://flappybird.io](https://flappybird.io) and press **`F12`** to open DevTools.
2. Go to the **Sources** tab, press **`Ctrl+P`**, and open `index-*.js`.
3. Click the **`{}`** button at the bottom-left to format the code.
4. Press **`Ctrl+F`**, search for `composeSnapshot(`, and find the first line inside it (`const h = this.pipes.map...`).
5. Right-click that **line number** → click **Add conditional breakpoint...** → type this and press **Enter**:
   ```javascript
   (window.__flappy = this, false)
   ```
   *(Because it ends with `false`, the game will never pause, and Chrome remembers this even after you restart.)*
6. Switch to the **Console** tab, copy-paste everything from `artifacts/agent_pruned.js` (or `artifacts/agent_base.js`), and press **Enter**.
7. Click **TAP** (or press `Space`) to start the game. Run `window.__stopFlappyAI()` in the Console anytime to stop the AI.

---

## License

MIT
