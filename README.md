# STS2 RL Agent

A reinforcement learning agent for **Slay the Spire 2**, built on a high-performance headless combat simulator and a Gymnasium training environment. Includes a C# bridge mod for connecting the trained agent to the real game.

See [TRAINING_PLAN.md](TRAINING_PLAN.md) for the combined Combat AI and metagame training plan and current implementation status.

## Architecture

```
+-----------------------------------------------------------------------+
|  Headless Python Simulator (sts2_env/)                                |
|                                                                       |
|  +----------------+  +----------------+  +---------------------------+|
|  | Core Engine    |  | Game Content   |  | Gym Environments          ||
|  | combat.py      |  | 577 cards      |  | combat_env.py  (single)  ||
|  | creature.py    |  | 260 powers     |  | run_env.py     (full run)||
|  | hooks.py       |  | 121 monsters   |  | observation.py (217-dim) ||
|  | damage.py      |  | 290 relics     |  | action_space.py(115/157)  ||
|  | rng.py         |  | 63 potions     |  | reward.py                ||
|  +-------+--------+  +-------+--------+  +-----------+--------------+|
|          |                    |                        |              |
|          +--------------------+------------------------+              |
+-----------------------------------------------------------------------+
           |                                             |
           v                                             v
+---------------------+                  +--------------------------+
| Decision system      |                  | Bridge to Real Game      |
| gym_env/             |                  | bridge_mod/ (C#/Godot)|
| future evolutionary  |------actions---->| agent_runner.py (Python) |
| neural network       |                  | TCP JSON protocol        |
+---------------------+                  +--------------------------+
```

## Project Stats

| Metric | Value |
|--------|-------|
| Source files | 133 Python + C# |
| Lines of code | ~50,000 |
| Test functions | 408 |
| Cards implemented | 577 |
| Powers implemented | 260 |
| Monsters implemented | 121 |
| Relics implemented | 290 |
| Potions implemented | 63 |
| Playable characters | 5 (Ironclad, Silent, Defect, Necrobinder, Regent) |
| Simulation speed | ~1,200 combats/sec, ~28,000 steps/sec |
| Combat win rate | Not tracked while the new decision system is being designed |

## Quick Start

### Prerequisites

- **Python 3.11+** (3.12 recommended)
- **pip** (included with Python)
- For real-game bridge: .NET 9 SDK, Godot 4.5.1 Mono, Slay the Spire 2 (Steam)

### Install

```bash
git clone <repo-url>
cd sts2-rl-agent

# Core simulator only
pip install -e .

# With dev dependencies (pytest)
pip install -e ".[dev]"
```

Training uses `uv` and keeps GPU builds opt-in so the same lockfile works on
CPU-only and AMD machines:

```bash
# AMD GPU (ROCm 7.2 wheels for torch + triton)
uv sync --extra dev --extra rl --extra rocm

# CPU-only PyTorch wheels
uv sync --extra dev --extra rl --extra cpu

# Default PyPI torch (CUDA on Linux, CPU on macOS/Windows)
uv sync --extra dev --extra rl
```

Verify the AMD build with:

```bash
uv run python -c "import torch; print(torch.version.hip, torch.cuda.is_available())"
```

### Compare Combat Heuristics

Install the notebook dependency and open [`combat_heuristics.ipynb`](combat_heuristics.ipynb)
in Jupyter or VS Code:

```bash
uv sync --extra notebook
```

The notebook runs one fixed encounter 1000 times with the same randomly
generated seed list for `block_first`, `attack_first`, and
`block_without_wasting`, then plots horizontal, color-coded boxplots of
cumulative player HP loss.

### Run Benchmark

Measure simulation throughput with random actions:

```bash
python scripts/benchmark.py
python scripts/benchmark.py --episodes 400 --n-envs 8  # one worker process per env
```

Expected output on a modern CPU (single process):

```
Environments:   1
Episodes:       1000
Total steps:    22051
Time:           5.00s
Episodes/sec:   200
Steps/sec:      4414
Avg steps/ep:   22.1
Win rate:       30.0%
Wins: 300, Losses: 700, Truncated: 0
```

### Play a Full Run in the Terminal

Start from the opening event, choose map nodes, fight combats, collect rewards,
and continue the run from the command line:

```bash
python -m sts2_env.cli.play_run
```

Useful options:

```bash
python -m sts2_env.cli.play_run --character Silent --seed 123 --ascension 0
```

Without `--character`, the CLI asks you to pick a character first. Inside the
game, enter the number beside an action. Shortcuts: `a` takes the first listed
action, `c` confirms or skips, and `q` quits.

### Play a Full Run in the Browser

Run the local web UI:

```bash
python -m sts2_env.web.play_run --port 8765
```

Then open <http://127.0.0.1:8765/>. The browser UI uses the same `RunManager`
logic as the terminal version, but presents the run as clickable screens for
map, combat, events, rewards, shop, rest sites, treasure, and boss relics.

### Connect to Real Game

1. Build and install the bridge mod (see [docs/MOD_BUILD_GUIDE.md](docs/MOD_BUILD_GUIDE.md))
2. Start Slay the Spire 2
3. Run the bridge client. Without model paths, combat uses random legal actions
   and non-combat decisions use the existing heuristics:

```bash
python -m sts2_env.bridge.agent_runner --verbose
```

### Train the Combat Curriculum (headless)

The notebook curriculum (Acts `1/4 → 2 → 3`, MaskablePPO, fixed-seed stage
evaluation) is also available as a script:

```bash
# Sparse reward: +100 win, -100 death, -1/turn (no damage/block terms).
python scripts/train_combat.py --reward sparse \
  --steps-per-stage 300000 --n-envs 8 \
  --output models/combat_maskable_ppo_ironclad_sparse_full
```

`--reward dense` reproduces the notebook shaping. Gate outcomes are recorded
in metadata; by default the script continues through all stages so the
resulting policy covers every act (`--stop-on-gate` restores the notebook's
stop-on-miss behavior). Checkpoints are saved after each stage and can be
resumed with `--continue-from <model stem>`.

`--profile full_run` trains on full-run-like states: sampled relics (starter
plus 0–4 act-appropriate relics) and partially depleted starting HP. This
addresses the distribution shift between generated training decks and
metagame-built runs. Potions are not sampled yet because the combat
observation does not encode potion identity (planned as a 6-dim observation
extension). `--acts 1` runs a single Act 1 stage, e.g.:

```bash
python scripts/train_combat.py --reward sparse --profile full_run --acts 1 \
  --steps-per-stage 1000000 --n-envs 8 \
  --output models/combat_maskable_ppo_ironclad_act1_fullrun_sparse
```

### Train the Metagame Model

The metagame state-value network scores simulated destination states for map,
card, shop, event, rest-site, and relic choices. Train it after training a
combat policy; the supplied combat policy remains frozen for every training
run:

```bash
uv sync --extra rl   # or --extra rocm on AMD, --extra cpu for CPU-only
python scripts/train_metagame.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip \
  --episodes 1000 \
  --checkpoint-every 50 \
  --eval-episodes 20 \
  --output models/metagame_state_value.pt
```

`--checkpoint-every` writes an intermediate checkpoint so a long run can be
resumed after a crash, and `--eval-episodes` runs greedy evaluation on seeds
disjoint from training (`--eval-seed-offset`, default `100000`). Progress is
also written to a CSV next to the checkpoint (`models/metagame_state_value.csv`)
with `train` and `eval` rows.

For an initial baseline, pass `--combat-heuristic attack_first` instead of
`--combat-model`. Reward shaping terms are configurable with `--reward-floor`,
`--reward-elite`, `--reward-boss`, `--reward-win`, and `--reward-death`;
`--max-decisions` (default 2000) ends pathological runs that never leave a
choice screen.

Compare a trained selection model against a random baseline on the same seeds:

```bash
python scripts/evaluate_metagame.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip \
  --metagame-model models/metagame_state_value.pt \
  --random-baseline \
  --episodes 50 \
  --output models/metagame_eval.csv
```

This reports win rate, mean floor, boss-reached rate, mean return, and mean
decisions per policy. To play the real game with both models:

```bash
python -m sts2_env.bridge.agent_runner \
  --combat-model models/combat_maskable_ppo_ironclad.zip \
  --metagame-model models/metagame_state_value.pt \
  --verbose
```

The simulator currently runs through its three implemented acts and does not
model a Heart encounter. Metagame checkpoints include their feature schema and
training settings; incompatible card/relic catalogs are rejected at load time.

### Train the PPO Metagame Policy (v3)

The v3 metagame policy is a MaskablePPO actor-critic that scores legal
candidate actions from structured features (action kind, price, card metadata,
map room type) plus deck summary statistics. It replaces the legacy
afterstate-value network above; the v2 checkpoints remain usable for paired
comparisons. See [docs/METAGAME_ADJUSTMENT_PLAN.md](docs/METAGAME_ADJUSTMENT_PLAN.md)
for the design and reward composition.

```bash
# Train with the best checkpoint selected by greedy evaluation.
python scripts/train_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip \
  --total-steps 30000 --n-envs 8 \
  --eval-episodes 25 \
  --output models/metagame_ppo_ironclad \
  --log-dir models/metagame_ppo_ironclad_logs
```

The callback keeps the checkpoint with the best greedy mean floor over fixed
held-out seeds, writes evaluation rows next to the archive
(`models/metagame_ppo_ironclad.csv`), and stops training after `--patience`
evaluations without improvement. Reward weights: floor completion 1 / elite 5
/ boss 50, run win +100, death −50, and potential-based HP shaping with
κ=5; `--reward-scale` (default 0.02) applies to training rewards only.

```bash
# Shared-seed comparison: PPO vs legacy v2 checkpoint vs random.
python scripts/evaluate_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip \
  --model models/metagame_ppo_ironclad.zip \
  --legacy-model models/metagame_state_value_best.pt \
  --random-baseline --episodes 100 \
  --output models/metagame_eval_ppo_100.csv \
  --summary-output models/metagame_eval_ppo_summary.csv
```

This prints a paired floor comparison against the random baseline (wins /
ties / losses, mean difference, bootstrap 95% CI) in addition to the summary
table. Bridge integration for v3 PPO checkpoints is a later step; the
`--metagame-model` bridge flag still loads v2 value-network checkpoints.


## Project Structure

```
sts2-rl-agent/
|-- pyproject.toml                 # Package config, dependencies
|-- scripts/
|   |-- benchmark.py               # Throughput benchmark
|   +-- benchmark.py              # Throughput benchmark
|
|-- sts2_env/                      # Python package (headless simulator)
|   |-- core/                      # Combat engine
|   |   |-- combat.py              # CombatState (turn flow, card play)
|   |   |-- creature.py            # Creature (HP, block, powers)
|   |   |-- hooks.py               # Central hook dispatch (~25 hooks)
|   |   |-- damage.py              # Damage/block calculation pipelines
|   |   |-- enums.py               # CardId, PowerId, IntentType, etc.
|   |   |-- constants.py           # Game constants from decompiled source
|   |   +-- rng.py                 # Seeded RNG
|   |
|   |-- cards/                     # Card definitions (577 cards)
|   |   |-- base.py                # CardInstance class
|   |   |-- effects.py             # 12 composable effect primitives
|   |   |-- registry.py            # Card ID -> effect dispatch
|   |   |-- ironclad.py            # Ironclad cards
|   |   |-- silent.py              # Silent cards
|   |   |-- defect.py              # Defect cards
|   |   |-- necrobinder.py         # Necrobinder cards
|   |   |-- regent.py              # Regent cards
|   |   |-- colorless.py           # Colorless cards
|   |   +-- status.py              # Status/Curse cards
|   |
|   |-- powers/                    # Status effects (260 powers)
|   |   |-- base.py                # PowerInstance base class
|   |   |-- common.py              # Core powers (Strength, Vulnerable, etc.)
|   |   |-- damage_modifiers.py    # Damage pipeline hooks
|   |   |-- block_modifiers.py     # Block pipeline hooks
|   |   |-- card_play_effects.py   # On-card-play triggers
|   |   |-- damage_reactions.py    # Thorns, reactive powers
|   |   |-- duration.py            # Tick-down / duration powers
|   |   |-- turn_effects.py        # Start/end of turn triggers
|   |   +-- monster.py             # Monster-specific powers
|   |
|   |-- monsters/                  # Monster AI (121 monsters)
|   |   |-- state_machine.py       # MoveState, RandomBranch, ConditionalBranch
|   |   |-- intents.py             # Intent types
|   |   |-- act1_weak.py           # Act 1 weak encounters
|   |   |-- act1.py                # Act 1 monsters
|   |   |-- act2.py                # Act 2 monsters
|   |   |-- act3.py                # Act 3 monsters
|   |   +-- act4.py                # Act 4 monsters
|   |
|   |-- relics/                    # Relic effects (290 relics)
|   |-- potions/                   # Potion effects (63 potions)
|   |-- orbs/                      # Orb mechanics (Defect)
|   |-- characters/                # Character starting states
|   |-- encounters/                # Encounter definitions (88 encounters)
|   |-- events/                    # Event decision trees (68 events)
|   |-- map/                       # Map generation algorithm
|   |-- run/                       # Full-run state management
|   |   |-- run_manager.py         # Run loop (map -> room -> rewards)
|   |   |-- run_state.py           # Persistent run state
|   |   |-- rewards.py             # Card/gold/potion rewards
|   |   |-- shop.py                # Shop system
|   |   |-- rest_site.py           # Rest site (heal/upgrade)
|   |   +-- events.py              # Event handler
|   |
|   |-- gym_env/                   # Gymnasium environments
|   |   |-- combat_env.py          # Single-combat env (Discrete(115))
|   |   |-- run_env.py             # Full-run env (Discrete(157))
|   |   |-- observation.py         # State -> 217-dim float32 vector
|   |   |-- action_space.py        # Action encoding + masking
|   |   +-- reward.py              # Reward shaping
|   |
|   |-- metagame.py                # v2 state-value model and destination-state evaluator
|   |-- metagame_training.py       # v2 full-run training with frozen combat policy
|   |-- metagame_observation.py    # v3 state + candidate feature encoding
|   |-- metagame_reward.py         # v3 floor/HP/terminal reward composition
|   |-- metagame_env.py            # v3 Gymnasium run env and policy evaluation
|   |-- metagame_ppo.py            # v3 candidate-scoring MaskablePPO policy
|   |-- metagame_ppo_training.py   # v3 eval-based checkpoint callback / early stop
|   |
|   +-- bridge/                    # Real-game connection
|       |-- client.py              # TCP client
|       |-- protocol.py            # Message types, phases
|       |-- state_adapter.py       # Game JSON -> observation vector
|       +-- agent_runner.py        # Main agent loop
|
|-- bridge_mod/                    # C# Bridge Mod (Godot project)
|   |-- STS2BridgeMod.csproj       # Build config (Godot.NET.Sdk/4.5.1)
|   |-- MainFile.cs                # Entry point, Harmony patches
|   |-- BridgeServer.cs            # TCP server
|   |-- RlAutoSlayer.cs            # AutoSlay-based automation
|   |-- RlCombatHandler.cs         # Combat decision handler
|   |-- RlMapHandler.cs            # Map navigation handler
|   |-- RlCardSelector.cs          # Card selection handler
|   +-- RlCardRewardScreenHandler.cs
|
|-- tests/                         # 131 test files, 4,956 test functions
|-- docs/                          # Documentation
|   |-- GAME_BRIDGE_REFERENCE.md   # Bridge architecture and protocol
|   |-- AUTOSLAY_BRIDGE.md         # AutoSlay-based bridge design
|   |-- GAME_SYSTEMS_REFERENCE.md  # Game mechanics reference
|   |-- CARDS_REFERENCE.md         # All 577 cards
|   |-- POWERS_REFERENCE.md        # All 260 powers
|   |-- MONSTERS_REFERENCE.md      # All 121 monsters
|   +-- RELICS_REFERENCE.md        # All 290 relics
|
|-- RESEARCH.md                    # Research notes and prior work
+-- DECOMPILED_ARCHITECTURE.md     # Decompiled C# architecture analysis
```

## Game Content Coverage

| Content Type | Game Total | Implemented | Coverage |
|-------------|-----------|-------------|----------|
| Cards | 577 | 577 | 100% |
| Powers (status effects) | 260 | 260 | 100% |
| Monsters | 121 | 121 | 100% |
| Relics | 290 | 290 | 100% |
| Potions | 63 | 63 | 100% |
| Encounters | 88 | 88 | 100% |
| Events | 68 | 68 | 100% |
| Characters | 5 + 2 | 5 | 100% (playable) |
| Acts | 4 | 4 | 100% |

## How It Works

### Two-Phase Approach

Following lessons from the STS1 RL community, this project uses a two-phase strategy:

1. **Headless Simulator**: A pure-Python reimplementation of STS2 combat and run mechanics, verified against the decompiled C# source. Runs at ~1,200 combats/second and exposes Gymnasium environments for future decision systems.

2. **Bridge Mod** (for validation): A C# mod that hooks into the real game via Harmony, exposes state over TCP, and injects agent decisions. Includes 5-10x speed patches for faster real-game evaluation.

### Decision-system interface

- **Invalid action masking**: Each step, the environment provides a boolean mask indicating which actions are legal (playable cards, valid targets).
- **Observation**: 217-dimensional float32 vector encoding player state, hand cards, pile summaries, and enemy state (each enemy carries up to 3 intent slots of 8 features: one-hot type (6 types incl. Heal) + damage + hits)
- **Action space**: Discrete(115) for combat (end turn + cards + targets + potions), Discrete(157) for full run

### Reward Design

**Combat environment:**
- Win: +1.0
- Loss: -1.0
- HP loss: small negative penalty (encourages efficient play)

**Full-run environment:**
- Win the run: +1.0
- Death: -1.0
- Optional shaping: small bonuses for floor progression and act completion

## Documentation

| Document | Description |
|----------|-------------|
| [README.md](README.md) | This file |
| [RESEARCH.md](RESEARCH.md) | Research notes, prior work, algorithm selection |
| [DECOMPILED_ARCHITECTURE.md](DECOMPILED_ARCHITECTURE.md) | Decompiled C# analysis for simulator |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guide, dev setup, adding content |
| [docs/SIMULATOR_ARCHITECTURE.md](docs/SIMULATOR_ARCHITECTURE.md) | Python simulator internal architecture |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | TCP bridge communication protocol |
| [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Current known issues and limitations |
| [docs/MOD_BUILD_GUIDE.md](docs/MOD_BUILD_GUIDE.md) | How to build and install the bridge mod |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common problems and solutions |
| [docs/GAME_BRIDGE_REFERENCE.md](docs/GAME_BRIDGE_REFERENCE.md) | Bridge architecture and design notes |
| [docs/AUTOSLAY_BRIDGE.md](docs/AUTOSLAY_BRIDGE.md) | AutoSlay-based bridge design |
| [docs/GAME_SYSTEMS_REFERENCE.md](docs/GAME_SYSTEMS_REFERENCE.md) | Game mechanics reference |

## License

This project is for research and educational purposes. Slay the Spire 2 is the property of Mega Crit Games.

## Acknowledgments

- [decapitate-the-spire](https://github.com/jahabrewer/decapitate-the-spire) -- STS1 headless simulator, architectural inspiration
- [spire-codex](https://github.com/ptrlrd/spire-codex) -- STS2 data extraction pipeline
- [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) -- STS1 game bridge protocol design
- [BaseLib-StS2](https://github.com/Alchyr/BaseLib-StS2) -- STS2 mod framework
