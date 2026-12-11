# Session Summary — Metagame PPO & Act 1 Combat Diagnostics

Date: 2026-12-11
State: committed and pushed as `2cd4c84` (branch `main`, `origin/main`)
Scope: metagame decision-network redesign, PPO training pipeline, combat
distribution experiments, and Act 1 boss diagnostics.

---

## 1. Goals and locked decisions

Starting point: the legacy v2 metagame agent (afterstate value network + replay
buffer + ε-greedy, schema v2) reached 14.08 mean floors on 50 seeds, with a 2%
"boss reach" that was later found to be a metric bug.

Locked in discussion:

- Replace the value learner with **PPO over a candidate-scoring policy**
  (on-policy, no replay buffer, no target network).
- **Reward v3**: floor completion **1 / 5 / 50** (normal / elite / boss),
  run win +100, death −50, **potential-based HP shaping κ = 5**, training-side
  reward scale ×0.02.
- Best checkpoint by **greedy evaluation on fixed held-out seeds**, never by
  episode count.
- Keep combat and metagame as separate frozen policies (staged training).

---

## 2. Implementation delivered

| Piece | Location |
|---|---|
| State + candidate encoding (schema v3): 933-dim state, `[64 × 47]` candidate matrix + mask, deck stats | `sts2_env/metagame_observation.py` |
| Reward v3 composition + floor-completion gating | `sts2_env/metagame_reward.py` |
| Gymnasium full-run env, VecEnv factory, policy evaluation | `sts2_env/metagame_env.py` |
| Candidate-scoring MaskablePPO policy (1,019,650 params at 512/256/256), greedy agent, metadata | `sts2_env/metagame_ppo.py` |
| Best-checkpoint callback, early stop, eval metrics CSV | `sts2_env/metagame_ppo_training.py` |
| Training CLI | `scripts/train_metagame_ppo.py` |
| Shared-seed + paired eval CLI | `scripts/evaluate_metagame_ppo.py` |
| Checkpoint learning-curve eval CLI | `scripts/evaluate_metagame_checkpoints.py` |
| Headless combat curriculum trainer | `scripts/train_combat.py` |
| Full-run-like combat profile (relics + HP) | `sts2_env/gym_env/combat_profiles.py` |
| Tests | `tests/test_metagame_ppo.py`, `tests/test_combat_profiles.py` |

Combat env/rl_training additions: `profile="basic|full_run"`, `--profile` /
`--acts` in the trainer, `deck_override` / `relics_override`, and a
`combat_seed_offset` option (same fight, different shuffle) for diagnostics.

Legacy v2 modules and checkpoints remain available as the baseline.

---

## 3. Training runs and results

### 3.1 Sparse combat, full curriculum

Sparse reward: +100 win, −100 death, −1/turn (no damage/block/HP terms).
MaskablePPO 256×256, 8 envs × 128, batch 256, ent_coef 0.01, 900,096 steps.

| Stage | Win rate | Target | Status |
|---|---:|---:|---|
| Acts 1/4 | 83.0% | 65% | passed |
| Act 2 | 63.0% | 55% | passed (dense: 57%) |
| Act 3 | 23.0% | 45% | missed (dense: 20%) |

Artifact: `models/combat_maskable_ppo_ironclad_sparse_full.zip`.

### 3.2 Metagame PPO with frozen sparse combat

30k-decision budget, 8 workers, eval every 3k on 25 seeds, best at 6k; early
stopped at 21k. Best 25-seed eval: 15.88 floors, 84% boss reach.

Shared-seed evaluation (100 seeds):

| Policy | Mean floor | Act 1 boss reached | Boss beaten (floor>16) | Return |
|---|---:|---:|---:|---:|
| PPO v3 | 14.47 | 72% | 9% | −35.1 |
| Legacy v2 | 14.04 | 55%* | 3% | −33.8 |
| Random | 10.62 | 17% | 0% | −44.3 |

Paired floors: PPO vs random +3.85 [2.91, 4.76]; PPO vs legacy +0.43
[−0.46, 1.32]. The gain is concentrated in boss reach; the mean-floor metric
saturates at the Act 1 boss (16).

\* The legacy v2 `boss_reached` flag is buggy. `_play_run_episode` captured
`manager._current_room_type` before `take_action`, and `_enter_map_choice()`
never clears it, so elite/boss rewards and the boss flag used the *previous*
room type. The old 2% "boss reach" counted won boss fights; by floor (≥16),
v2 reaches the Act 1 boss in 55% of runs. v3 resolves the room from the move
result.

### 3.3 Longer-run checkpoint curve (60k decisions)

The first run saved only its best checkpoint, so a second 60k run retained
every 3k checkpoint and evaluated all 20 on 100 seeds:

| Group | Mean floor | Boss reach | Return |
|---|---:|---:|---:|
| Early (3–27k) | 14.36 | 65.7% | −34.5 |
| Late (33–60k) | 15.04 | 69.9% | −30.4 |

Late vs early **+0.69 floors** (CI −0.04…1.47); late-plateau subset +0.79
(+0.08…1.52). Best single checkpoint 33k (15.30); 33k vs 60k +0.10.
Act-level: late Act 1 completion 17.1% (171/1000) vs early 10.1% (91/900);
Act 2 4/2000; Act 3 0/2000.

Conclusion: longer runs help modestly and plateau at ~33–60k; the earlier
"best at 6k" was a 25-seed selection artifact (~0.8 floors). Promoted
checkpoint: `models/metagame_ppo_sparse_combat_best.zip` (33k).

### 3.4 Stability sweep (45k × 3 configs)

Configs: `lr1e4_kl` (1e-4, target_kl 0.02); `kl_ent` (3e-4, KL 0.02, entropy
0.02, 3 epochs); `combined` (1e-4, KL 0.02, entropy 0.02, 3 epochs, 256×8,
batch 512). Held-out 100 seeds (20361212+):

| Checkpoint | Floors | Boss reach | Act 1 won | Return |
|---|---:|---:|---:|---:|
| Baseline 33k | 14.87 | 68% | 15/100 | −31.5 |
| `kl_ent` 36k | 14.79 | 68% | 19/100 | −30.1 |
| `combined` 39k | 14.99 | 66% | 16/100 | −31.0 |
| `lr1e4_kl` 45k | 14.66 | 65% | 17/100 | −30.9 |
| Baseline 60k | 14.75 | 68% | 14/100 | −32.1 |

Paired vs baseline 33k: all within ±0.21 floors, CIs include zero. Lower LR +
KL smooths the training curve but does not raise the plateau; higher entropy
and larger rollouts do not help. **Metagame hyperparameter tuning is done.**

### 3.5 Full-run-like combat training (relics + HP)

`combat_profiles.py` samples starter + 0–4 character-appropriate relics and
starting HP (weak 95–100%, normal 85–100%, elite 70–95%, boss 60–90%).
Potions were deferred: the 217-dim combat observation does not encode potion
identity (a 6-dim extension is the follow-up).

Act 1 only, sparse reward, 1M steps, 256×256. Stage eval: 84.0% overall,
5.0 turns, 31.7 damage taken.
Artifact: `models/combat_maskable_ppo_ironclad_act1_fullrun_sparse.zip`.

Head-to-head on the full-run distribution (100 games/type, same seeds):

| Model | Weak | Normal | Elite | Boss |
|---|---:|---:|---:|---:|
| Act-1 sparse (basic) | 100% | 100% | 65% | 4% |
| Sparse full curriculum | 100% | 100% | 67% | **9%** |
| New Act-1 full-run | 100% | 100% | 64% | 6% |

No improvement: relics/HP training did not move the Act 1 boss wall.

### 3.6 Metagame retrain with the new combat model (option 3)

60k decisions, save-all, 50-seed selection, 100-seed held-out:

| Checkpoint | Floors | Boss reach | Act 1 won | Return |
|---|---:|---:|---:|---:|
| New 36k | 14.98 | 74% | 12/100 | −33.1 |
| New 33k | 14.78 | 69% | 11/100 | −34.0 |
| Baseline 33k | 14.87 | 68% | 15/100 | −31.5 |

Paired (new 36k vs baseline 33k): **+0.11 floors** (CI −0.88…1.14). No
improvement. Neither the distribution change nor the retrained metagame moved
Act 1 outcomes.

---

## 4. Act 1 boss diagnostics

### 4.1 Best-of-K oracle (100 fights, full-run profile)

Take 0 greedy; takes 1–7 stochastic actions + 10% random exploration +
different combat RNG seed:

| Model | Greedy | Any of 8 | HP on greedy win | HP on best win |
|---|---:|---:|---:|---:|
| Sparse full curriculum | 9% | 21% | 1.8 | 19.1 |
| Act-1 full-run | 6% | 19% | 1.3 | 18.3 |
| Act-1 sparse (basic) | 4% | 17% | 0.9 | 19.9 |

### 4.2 Attribution (full-curriculum model)

| Mode | Greedy | Any of 8 |
|---|---:|---:|
| Action sampling, fixed RNG | 9% | **11%** |
| Greedy, varied RNG | 9% | **22%** |

**The best-of-8 gain is draw luck, not better play.** Action-space exploration
barely helps; different shuffles do. The policy is near its action ceiling for
this observation/policy class; search/distillation is not a useful path.

### 4.3 Strong-deck control

Curated 18-card all-upgraded Act 1 deck + four strong relics, same fights:

| Model | Generated decks | Strong deck |
|---|---:|---:|
| Sparse full curriculum | 9% | **32%** |
| Act-1 full-run | 6% | **19%** |

Per boss (full-curriculum, strong deck): Ceremonial Beast 14/34 (41%), Vantom
12/33 (36%), The Kin 6/33 (18%). The Kin remains the hardest.

**Conclusion: deck quality is the largest controllable limiter.** Action
search does not help; training/evaluation should use actual metagame-built
boss states (or a recalibrated Act 1 boss deck generator).

---

## 5. Key caveats and observations

- Mean floor saturates at 16 once a run reaches the Act 1 boss; use Act 1
  completion, boss reach, and return as progression metrics.
- Legacy v2 elite/boss rewards and boss-reach metric used the previous room
  type (bug); floors are the fair cross-version comparison.
- Map generation on `RunManager` reset (~250 ms/episode) dominates throughput,
  not the policy. A 30k-decision run is ~10–20 min; a 60k curve ~18 min.
- Training is deterministic given the seed: the 60k curve rerun reproduced the
  25-seed evaluation values exactly.
- 25-seed checkpoint selection is noisy (~0.8 floors); select on 50–100 seeds
  or save all checkpoints and re-evaluate.
- Potions are not trained because the combat observation lacks potion
  identity; relics are present but not explicitly encoded (effects are visible
  through powers/energy/state).
- No run has won; Act 2/3 bosses remain 0%. Act 1 is the current focus.

---

## 6. Reproduction commands

```bash
# Sparse combat curriculum
uv run python scripts/train_combat.py --reward sparse \
  --steps-per-stage 300000 --n-envs 8 \
  --output models/combat_maskable_ppo_ironclad_sparse_full

# Act 1 full-run-like combat
uv run python scripts/train_combat.py --reward sparse --profile full_run --acts 1 \
  --steps-per-stage 1000000 --n-envs 8 \
  --output models/combat_maskable_ppo_ironclad_act1_fullrun_sparse

# Metagame PPO with a frozen combat model
uv run python scripts/train_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad_sparse_full.zip \
  --combat-device cpu --total-steps 60000 --n-envs 8 \
  --eval-every-steps 3000 --eval-episodes 25 --patience 100 --save-all-evals \
  --output models/metagame_ppo_sparse_combat_curve \
  --log-dir models/metagame_ppo_sparse_combat_curve_logs

# Checkpoint curve / shared-seed paired evaluation
uv run python scripts/evaluate_metagame_checkpoints.py \
  --combat-model models/combat_maskable_ppo_ironclad_sparse_full.zip \
  --checkpoints 'models/metagame_ppo_sparse_combat_curve_step*.zip' \
  --episodes 100 --output models/metagame_ppo_sparse_combat_curve_100.csv

uv run python scripts/evaluate_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad_sparse_full.zip \
  --model models/metagame_ppo_sparse_combat_best.zip \
  --legacy-model models/metagame_state_value_best.pt \
  --random-baseline --episodes 100
```

---

## 7. Verification and repository state

- Full test suite: **4,956 passed** (7m49s) at the implementation stage;
  after the final combat-env additions, 141 targeted tests passed
  (`test_combat_profiles`, `test_gym_env`, `test_rl_training`,
  `test_agent_runner_noncombat_policy`, `test_run_env`).
- Commit `2cd4c84` — "Metagame PPO stack, full-run combat profiles, and Act 1
  diagnostics" — 82 files, 29,908 insertions; pushed to `origin/main`.
- Model weights (`*.zip`, `*.pt`) are gitignored; JSON metadata, CSVs, and
  plots are committed.
- Main result artifacts: `models/act1_fullrun_comparison.csv`,
  `models/act1_boss_best_of_k.csv`,
  `models/metagame_ppo_sparse_combat_curve_100.csv`,
  `models/metagame_sweep_holdout_100.csv`,
  `models/metagame_act1_fullrun_holdout_100.csv`.

---

## 8. Recommended next steps

1. **Collect actual metagame-built Act 1 boss states** (deck, relics, HP,
   encounter) from full runs and train/evaluate on that distribution, or
   recalibrate the Act 1 boss deck generator from the collected statistics.
   The strong-deck control (9% → 32%) shows this is the largest lever.
2. **Add potion identity (6 dims) and relic features** to the combat
   observation, then include potions in training. This removes the deliberate
   v1 deferral.
3. **The Kin** is the hardest boss (18% with a strong deck, 0% for the new
   model); inspect its mechanics/intents for parity or winnability issues.
4. After Act 1 is reliable, extend the same pipeline to Acts 2/3 bosses
   (currently 0% with metagame-built decks) and only then extend the
   full-run/endgame scope.
5. Bridge integration for v3 PPO checkpoints (Step 3) remains pending; the
   legacy bridge path still loads v2 value models.
