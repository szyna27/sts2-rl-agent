# Metagame Decision Network — Adjustment Plan (PPO + reward v3)

Status: **Step 0 scaffolding implemented; training sweeps not run yet.**
Baseline is the current `main` state after commit `1b9ec35` and the artifacts
listed in [docs/TRAINING_REPORT.md](TRAINING_REPORT.md) (best checkpoint:
`models/metagame_state_value_1k.pt`, schema version 2). See
“Implementation status” in §7 for the files added.

Decisions locked in discussion:

- **Algorithm:** replace the custom afterstate-value learner with **PPO over a
  candidate-scoring policy** (on-policy, no replay buffer, no target network).
- **Reward v3:** floor-completion values **1 / 5 / 50** (normal / elite /
  boss), run win +100, death −50, **potential-based HP shaping κ = 5**,
  training-side reward scale ×0.02.
- **Measurement:** best checkpoint selected by periodic greedy evaluation on
  fixed seeds, never by episode count.

This document prepares the changes in the three requested areas — **size**,
**architecture**, **reward composition** — plus the training/evaluation loop
changes required to measure them honestly. Every proposal cites the evidence
that motivates it.

---

## 1. Baseline (what exists today)

| Component | Current state |
|---|---|
| Input encoding | 987-dim vector: 583 card counts (capped ÷10) + 297 relic one-hots + 10 numeric (hp_ratio, max_hp, gold, floor, act, act_floor, keys, ascension, upgrade_ratio, choice_selected_ratio) + 3 keys + 9 boss one-hots + 5 character + 9 phase + 7 room-type + **64 hashed candidate features** |
| Candidate action identity | SHA-256 of the action JSON → 8 of 64 features set to 1.0 (bucket collisions, no semantics) |
| Network | MLP `987 → 256 → 256 → 1` (ReLU), single state-value head, **318,977 params** |
| Selection | One-step lookahead: simulate each legal action on a private `RunManager` deepcopy, encode the afterstate, pick `argmax V` (ε-greedy during training) |
| Learner | Afterstate TD: `V(afterstate) ← r + γ·V(post-combat state)`, target network (sync every 100 updates), replay 20,000, batch 32, Adam 1e-3, smooth L1, grad clip 1.0, γ = 0.99, ε 1.0 → 0.05 over 10,000 decisions |
| Reward | `+1` per floor advanced, `+10` elite win, `+50` boss win, `+100` run win, `−50` death |
| Training defaults | 1,000 episodes, seed 20261112, hidden 256, ~0.7 s/episode (5k took ~57 min) |
| Best result (50 eval seeds) | mean floor **14.08** (random 10.40), boss reach **2%**, run win **0%**, mean return −33.5, ~34.8 decisions |

## 2. Diagnosis — what the evidence says

1. **Off-policy replay staleness.** The 5k-episode run peaked around episodes
   1,500–2,000 (mean return −34.20), then degraded steadily to −37.60 by
   episodes 4,501–5,000, while still training on a replay buffer dominated by
   older-policy transitions. The 1k checkpoint is "best" by accident of episode
   count, not by evaluation. On-policy PPO removes the staleness mechanism;
   eval-based checkpoint selection removes the selection accident.
2. **Terminal reward starvation.** With the frozen combat policy winning 0% of
   Act 2/3 boss fights (and ~4% of Act 1 bosses), `+50 boss win` and `+100 run
   win` essentially never fire during training. The only recurring learning
   signals are floors (+1) and death (−50). Card picks, shop, rest, relics and
   event choices are invisible except through delayed survival effects.
3. **HP is in the state but not in the reward.** `hp_ratio` is an input
   feature, but no reward term reflects HP changes, so the value of resting,
   healing events, or avoiding hard rooms must be learned indirectly through
   future death — the slowest possible channel. (Fixed by κ-shaping, §5.)
4. **Hashed candidate features are near-useless.** Two different actions
   collide freely in the 64-bucket hash, and no action semantics (kind, price,
   card/room metadata) are represented. (Fixed by candidate scoring, §4.)
5. **One-hot deck/relic blocks (880 of 987 dims) do not generalize.** No
   aggregate deck structure is encoded (cost curve, type mix, rarity mix) even
   though deck quality is the core metagame lever. (Partially fixed by deck
   stats, §4.2; embeddings deferred.)
6. **Rare-state coverage is thin.** Boss rooms are reached in ~2% of runs, so
   boss-adjacent states are rare in training data. On-policy entropy and a
   higher entropy coefficient help; the metric stays high-variance at 50 seeds,
   hence the 100-seed protocol (§7).
7. **High-variance targets at combat boundaries.** The map "move" decision
   bundles floor advance, combat outcome and possible death into a single
   transition (`r ∈ {+1, +5, −49, …}`). GAE (γ = 0.99, λ = 0.95) plus reward
   scaling distribute this signal better than one-step TD did.
8. **Combat-policy coupling.** The trained combat NN is statistically tied
   with simple heuristics on full runs, so reward weights tuned against one
   frozen combat policy may encode that policy's specific failure modes and
   will need revisiting when combat improves (§5.6).
9. **Per-candidate deepcopy cost.** Selection today deep-copies the whole
   `RunManager` once per candidate per decision. Pre-choice scoring (§4.1)
   removes that cost from the training/eval path; simulation remains available
   as an optional feature ablation.

## 3. Size adjustments

Principle: capacity is not the demonstrated bottleneck; size follows the
architecture. The PPO candidate scorer needs a state trunk plus per-candidate
heads, so the parameter budget rises from ~0.32M to ~1.02M — still trivially
fast on CPU (one batched forward per decision, dominated in wall time by frozen
combat simulation, not the network).

| Component | Recommended (Medium) | Small (sweep) |
|---|---|---|
| Shared state encoder `933 → 512 → 512` (LN + ReLU) | ~741k | `933 → 256 → 256` ≈ ~305k |
| Candidate encoder `47 → 256 → 256` (LN + ReLU) | ~79k | `47 → 128 → 128` ≈ ~23k |
| Candidate score head `[h_s ‖ h_a: 768] → 256 → 1` | ~197k | `[384] → 128 → 1` ≈ ~49k |
| Value head `512 → 1` (SB3 default) | ~0.5k | ~0.3k |
| **Total** | **~1.02M** | **~0.38M** |

- State vector: 583 cards + 297 relics + 20 numeric (§4.2) + 3 keys + 9 boss +
  5 character + 9 phase + 7 room = **933**.
- Candidate matrix: `[K = 64, d_cand = 47]`; illegal slots masked (§4.3).
  `K = 64` covers the measured worst case (17 options in a smith-card
  selection with an 18-card deck) plus deck-size growth in larger runs;
  a hard guard raises if a phase ever exceeds capacity.
- Deployment cost per decision: 1 state forward + ≤64 batched candidate
  forwards + ≤64 batched score-head forwards. Negligible next to a combat.
- Embedding tables for cards/relics (input ≈ 130 dims, ~0.6M total) remain a
  phase-3 research item: the only variant that generalizes across similar
  cards, but it needs more data and a second schema change.

## 4. Architecture adjustments

### 4.1 Candidate features (replace the 64-dim hash block)

Each legal action is described **pre-choice** from `get_available_actions()`
plus map/card metadata — no simulation required. `d_cand = 47`:

- **Action-kind one-hot (24):** `move`, `choose`, `confirm_choice`,
  `pick_card`, `skip_card`, `pick_card_bundle`, `reroll`, `sacrifice`,
  `pick_potion`, `skip_potion`, `pick_relic_reward`, `skip_relic`,
  `pick_boss_relic`, `buy_card`, `buy_relic`, `buy_potion`, `remove_card`,
  `leave_shop`, `rest_option`, `event_choice`, `collect`, `use_potion`,
  `divine_cell`, `other`.
- **Params (8):** price ÷ max(1, gold), option index ÷ (count − 1), heal
  fraction (0.3 for rest `HEAL`, else 0), upgraded flag, cost ÷ 3, selected
  flag (multi-select), rerolls ÷ 3, on-sale flag.
- **Card metadata (8):** rarity one-hot (common/uncommon/rare/other) and
  card-type one-hot (attack/skill/power/other). Zero for non-card candidates.
- **Map room-type one-hot (7):** room type of the candidate node; zero for
  non-move candidates.

Optional ablation (adds ~8 dims, reintroduces the deepcopy): simulated
post-state deltas — `Δhp_ratio`, `Δmax_hp ÷ 150`, `Δgold ÷ 1000`,
`Δdeck_size ÷ 40`, `Δrelic_count ÷ 20`, `Δupgrade_ratio`, `Δfloor ÷ 50`,
`Δact ÷ 3`.

### 4.2 Deck summary statistics (10 new numeric dims)

`deck_size ÷ 40`, `avg_cost ÷ 3`, `cost≥3 ratio`, attack / skill / power
ratios, common / uncommon / rare ratios, curse+status ratio. Card metadata is
available in both simulator and bridge paths (the encoder already hard-rejects
unknown card IDs).

### 4.3 Policy + value network

- Shared state trunk `933 → 512 → 512` (LayerNorm + ReLU; no dropout — small
  data regime).
- Per-candidate encoder `47 → 256 → 256`; score each slot as
  `MLP([h_s ‖ h_a_k]) → scalar logit`; **policy = softmax over unmasked
  slots** via `MaskablePPO` (action space `Discrete(64)`, mask from
  `get_available_actions()`).
- Value head `V(s) = Linear(h_s)` for GAE (the SB3 default single layer).
- Deployment policy: argmax over candidate logits (same greedy rule as today).
- No dueling/pairwise-ranking experiments in the baseline; revisit only if
  ranking quality stalls.

### 4.4 PPO training loop

| Setting | Default | Sweep | Why |
|---|---|---|---|
| Vectorized envs | 8 (`SubprocVecEnv`; one frozen combat per process) | 4 / 8 / 16 | Same pattern as combat training; seeds `seed + rank` |
| Rollout | `n_steps = 128` per env (≈1k decisions/update, ≈34 episodes) | 64 / 128 / 256 | ~30 decisions/episode |
| Epochs / batch | 4 / 256 | 3–10 / 128–512 | Standard PPO budget |
| Learning rate | 3e-4 | 1e-4 / 3e-4 / 1e-3 | 1e-3 drifted badly in the TD runs |
| γ / GAE λ | 0.99 / 0.95 | λ 0.9–0.99 | ~33-decision horizon |
| Clip / grad norm | 0.2 / 0.5 | — | Standard |
| Target KL | off (baseline) / 0.02 (sweep) | 0.01–0.03 | Stops epochs when updates are too large |
| Entropy coef | 0.01 | 0.001 / 0.01 / 0.05 | Replaces ε-greedy; coverage of rare states |
| Value coef | 0.5 | — | Standard |
| Reward scale | ×0.02 (env wrapper) | off / 0.02 / 0.05 | Terminal ±50/±100 dominate otherwise |
| Checkpoint selection | save every evaluation checkpoint; select on 50–100 fixed held-out seeds (or 25 during training plus post-hoc 100-seed re-evaluation); early stop after 5–8 evals without improvement | interval, patience | 25-seed selection cost ~0.8 floors in the first run; fixes the 5k degradation |
| Final evaluation | 100 fixed seeds, paired per-seed diffs + bootstrap CI | — | §7 |

Compatibility note: each PPO env step = one metagame decision, with the frozen
combat resolved inside the step (unchanged semantics). `MetagameRewardConfig`
survives as the reward-composition record in checkpoint metadata.

## 5. Reward composition

### 5.1 Design rules

1. Keep the **true objective** as terminal terms (run win / death); do not
   distort it to make the weak-combat optimum look like the real optimum.
2. Dense shaping must be **potential-based** (policy-invariant) or tied to real
   progression; no rewards for mere acquisition of resources.
3. Every non-terminal term must actually fire under current data, otherwise it
   is dead weight.
4. Report raw game units for continuity with existing CSVs; apply the scale
   factor only inside training (env wrapper / loss).

### 5.2 Finalized v3 composition

| Term | Default | Sweep | Rationale |
|---|---:|---|---|
| Floor completed — normal (or non-combat, credited on arrival) | **+1.0** | 1 / 2 | Dense progression backbone; completion semantics (below) |
| Floor completed — elite | **+5.0** | 3 / 5 / 7 | Clean 1 : 5 : 50 scale. Direct elite incentive drops from today's +11, so we stop bribing toward fights the frozen combat policy mostly loses; premium over a normal room (+4) keeps a meaningful pull once combat improves |
| Floor completed — boss (= act completion) | **+50.0** | 25 / 50 | True act-completion signal; never fires with current combat but keeps the objective honest |
| Run win | **+100.0** | keep | True objective |
| Death | **−50.0** | keep | Keeps returns comparable with all logged baselines |
| **HP potential shaping** | `κ · (hp_ratio(s′) − hp_ratio(s))`, **κ = 5.0** | 2.5 / 5 / 10 | Potential-based ⇒ policy-invariant; dense, correctly attributes combat damage, resting and healing events to the decisions that cause them. At κ=5 a full-run HP swing is worth ±5 — above floors, below terminals |
| Reward scale (training only) | ×0.02 | off / 0.02 / 0.05 | Keeps PPO advantages O(1) |

Semantics:

- Combat floors pay on **win** (no credit for the floor you die on); non-combat
  floors (shop, rest, event, treasure) credit on arrival.
- The move decision already bundles combat resolution, so completion credit
  and Δhp shaping land on exactly the decision that chose the room — this is
  the mechanism by which the policy learns room-type preferences for its own
  combat policy.
- Boss floor value folds `boss_win` into the act-completion bonus; multi-floor
  jumps at act transitions keep the current `floors_advanced` delta logic.
- Pairing with combat: floors beyond Act 1 require won boss fights, so
  completion credit cannot be farmed by dodging combat; a fight-avoiding path
  hard-caps around Act 1 floors.

### 5.3 Removed terms (vs. current config)

- Separate `elite_win (+10)` and `boss_win (+50)` flags — folded into floor
  values (1 / 5 / 50).
- Arrival-based `per_floor` — replaced by win-gated completion for combat
  floors, arrival credit for non-combat floors.

### 5.4 Explicitly rejected terms (and why)

- **Gold reward / spending bonus:** gold is purely instrumental; a direct term
  risks hoarding or spend-for-spending biases. The policy observes gold and
  prices; let it learn.
- **Card / relic acquisition bonuses:** 27+ card decks are nearly unwinnable
  in Act 3 — rewarding acquisition could actively teach the bad behavior.
- **Separate per-combat HP penalty:** double-counts the potential term; use
  only the potential form to preserve policy invariance.
- **Skip-card-reward bonus:** same reasoning as gold; skipping is a legal
  action whose value should emerge from outcomes.

### 5.5 Robustness protocol

Reward weights selected against a single frozen combat policy can overfit its
failure modes (§2.8). In the sweep, evaluate each candidate config against
**three frozen combat policies** (current PPO, `attack_first`,
`block_without_wasting`) on shared seeds and prefer weights that improve mean
floor and boss reach across all three. Longer term, alternate combat policies
per training episode so the policy is combat-policy-robust.

## 6. Compatibility and migration

- **Algorithm swap:** the v2 value-checkpoint format (`StateValueNetwork` +
  hashed schema) cannot load as a PPO policy. Archive
  `metagame_state_value_1k.pt` / `_best.pt` as the v2 reference, train the new
  policy from scratch, and keep the v2 checkpoint only for paired evaluation.
- **Encoder → observation builder v3:** state vector (933) + candidate matrix
  `[64 × 47]` + mask. `METAGAME_OBSERVATION_VERSION` 2 → 3; the checkpoint
  stores the state-feature schema plus candidate-feature spec and
  `max_candidates`.
- **Agent surface:** `MetagameAgent.choose_bridge_option` keeps its signature
  (returns an option index) but is backed by the PPO policy; `choose_action`
  scores pre-choice candidates and no longer needs `simulate_candidate_states`
  (kept for the delta-feature ablation and tests).
- **Bridge parity simplification:** with pre-choice scoring, the bridge can
  score `(metagame_state, option)` directly; `_project_bridge_choice` is no
  longer required for scoring (retained only if the simulated-delta ablation
  is enabled). Candidate features are derivable from existing bridge payloads
  (`hp`, `gold`, `deck`, `relics`, option `id`/`price`/`index`, map node
  `type`) **except shop card metadata**: the current shop payload only carries
  price/label, so shop candidates encode zero card rarity/type features until
  the bridge mod adds card ids to shop slots (tracked for Step 3).
- **Reward config:** new fields replace `elite_win`/`boss_win`
  (`elite_floor_value`, `boss_floor_value`, `hp_potential_kappa`,
  `reward_scale`); recorded in checkpoint metadata as today.
- **Tests to update/add:** the legacy v2 tests stay unchanged as the baseline
  contract; the v3 stack adds `tests/test_metagame_ppo.py` (observation
  blocks, candidate features, reward composition, completion gating, env
  contract, policy round-trip, bridge option scoring, checkpoint callback).
- **CLI:** the v2 `scripts/train_metagame.py` / `scripts/evaluate_metagame.py`
  remain as the legacy baseline; the v3 stack adds
  `scripts/train_metagame_ppo.py` and `scripts/evaluate_metagame_ppo.py`
  (paired comparisons on 100+ seeds, legacy checkpoints supported).
- **Docs to update:** `TRAINING_PLAN.md` §3, `docs/TRAINING_REPORT.md`
  (new section), README model/checkpoint table.

## 7. Rollout order and acceptance gates

| Step | Content | Acceptance gate (100 fixed eval seeds, paired vs v2 best) |
|---|---|---|
| 0. Measurement + scaffolding | PPO env/policy wiring, greedy-eval checkpoint selection, early stop, 100-seed paired harness; throughput benchmark; 500-episode smoke run | Trustworthy baseline numbers; a run that reproduces ≥14.08 mean floor under the new loop's evaluation protocol |
| 1. PPO + reward v3 | Candidate-scoring MaskablePPO with structured features + deck stats; hparam/entropy sweeps; optional PPO-with-reward-v2 ablation to attribute gains | Mean floor ≥ **16.0** and boss reach ≥ **5%**; paired floor win rate ≥ 60% vs baseline; no >10% decision-count regression (stalling guard) |
| 2. Refinements | Simulated-delta candidate ablation, map-lookahead features, combat-policy mixture training, embedding tables | Mean floor ≥ **17.0** **or** boss reach ≥ **8%** on the same seeds |
| 3. Bridge validation | End-to-end run through the bridge with the new policy checkpoint; parity checks on option scoring | No bridge/sim divergence on metagame decisions; bridge-run floors consistent with simulator eval |

Budget estimate (measured on this machine): one metagame decision costs
~1.5 ms of environment work, but a fresh `RunManager` (act map generation)
costs ~250 ms and dominates per-episode time (~25–35 decisions/episode).
End-to-end random rollouts reach ~60 decisions/s with one environment and
~80–130 decisions/s with 8 workers (sub-linear due to CPU/memory contention).
A 30k-decision PPO run (≈1,000 episodes) is therefore ~10–20 minutes of wall
clock including updates, and a 10k-episode sweep config is ~2–3 hours.
Step-1 sweep (~10 configs) is an overnight job. Run wins stay combat-capped
at 0% and are explicitly **not** a metagame gate.

### Implementation status

Step 0 scaffolding is implemented (no training sweep run yet):

| Piece | Location |
|---|---|
| State + candidate encoding (schema v3) | `sts2_env/metagame_observation.py` |
| Reward v3 composition | `sts2_env/metagame_reward.py` |
| Gymnasium env, vec-env factory, policy evaluation | `sts2_env/metagame_env.py` |
| Candidate-scoring MaskablePPO policy, agent, metadata | `sts2_env/metagame_ppo.py` |
| Evaluation-based checkpoint callback / early stop | `sts2_env/metagame_ppo_training.py` |
| Training CLI | `scripts/train_metagame_ppo.py` |
| Shared-seed evaluation + paired comparison CLI | `scripts/evaluate_metagame_ppo.py` |
| Tests | `tests/test_metagame_ppo.py` |

Smoke run: 256 PPO steps with 2 workers, two evaluation rounds and a final
2-seed evaluation completed end-to-end (policy 1,019,650 parameters for the
512/256/256 configuration); the best checkpoint was selected by evaluation
and both the `.zip` and metadata sidecar were written. The legacy v2 trainer
and its 19 tests are untouched and remain available as the paired baseline.

First end-to-end run (2026-11-30): sparse combat curriculum (900k steps;
Acts 1/4 83.0%, Act 2 63.0%, Act 3 23.0%) → frozen → PPO metagame (best
checkpoint at 6k decisions, early stop at 21k). On 100 shared seeds the v3
selector reached **14.47 mean floors / 72% Act-1-boss reach / 9% runs past the
boss**, versus legacy v2 **14.04 / 55% / 3%** (floor-based boss reach; see the
legacy metric caveat) and random **10.62 / 17% / 0%**. The paired floor gain
over v2 (+0.43, CI −0.46…1.32) is not yet significant; the gain is concentrated
in boss reach. Combat boss wins (especially Acts 2/3) remain the blocker. Full
write-up: `docs/TRAINING_REPORT.md` §6.

Checkpoint-curve check (60k decisions, every 3k retained, 100 seeds): the late
plateau (33–60k) reaches **15.04 mean floors / 69.9% boss reach / −30.4 mean
return**, versus **14.36 / 65.7% / −34.5** for the early budget; best single
checkpoint 33k at 15.30 floors. So longer runs help modestly and plateau at
~33k, and the earlier 25-seed "best at 6k" was a selection artifact (~0.8
floors). Checkpoint selection should use 50–100 seeds or post-hoc evaluation of
saved checkpoints. The 33k checkpoint is promoted to
`models/metagame_ppo_sparse_combat_best.zip`.

Stability sweep (3 configs: lr 1e-4 + KL 0.02; entropy 0.02 + 3 epochs;
combined + larger rollout; 45k decisions each): **no held-out improvement**.
All winners are statistically tied with the baseline 33k (±0.21 floors, CIs
include zero), and Act 2 completion is **0/100 for every checkpoint**. Lower LR
plus KL smooths the training curve but does not raise the plateau. Metagame
hyperparameter tuning is therefore done for now; the binding constraint is
combat (Act 2 bosses, full-run deck/relic distribution), not the optimizer.

Full-run-like Act 1 combat and end-to-end retrain (2026-11-30): sampling
relics and partially depleted starting HP for Act 1 training, then retraining
the metagame with that combat model, did **not** improve Act 1 outcomes
(held-out 14.98 vs 14.87 floors; Act 1 completion 12/100 vs 15/100; paired
+0.11, CI −0.88…1.14). Act 1 boss win rates stay at 4–9% across all combat
variants. The bottleneck is Act 1 boss winnability/policy capability, not the
training distribution or metagame tuning. Next: winnability/headroom
diagnostic (best-of-K oracle, strong-deck control, per-boss breakdown).

Act 1 boss diagnostic (best-of-8 oracle + attribution + strong-deck control):
the best-of-8 gain is **draw luck, not action headroom** (fixed-RNG stochastic
actions 9% → 11%; varied-RNG greedy 9% → 22%). With a curated all-upgraded
18-card deck and four strong relics, the same policy wins **32%** of boss
fights versus 9% on generated decks (Ceremonial 41%, Vantom 36%, The Kin 18%).
Deck quality is the largest controllable limiter; action search is not.
Next step: train/evaluate on actual metagame-built boss states or recalibrate
the Act 1 boss deck generator from those states.

```bash
# training (best checkpoint selected by greedy eval)
uv run python scripts/train_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip --combat-device cpu \
  --total-steps 30000 --n-envs 8 --eval-episodes 25 \
  --output models/metagame_ppo_ironclad \
  --log-dir models/metagame_ppo_ironclad_logs

# shared-seed comparison vs the v2 best and random
uv run python scripts/evaluate_metagame_ppo.py \
  --combat-model models/combat_maskable_ppo_ironclad.zip --combat-device cpu \
  --model models/metagame_ppo_ironclad.zip \
  --legacy-model models/metagame_state_value_best.pt \
  --random-baseline --episodes 100 \
  --output models/metagame_eval_ppo_100.csv \
  --summary-output models/metagame_eval_ppo_summary.csv
```

## 8. Deliberately unchanged

- Frozen combat during metagame episodes; combat and metagame remain separate
  policies (staged training per `TRAINING_PLAN.md` §1).
- Reward true objective (run win / death) and all reported units.
- Bridge protocol; combat MaskablePPO track.
- Decision cadence: one agent step per metagame decision; combat resolved
  inside the step.

## 9. Open questions

1. **Scope** — plan assumes Ironclad, ascension 0, current best combat
   checkpoint for all sweeps; confirm or extend (e.g., include the
   acts-1/2-only fallback combat model).
2. **Gate realism** — with the current sparse combat policy the mean-floor
   metric saturates at the Act 1 boss (~15 floors), so is the Step-1 gate
   (mean floor ≥16 / boss reach ≥5%) still the right target, or should gates
   use act/boss progression until combat boss wins improve?
3. **Bridge shop metadata** — the bridge shop payload carries price/label but
   no card ids, so shop candidates lose rarity/type features in the bridge
   path. Extend the mod (card id per shop slot) before Step 3, or accept the
   asymmetry.
4. **Fallback threshold** — if PPO stagnates at baseline (< 14 floors after
   ~20k episodes), fall back to the upgraded value-based design
   (Double/n-step/dueling) before investing further.
