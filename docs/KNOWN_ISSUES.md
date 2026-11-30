# Known Issues and Limitations

Current known issues, bugs, and limitations of the STS2 RL Agent project.

---

## Fixed Issues

### 1. Energy always displayed as 3 with CardCmd.AutoPlay

**Status:** Fixed

**Problem:** The C# bridge mod initially used `CardCmd.AutoPlay()` to execute card plays. This method bypasses the normal energy deduction, so the player's energy always stayed at 3 (max) regardless of cards played. The agent could play unlimited cards per turn.

**Fix:** Switched to `PlayCardAction` which properly spends energy:
```csharp
var playAction = new PlayCardAction(card, target);
RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(playAction);
```

**Location:** `bridge_mod/RlCombatHandler.cs` line 187-188

### 2. EchoForm / modify_card_play_count was missing

**Status:** Fixed

**Problem:** The hook for modifying how many times a card is played was not implemented. Powers like EchoForm (play each card twice) had no effect.

**Fix:** Added `modify_card_play_count` to `core/hooks.py` and wired it into `CombatState.play_card()`.

**Location:** `sts2_env/core/hooks.py` lines 189-200, `sts2_env/core/combat.py` line 255

### 3. Enemy round-1 block not cleared

**Status:** Fixed

**Problem:** Enemies that gained block before their first turn (from combat-start effects) were not having their block cleared at the start of the enemy turn on round 1.

**Fix:** The enemy turn now always clears block for each alive enemy, regardless of round number.

**Location:** `sts2_env/core/combat.py` `_execute_enemy_turn()`

### 4. State adapter and action mask protocol mismatches

**Status:** Fixed

**Problem:** The Python `StateAdapter` was expecting different field names and formats than what the C# mod was actually sending. For example, target type strings like `"AnyEnemy"` vs `"ANY_ENEMY"`, and power list format differences.

**Fix:** Updated `state_adapter.py` to handle both formats:
```python
_UNTARGETED_TYPES = {TargetTypeName.SELF, TargetTypeName.NONE, TargetTypeName.ALL_ENEMIES,
                     "SELF", "NONE", "ALL_ENEMIES", "Self", "None", "AllEnemies"}
```

**Location:** `sts2_env/bridge/state_adapter.py` lines 69-71

---

## Open Issues

### 5. AnimationSpeedPatch fails to apply

**Severity:** Low (affects real-game speed only)

**Problem:** The Harmony patch targeting `MegaAnimationState.SetTimeScale` fails on some game versions because the method signature changed between updates. The patch is skipped with a log message.

**Impact:** The game runs at normal animation speed instead of 5x. The `WaitSpeedPatch` (which reduces timed delays by 10x) still applies successfully, providing some speedup.

**Workaround:** None currently. The animation patch needs to be updated when the game's `MegaAnimationState` API changes.

**Location:** `bridge_mod/MainFile.cs` `AnimationSpeedPatch` class

### 6. Mod abandon-run popup path may not match all versions

**Severity:** Low

**Problem:** The Godot scene tree paths used to find the abandon-run confirmation popup (`VerticalPopup/YesButton`) may not match all game versions. If the path is wrong, the mod cannot automatically abandon an existing run before starting a new one.

**Impact:** If there is already a run in progress when the mod starts, it may fail to abandon it cleanly.

**Workaround:** Manually abandon the run from the main menu before starting the agent.

**Location:** `bridge_mod/RlAutoSlayer.cs` `PlayMainMenuAsync()` lines 455-472

### 7. Full-run training needs significantly more steps and better reward shaping

**Severity:** High (fundamental training challenge)

**Problem:** The full-run environment produces 0% win rate even after 1M training steps. The agent learns to progress further through Act 1 (avg 8.9 floors vs 3.9 for random) but cannot complete a run.

**Root causes:**
- Sparse reward: only +1 at run victory, -1 at death. No intermediate signal.
- Long episodes: a full run spans thousands of steps.
- Multi-phase action space: `Discrete(157)` across combat, map, rewards, shop, rest, event, treasure, and player-selection slices.
- Compounding decisions: bad deck choices early doom later combats.

**Mitigation:** Reward shaping is available (`--reward-shaping` flag) but only provides small floor-progression bonuses. A fundamental redesign of the reward function or training approach (hierarchical RL, curriculum learning) is needed.

### 8. Combat potion actions were missing from the decision action space

**Status:** Fixed

**Problem:** The combat action space originally only covered card plays and end turn, so a decision system could not use potions strategically during combat.

**Fix:** The combat action space now includes fixed-width potion actions, `CombatState` can execute potion uses directly, and the bridge path serializes and decodes potion actions as explicit `POTION` commands.

**Location:** `sts2_env/core/constants.py`, `sts2_env/core/combat.py`, `sts2_env/gym_env/action_space.py`, `sts2_env/gym_env/combat_env.py`, `sts2_env/bridge/state_adapter.py`, `bridge_mod/RlCombatHandler.cs`

### 10. Some card effects may not match the real game exactly

**Severity:** Medium (simulator fidelity)

**Problem:** The headless simulator reimplements card effects based on the decompiled C# source, but exact parity is still broader than the currently audited test surface. The earlier helper-level gaps are fixed, but some card and relic interactions still need direct decompiled-backed regression tests before they should be treated as exact.

**Examples of still-audited-not-proven-exact areas:**
- selected colorless/event cards such as `Alchemize`, `BeatDown`, and `HandOfGreed`
- selected Defect and Silent follow-up effects such as `Compact`, `WhiteNoise`, and `TheHunt`
- wider relic-hook interactions outside the targeted parity suites

**Impact:** A decision system may develop strategies that exploit simulator inaccuracies and fail to transfer to the real game. The bridge mod's real-game evaluation is the ground truth.

### 11. Reconnection timing issues

**Severity:** Low

**Problem:** If the Python agent connects before the game has finished loading and the AutoSlayer has started, there can be a race condition where the first state message arrives before the agent is ready.

**Workaround:** Start the game first, wait for the main menu to appear, then start the Python agent. The agent runner has reconnection retry logic (`_reconnect_with_retry` with 10 attempts, 3s delay).

**Location:** `sts2_env/bridge/agent_runner.py` lines 288-309

### 12. `inspect.signature` on hot path

**Status:** Fixed

**Severity:** Low (performance)

**Problem:** `fire_after_card_drawn` used to call `inspect.signature(method).parameters` for every card draw to determine the parameter count of each power's `on_card_drawn` method. This was slow.

**Fix:** All power `on_card_drawn` implementations now use `(owner, card, from_hand_draw, combat)`, and the dispatcher calls that signature directly.

**Location:** `sts2_env/core/hooks.py`

### 13. `run_env` exception handling used to hide simulation bugs

**Status:** Fixed

**Problem:** `STS2RunEnv.step()` used to convert internal simulation exceptions into silent losses, which made debugging difficult.

```python
try:
    if phase == RunManager.PHASE_COMBAT:
        self._step_combat(action)
    # ...
except Exception:
    if not self._mgr.is_over:
        self._mgr.run_state.lose_run()
```

**Fix:** `STS2RunEnv.step()` now logs the exception before forcing the run to end, so failures are visible in logs instead of disappearing into episode outcomes.

**Location:** `sts2_env/gym_env/run_env.py`

### 14. Pile-summary distribution shift between simulator and bridge

**Status:** Fixed

**Problem:** The observation vector used to encode pile-composition features in simulator mode even though bridge mode could not provide them.

**Fix:** The simulator now keeps those three pile-composition slots zeroed as well, so simulator and bridge observations match on that segment without changing observation size.

**Location:** `sts2_env/gym_env/observation.py`, `sts2_env/bridge/state_adapter.py`

### 15. Potion rewards offered with full potion slots

**Status:** Fixed

**Severity:** High (crashed metagame exploration)

**Problem:** `RunManager` listed a `pick_potion` action whenever a potion reward was pending, even when every potion slot was occupied. `take_action` then rejected the "legal" action, which aborted candidate simulation during training and evaluation.

**Fix:** `_actions_card_reward` now only offers `pick_potion` when the player has an empty slot; otherwise the reward can still be skipped.

**Location:** `sts2_env/run/run_manager.py` `_actions_card_reward()`

### 16. Multi-select deck choices could loop forever

**Status:** Fixed

**Severity:** High (hung training runs)

**Problem:** Exact-count selection screens (e.g. Whetstone upgrading two cards) re-offered already-selected options. A value policy that kept choosing the same option could toggle it on and off indefinitely, never reaching the confirm action. The metagame encoder also ignored selection progress, so the network could not distinguish "one card selected" from "none selected".

**Fix:** Exact-count choices now omit already-selected options (forward-only selection) and unselectable options are hidden. The encoder adds `deck_upgrade_ratio` and `choice_selected_ratio` features (schema version 2), and episodes have a `max_decisions` safety limit.

**Location:** `sts2_env/run/run_manager.py` `_actions_run_choice()`, `sts2_env/metagame.py`, `sts2_env/metagame_training.py`

### 17. Axebots normal encounter spawned two Axebots

**Status:** Fixed

**Severity:** High (combat-training difficulty)

**Problem:** `AxebotsNormal` spawned two Axebots at once, while the decompiled encounter starts with a single Axebot and relies on `StockPower` to respawn replacements sequentially. The doubled encounter was much harder than the real game and dragged down Act 3 win rates.

**Fix:** The setup now spawns one Axebot with `StockPower` amount 2, so the sequential respawns match the decompiled behavior. Added an encounter regression test.

**Location:** `sts2_env/encounters/act3.py` `setup_axebots_normal()`, `tests/test_encounter_setup_and_pools_parity.py`

### 18. Frozen combat policy could loop forever in a pending choice

**Status:** Fixed

**Severity:** High (hung metagame training)

**Problem:** In a combat pending choice, `_resolve_combat` only checked `turn_count` against `max_combat_turns`. Toggling a selection does not advance the turn, so a deterministic policy that repeatedly picked the same option could run forever. A full metagame run hung on such a choice.

**Fix:** Added a per-fight step cap (`max_combat_turns * 10`) that ends the run as a loss, an all-zero action-mask guard, and a repeated-selection-state check that forces the confirm action once a selection state repeats.

**Location:** `sts2_env/metagame_training.py` `_resolve_combat()`

### 19. Metagame evaluation used a 32-game gate

**Status:** Fixed

**Problem:** The curriculum gate used only 32 evaluation games, which has roughly a ±9% standard error at a 50% win rate. Stage outcomes near a threshold were driven by noise (Act 2 read 53.1%, 46.9%, and 56.0% across runs).

**Fix:** The notebook now evaluates 100 games per checkpoint. The trained policy's 100-game numbers are the ones reported in `TRAINING_PLAN.md`.

**Location:** `combat_rl_training.ipynb` `PERIODIC_EVALUATION_GAMES`
