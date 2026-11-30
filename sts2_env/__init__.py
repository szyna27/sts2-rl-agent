"""STS2 headless combat simulator for RL training."""

# Import the card package before anything imports ``sts2_env.core.combat``.
# Card effect modules import ``CombatState`` at module scope, while combat
# imports card submodules, so importing combat first hits a circular import.
# Registering cards here makes every entry point (including
# ``sts2_env.rl_training``) import cleanly regardless of order.
import sts2_env.cards as _cards  # noqa: F401
