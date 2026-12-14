# Executive Controller Comparison (Issue #279)

Purpose: decide whether any executive-controller experiment remains that is
falsifiable and not a duplicate of Cycles 315-337, before another head or
controller is added. This operationalises the existing roadmap (`goal.txt`
Stage 4) rather than presenting hierarchy as new.

## 1. Executive implementations already present

| Implementation | Where | Phase / option ownership | Commitment and termination | Rest / wake ownership | Local action control | Handoff to helpers |
| --- | --- | --- | --- | --- | --- | --- |
| **Official A0 runtime helpers** (`true_monolithic_policy`) | `brain/runtime_action_loop.py` bias block; `brain/runtime_control_modes.py` `_threat_escape_bias_action`, `_sleep_rest_bias_action`; food bias in `runtime_b56_b62_compute.py` | none (no phase state) | none | runtime: STAY preference while sheltered and tired / night / resting; **no completion condition** | none; additive logit bonuses (+3 food, +6 threat, +6 sleep) | helpers rewrite final logits after inference (audit: 80% override, 79% post-rest) |
| **Owned-option controller** (`true_monolithic_owned_option_controller_policy`, `direct_policy_owned_option_controller`) | `ablation/_catalog_diagnostic_direct_core.py`; routing guard at `runtime_action_loop.py` (`and not ... owned_option_controller`) | neural: selects FORAGE / RETURN_TO_SHELTER / DEEPEN_IN_SHELTER / REST / POST_REST_REACTIVATE / ESCAPE | option TTL | neural REST option, no physiology gate | only the active option's motor leaf emits logits | helpers **disabled** for this family |
| **Executive-option family** (Cycles 315-336, `true_monolithic_executive_option_*`) | `brain/runtime_*` executive flags listed in `direct_policy_capabilities.py` (`direct_policy_executive_*`) | neural phase/option state with phase-to-option feedback, cooldown, decoder/dynamics state | event-release latch, transition commitment, release phase state, bounded post-exit continuation windows | 317 `physiology_gated`, 318 `release` (REST -> real STAY), 319 `masked_release` | 320+ option-conditioned locomotion masks, map-faithful exit contract, corridor progression, post-food return owners | food-direction bias suppressed; threat/rest guards optional (316) |
| **Behaviour-tree oracle** (`behavior_tree_oracle_policy`) | `spider_cortex_sim/behavior_tree_oracle.py` | scripted phases INITIAL_FORAGE ... ESCAPE_OR_ACUTE_THREAT | explicit per-phase termination | explicit: `recovered = sleep_events > 0 and sleep_debt <= 0.04 and fatigue <= 0.04`; day reactivation | world-state planner (privileged) | none; evaluation-only, never final evidence |
| **B5 homeostatic arbiter** (B-series) | `b_series_evolution_internal/gates_b1_b6.py`, docs `b_series_strategy.md` "B5" | semantic actions above the primitive bridge | `b5_sleep_bout_lock`, `b5_forage_commitment_lock` | `b5_sleep_pressure`, `b5_recovery_debt`, `b5_threat_gate` | primitive bridge | records `semantic_action_source`; B-series only |
| **B41 executive workspace** (B-series) | `b_series_evolution_internal/gates_b41_b50.py`, docs "B41" | executive selection over workspace commitments | `b41_executive_lock`, `b41_inhibitory_pressure`, `b41_executive_stability` | inherited from B5 | primitive bridge | B-series only |

## 2. What Cycles 327 and 337 did and did not show

- **Cycle 327** (`post_exit_food_guidance`): executive owns release, exit,
  bounded continuation and outside food guidance. Canonical: 2 exits, 1 return,
  **0 food, 0 sleep, death at 0.47 days**. It proved the executive line can own
  the exit transition; it never rested.
- **Cycles 328-336**: eight more bounded outside/return owners on the same
  family; classified flat or diagnostic_negative; the official easy return/rest
  cycle stopped moving.
- **Cycle 337**: primary oracle distillation into the Cycle-327 controller with
  a regenerated current-signature checkpoint. Loss improved (KL 1.25 -> 0.86);
  behaviour still 1 food, 1 exit, no sleep, death. It closed "stronger teacher
  signal alone rescues this family". It did **not** test all auxiliary heads or
  all hierarchical controllers, and it did not test rest ownership.

Across the whole executive family the recurring failure is the same: **no rest
at all**. Across the official baseline the failure is the mirror image: **rest
without termination**. The oracle, the only controller that solves canonical,
has both an explicit rest phase and an explicit completion condition.

## 3. Do B5 / B41 supply a missing mechanism?

B5 adds homeostatic pressures with bout and commitment locks; B41 adds executive
selection, inhibition and a commitment lock. Both are already implemented and
accepted inside the B-series, and both operate above a primitive bridge that
already resolves blocked moves. Importing them into A0 would (a) change the
observation/action boundary of the official monolithic baseline, (b) reintroduce
a scripted semantic layer that `goal.txt` forbids as final evidence, and (c)
duplicate the executive-option family's commitment/termination machinery. They
do not supply a mechanism the A0 line lacks that is also permitted; their useful
content is the *rest/wake contract with explicit completion*, which can be
tested on A0 without importing them.

## 4. Neural versus runtime ownership, observations, compatibility

| Concern | Position |
| --- | --- |
| Official baseline | `true_monolithic_policy` + official helpers unchanged. |
| Experimental branch | none added. The two probes in `docs/runtime_contract_probes.md` are runtime-only modes with default values equal to the baseline. |
| Ownership | Rest completion is a runtime contract (it modifies when the runtime helper stops), not a claim of neural ownership; provenance records which tick was helper-driven. The safety mask is a runtime constraint, and a mask that leaves one action is logged as `mask_forced_choice`. |
| Observations | Only bound `sleep_center` / `threat_center` signals and `meta.local_affordances`; no world state. |
| Checkpoint / architecture | Unchanged signature; the same checkpoint is evaluated under every arm. |

## 5. Rejection and promotion criteria (executed behaviour only)

- **Reject** any candidate that does not produce a verified ordered post-rest
  cycle (`post_rest_cycle_verified`, #276) on canonical seed 7 while keeping
  10-day survival, `final_health > 0`, `predator_contacts = 0` and non-terminal
  hunger/fatigue/sleep debt.
- **Do not promote** on phase labels, option identity, training loss, KL, more
  exits, lower STAY frequency or lower override frequency.
- **Extend** to seeds 17, 29, 41, 53 only after seed 7 passes the row above;
  then run `verify_goal_acceptance.py` on official artifacts.

## 6. Decision

At most one falsifiable, non-duplicate experiment was selected: the **explicit
rest-completion contract on the unchanged A0 baseline** (issue #277), paired
with the **single-helper threat safety mask** (issue #278) as the bounded test of
the Stage-4 safety-layer rule. Both reuse the fixed checkpoint and add
provenance instead of new heads.

No new head, option controller or executive variant is justified by this
comparison: every candidate mechanism (phase state, commitment, termination,
release, local masks, post-food return, rest-as-STAY, oracle distillation) has
an executed-behaviour negative on the Cycle 315-337 family, and the only
untested object that the oracle has and A0 lacks is rest completion, which
the #277 probe tests directly. If that probe is negative because release exposes
orientation-only actions, the diagnosis moves to leaf locomotion ownership after
rest; that would call for a training-signal change on the baseline, not another
executive family, and would need its own issue with executed-behaviour criteria.

## 7. Outcome of the selected experiment (2026-09-06)

Both probes were run on seeds 7, 17, 29, 41 and 53 (EXPERIMENT_LOG Cycles
338-339). Both are negative: the rest-completion contract produces a post-rest
exit and feeding but no return and dies of exhaustion at ~4.4 days; the threat
mask removes the only retreat drive and dies of predation. The probes also
showed that checkpoints whose raw learned argmax differs (MOVE_LEFT-dominant on
seed 7; a constant ORIENT_DOWN, ORIENT_DOWN, ORIENT_UP or ORIENT_RIGHT on seeds
17, 29, 41, 53) execute the same baseline action distribution, survival, rest,
exit/return and contact counts, differing only in meal count (seed 29). The
official row is therefore helper-dominated with no learned locomotion
contribution.
The decision in section 6 stands: no new executive head or controller. The open
object is leaf locomotion ownership after rest on the baseline, which needs its
own issue with executed-behaviour criteria.
