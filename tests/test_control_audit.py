import unittest

from spider_cortex_sim.ablations import resolve_ablation_configs
from spider_cortex_sim.offline_analysis.control import control_report
from spider_cortex_sim.simulation import SpiderSimulation


def row(tick, *, helper="none", selected="STAY", sample=False, forced=False,
        role="inside", asleep=False, ate=False, executed=None):
    provenance = {
        "raw_argmax_action": "STAY", "selected_action": selected,
        "helper_applied": helper != "none", "helper_source": helper,
        "mask_forced_choice": forced, "sample": sample,
        "bias_action": selected if helper.endswith("_bias") else None,
    }
    return {
        "tick": tick, "ate": ate, "executed_action": executed or selected,
        "state": {"shelter_role": role, "sleep_phase": "RESTING" if asleep else "AWAKE"},
        "messages": [{"topic": "action.selection", "payload": {
            "runtime_helper_provenance": provenance, "executed_action": selected,
        }}],
    }


class ControlAuditTest(unittest.TestCase):
    def test_mutually_exclusive_decisions_and_ordered_window(self):
        trace = [
            row(0, asleep=True, helper="sleep_rest_bias"),
            row(1, helper="food_direction_bias", selected="MOVE_LEFT", role="outside", ate=True),
            row(2, helper="threat_safety_mask", selected="MOVE_RIGHT", forced=True),
            row(3, sample=True, executed="MOVE_UP"),
            row(4),
        ]
        report = control_report(trace)
        self.assertEqual(report["episode"]["choices"], {
            "unassisted": 1, "agreement": 1, "changed": 1, "forced": 1, "sampled": 1,
        })
        self.assertEqual(report["episode"]["distinct_executed_moves"], 3)
        self.assertEqual(report["episode"]["helpers"]["sleep_rest_bias"], {"agreement": 1})
        self.assertEqual(report["post_rest"]["ticks"], 2)
        self.assertEqual(report["post_rest"]["choices"], {"changed": 1, "forced": 1})

    def test_failed_bias_is_distinct_from_agreement_and_motor_noise(self):
        turn = row(0, helper="food_direction_bias", executed="MOVE_UP")
        source = turn["messages"][0]["payload"]["runtime_helper_provenance"]
        source["bias_action"] = "MOVE_LEFT"
        episode = control_report([turn])["episode"]
        self.assertEqual(episode["choices"], {"resisted": 1})
        self.assertEqual(episode["motor_changes"], 1)
        del source["bias_action"]
        self.assertEqual(control_report([turn])["episode"]["choices"], {"assisted_unchanged": 1})

    def test_absent_window_and_unknown_historical_provenance(self):
        report = control_report([{"tick": 0, "executed_action": "STAY"}])
        self.assertIsNone(report["post_rest"])
        self.assertEqual(report["episode"]["unavailable"], 1)
        self.assertEqual(report["episode"]["observed"], 0)
        self.assertEqual(report["episode"]["choices"], {})

    def test_incomplete_cycle_runs_to_episode_end(self):
        report = control_report([row(0, asleep=True), row(1), row(2)])
        self.assertEqual(report["post_rest"]["ticks"], 2)

    def test_telemetry_does_not_change_actions_or_rng(self):
        def run(sample, audit):
            sim = SpiderSimulation(seed=7, max_steps=12,
                                   brain_config=resolve_ablation_configs(["true_monolithic_policy"])[0])
            sim.brain.set_runtime_helper_audit(audit)
            _, trace = sim.run_episode(0, training=False, sample=sample, capture_trace=True)
            rng = [sim.brain.rng.bit_generator.state]
            rng.extend(v.bit_generator.state for k, v in vars(sim.world).items() if k.endswith("_rng"))
            return trace, rng

        for sample in (False, True):
            plain, original_rng = run(sample, None)
            trace, rng = run(sample, "full")
            self.assertEqual(original_rng, rng)
            self.assertEqual([r["executed_action"] for r in plain], [r["executed_action"] for r in trace])
            report = control_report(trace)["episode"]
            self.assertEqual(report["observed"], len(trace))
            if sample:
                self.assertEqual(report["choices"], {"sampled": len(trace)})
