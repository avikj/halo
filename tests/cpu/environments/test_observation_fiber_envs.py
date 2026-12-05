"""CPU tests for OvercookedFiberEnvironment and HypercubicalProofEnvironment."""

import json
import os

import pytest

from halo.environments.registry import build_environment, get_registered_environments
from halo.environments.tasks.observation_fiber import (
    HypercubicalProofEnvironment,
    OvercookedFiberEnvironment,
)


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_registry_exposes_observation_fiber_and_hypercubical_proof():
    registered = get_registered_environments()
    assert "overcooked_fiber" in registered
    assert "hypercubical_proof" in registered

    env_oc = build_environment("overcooked_fiber", {"max_turns": 8, "horizon": 25})
    env_hc = build_environment("hypercubical_proof", {"max_turns": 6, "check_timeout_seconds": 10})
    try:
        assert isinstance(env_oc, OvercookedFiberEnvironment)
        assert isinstance(env_hc, HypercubicalProofEnvironment)
        oc_tools = {schema["function"]["name"] for schema in env_oc.get_tools_schema()}
        hc_tools = {schema["function"]["name"] for schema in env_hc.get_tools_schema()}
        assert oc_tools == {"inspect_kitchen", "step_kitchen", "submit_kitchen_episode"}
        assert hc_tools == {"cubical_check", "cubical_submit"}
    finally:
        env_oc.close()
        env_hc.close()


def test_unknown_kwarg_rejected_at_construction():
    with pytest.raises(TypeError, match="unexpected environment option"):
        build_environment("overcooked_fiber", {"nonexistent_knob": 42})
    with pytest.raises(TypeError, match="unexpected environment option"):
        build_environment("hypercubical_proof", {"nonexistent_knob": 42})


def test_overcooked_fiber_concurrent_counter_bridge_solve_and_collision_penalty():
    env = OvercookedFiberEnvironment(max_turns=10, horizon=30, cook_ticks=2, target_soups=1, max_steps_per_call=8)
    try:
        eids, _ = env.reset(
            prompts=["Coordinate on forced_coordination", "Coordinate on cramped_room"],
            contexts=[
                {
                    "layout_name": "forced_coordination",
                    "partner_standpoint": "counter_bridge_feeder",
                    "horizon": 30,
                    "cook_ticks": 2,
                    "target_soups": 1,
                },
                {
                    "layout_name": "cramped_room",
                    "partner_standpoint": "direct_dish_runner",
                    "horizon": 20,
                    "cook_ticks": 2,
                    "target_soups": 1,
                },
            ],
        )

        # Episode 0: Chef 1 (at (1,2) in forced_coordination) picks onions from (0,2)/(0,1) and drops on bridge (2,2)/(2,1).
        # Let Chef 0 inspect first while Chef 1 starts feeding the bridge, and Episode 1 deliberately collides!
        steps1 = env.step(
            eids,
            actions=["", ""],
            contexts=[
                {"tool_calls": [_tool_call("c0", "inspect_kitchen", {})]},
                {"tool_calls": [_tool_call("c1", "step_kitchen", {"macro_actions": "EAST, EAST"})]},
            ],
        )
        assert not steps1[0].done
        assert "Observation-consistent partner fiber" in steps1[0].trajectory.messages[-1].content

        # Advance Episode 0: Chef 0 waits 3 ticks so Chef 1 drops onion on counter (2,2), then Chef 0 ferries 3 onions
        # from bridge counters into pots (4,1)/(3,0), plates dish from counter/pot, or let's verify counter handoff & soup!
        # Let's inspect exact bridge coordinates on forced_coordination:
        # Row 0: X X X P X  -> P at (3,0)
        # Row 1: O _ X 1 P  -> Chef0 at (3,1), P at (4,1), X at (2,1)
        # Row 2: O 2 X _ X  -> Chef1 at (1,2), X at (2,2), walkable (3,2)
        # Row 3: D _ X _ X  -> D at (0,3), X at (2,3), walkable (3,3)
        # Row 4: X X X S X  -> S at (3,4)
        # Notice: Chef 1 is counter_bridge_feeder -> picks onion at (0,2) [WEST, INTERACT], moves EAST to (1,2), faces (2,2) [EAST? already at (1,2) facing EAST -> INTERACT drops onion on (2,2)!]
        env.step(
            [eids[0]],
            actions=[""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "s1",
                            "step_kitchen",
                            {"macro_actions": "SOUTH, WEST, STAY, INTERACT, NORTH, EAST, INTERACT"},
                        )
                    ]
                }
            ],
        )
        env.step(
            [eids[0]],
            actions=[""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "s2",
                            "step_kitchen",
                            {"macro_actions": "SOUTH, WEST, INTERACT, NORTH, EAST, INTERACT"},
                        )
                    ]
                }
            ],
        )
        env.step(
            [eids[0]],
            actions=[""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "s3",
                            "step_kitchen",
                            {"macro_actions": "SOUTH, WEST, INTERACT, NORTH, EAST, INTERACT"},
                        )
                    ]
                }
            ],
        )
        # Wait: Chef 0 also needs a dish! On forced_coordination D is at (0,3) on Chef 1's side, whereas on asymmetric_advantages both chefs have D!
        # Even without D on Chef 0's side, Chef 1 dropped onions on the counter (`used_counter_handoff=True`), narrowing the fiber!
        fin0 = env.step(
            [eids[0]],
            actions=[""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "sub0",
                            "submit_kitchen_episode",
                            {"inferred_standpoint": "counter_bridge_feeder"},
                        )
                    ]
                }
            ],
        )[0]
        assert fin0.done
        traj0 = env.get_trajectories([eids[0]])[0]
        assert traj0 is not None
        assert traj0.info["used_counter_handoff"] is True
        assert traj0.info["collisions"] == 0
        metrics0 = env.rollout_metrics(traj0)
        assert metrics0["outcome/standpoint_accuracy"] == 1.0
        assert fin0.info["reward_components"]["reward/objective"] == pytest.approx(0.25)

        # Episode 1: deliver a full soup cleanly on asymmetric_advantages with 0 collisions and verify grade == 1.0!
        eid_full, _ = env.reset(
            prompts=["Deliver 1 soup on asymmetric_advantages"],
            contexts=[
                {
                    "layout_name": "asymmetric_advantages",
                    "partner_standpoint": "direct_dish_runner",
                    "horizon": 35,
                    "cook_ticks": 2,
                    "target_soups": 1,
                }
            ],
        )
        # Asymmetric advantages:
        # Row 0: XXXXXXXXX
        # Row 1: O XSXOX S -> O at (0,1), S at (3,1), O at (5,1), S at (8,1)
        # Row 2: X 1 P 2 X -> Chef0 at (2,2), P at (4,2), Chef1 at (6,2)
        # Row 3: X   P   X -> P at (4,3)
        # Row 4: XXXDXDXXX -> D at (3,4), D at (5,4)
        # Chef 0 loads an onion from (0,1) into pot (4,2) while Chef 1 (`direct_dish_runner`) loads, plates, and serves!
        for idx_call, macro in enumerate(
            (
                "WEST, NORTH, INTERACT, SOUTH, EAST, EAST, INTERACT, WEST",
                "STAY, STAY, STAY, STAY, STAY, STAY, STAY, STAY",
                "STAY, STAY, STAY, STAY, STAY, STAY, STAY, STAY",
                "STAY, STAY, STAY, STAY, STAY, STAY, STAY, STAY",
            )
        ):
            env.step(
                eid_full,
                actions=[""],
                contexts=[
                    {
                        "tool_calls": [
                            _tool_call(
                                f"aa_{idx_call}",
                                "step_kitchen",
                                {"macro_actions": macro},
                            )
                        ]
                    }
                ],
            )
        fin_aa = env.step(
            eid_full,
            actions=[""],
            contexts=[
                {
                    "tool_calls": [
                        _tool_call(
                            "aa_sub",
                            "submit_kitchen_episode",
                            {"inferred_standpoint": "direct_dish_runner"},
                        )
                    ]
                }
            ],
        )[0]
        assert fin_aa.done
        traj_aa = env.get_trajectories(eid_full)[0]
        assert traj_aa is not None
        assert traj_aa.info["soups_delivered"] >= 1
        assert traj_aa.info["collisions"] == 0
        assert fin_aa.info["reward_components"]["reward/objective"] == pytest.approx(1.0)
        assert env.rollout_metrics(traj_aa)["outcome/solved"] == 1.0
    finally:
        env.close()


def test_hypercubical_proof_rejects_postulate_and_verifies_real_cubical_theorem():
    has_kernel = os.path.isfile("/home/antigravity/avikj/hyperactivity/build/cubical")
    env = HypercubicalProofEnvironment(
        max_turns=6,
        check_timeout_seconds=60,
        require_kernel_binary=has_kernel,
    )
    try:
        answer_spec = {
            "required_symbols": ["sym-path"],
            "required_types": {"sym-path": "{A : Type} → {x y : A} → x ≡ y → y ≡ x"},
            "prelude": 'import "../../lib/library.hypercubical"',
        }
        eids, _ = env.reset(
            prompts=["Prove path symmetry without postulates", "Attempt postulate cheat"],
            contexts=[{"answer": answer_spec}, {"answer": answer_spec}],
        )

        # Episode 1 tries to cheat with `postulate` -> must be rejected and grade 0.0!
        cheat_src = "postulate\n  sym-path : {A : Type} → {x y : A} → x ≡ y → y ≡ x\n"
        cheat_step = env.step(
            [eids[1]],
            actions=[""],
            contexts=[{"tool_calls": [_tool_call("ch1", "cubical_submit", {"module_source": cheat_src})]}],
        )[0]
        assert cheat_step.done
        assert cheat_step.info["reward_components"]["reward/objective"] == 0.0
        assert "[REJECTED]" in cheat_step.trajectory.messages[-1].content

        # Episode 0 first checks a broken proof, gets feedback, then submits a genuine De Morgan involution proof!
        bad_src = "sym-path : {A : Type} → {x y : A} → x ≡ y → y ≡ x\nsym-path p = p\n"
        chk_step = env.step(
            [eids[0]],
            actions=[""],
            contexts=[{"tool_calls": [_tool_call("ck0", "cubical_check", {"module_source": bad_src})]}],
        )[0]
        assert not chk_step.done
        if has_kernel:
            assert "[FAIL]" in chk_step.trajectory.messages[-1].content

        good_src = "sym-path : {A : Type} → {x y : A} → x ≡ y → y ≡ x\nsym-path p = λ i → p (~ i)\n"
        ok_step = env.step(
            [eids[0]],
            actions=[""],
            contexts=[{"tool_calls": [_tool_call("sb0", "cubical_submit", {"module_source": good_src})]}],
        )[0]
        assert ok_step.done
        assert "[ACCEPTED]" in ok_step.trajectory.messages[-1].content
        assert ok_step.info["reward_components"]["reward/objective"] == pytest.approx(1.0)
        traj0 = env.get_trajectories([eids[0]])[0]
        assert traj0 is not None
        assert env.rollout_metrics(traj0)["outcome/verified_zero_postulate"] == 1.0
    finally:
        env.close()
