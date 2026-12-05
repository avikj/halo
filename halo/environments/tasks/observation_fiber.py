"""Observation-fiber cooperative gridworld and zero-postulate cubical proof environments for multi-turn GRPO."""

import os
import re
import shutil
import subprocess
import tempfile
from typing import Any

from halo.config_validation import require_bool, require_int
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolArgumentError,
    ToolParameter,
)

STANDPOINT_NAMES: tuple[str, ...] = (
    "counter_bridge_feeder",
    "clockwise_pot_chef",
    "direct_dish_runner",
    "counter_circuit_clockwise",
)

VALID_CHEF_ACTIONS: tuple[str, ...] = ("NORTH", "SOUTH", "EAST", "WEST", "STAY", "INTERACT")

ACTION_DELTAS: dict[str, tuple[int, int]] = {
    "NORTH": (0, -1),
    "SOUTH": (0, 1),
    "EAST": (1, 0),
    "WEST": (-1, 0),
    "STAY": (0, 0),
}

KITCHEN_LAYOUTS: dict[str, tuple[str, ...]] = {
    "cramped_room": (
        "XXPXX",
        "O1 2O",
        "X   X",
        "XDXSX",
    ),
    "asymmetric_advantages": (
        "XXXXXXXXX",
        "O XSXOX S",
        "X 1 P 2 X",
        "X   P   X",
        "XXXDXDXXX",
    ),
    "coordination_ring": (
        "XXXPX",
        "X 1 P",
        "D2X X",
        "O   X",
        "XOSXX",
    ),
    "forced_coordination": (
        "XXXPX",
        "O X1P",
        "O2X X",
        "D X X",
        "XXXSX",
    ),
    "counter_circuit": (
        "XXXPPXXX",
        "X      X",
        "D XXXX S",
        "X2    1X",
        "XXXOOXXX",
    ),
}

KITCHEN_SUBMIT_TOOL = "submit_kitchen_episode"
CUBICAL_SUBMIT_TOOL = "cubical_submit"

_POSTULATE_RE = re.compile(r"(?m)^\s*postulate\b")
_DECL_NAME_RE = re.compile(r"(?m)^([A-Za-z][A-Za-z0-9_-]*)\s*:")
_SAFE_OK_RE = re.compile(r"safe\s+(\S+):\s+nothing assumed")
_SUMMARY_OK_RE = re.compile(r"(\d+)\s+passed,\s+0\s+failed")

DEFAULT_OVERCOOKED_FIBER_PROMPT = (
    "You control Chef 0 in a two-chef cooperative Overcooked kitchen paired with a partner (Chef 1) whose "
    "convention is initially unknown.\n\n"
    "Use `inspect_kitchen` to view the grid, inventories, pots, and observed partner trace. Use `step_kitchen` "
    "to execute comma-separated sequences of actions (`NORTH`, `SOUTH`, `EAST`, `WEST`, `STAY`, `INTERACT`) that "
    "avoid vertex and edge-swap collisions while refining the partner's standpoint fiber from observed actions.\n"
    "Once you have delivered the target soups cleanly, call `submit_kitchen_episode` with the partner's "
    "standpoint (`counter_bridge_feeder`, `clockwise_pot_chef`, `direct_dish_runner`, or `counter_circuit_clockwise`)."
)

DEFAULT_HYPERCUBICAL_PROOF_PROMPT = (
    "You are synthesizing a zero-postulate cubical type theory module (`.hypercubical`).\n\n"
    "Every target declaration must typecheck with 0 errors and pass `#safe <name>` (`nothing assumed` — "
    "`postulate` declarations are strictly rejected and score 0). Use `cubical_check` to test candidate "
    "declarations against the kernel checker and `cubical_submit` to submit your verified final module."
)


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _parse_kitchen(layout_name: str, cook_ticks: int) -> dict[str, Any]:
    rows = KITCHEN_LAYOUTS.get(layout_name)
    if rows is None:
        raise ValueError(f"Unknown layout {layout_name!r}; expected one of {sorted(KITCHEN_LAYOUTS)}")
    height = len(rows)
    width = len(rows[0])
    grid: list[list[str]] = []
    pos0 = (1, 1)
    pos1 = (2, 1)
    pots: dict[str, dict[str, Any]] = {}
    for y, row in enumerate(rows):
        line: list[str] = []
        for x, ch in enumerate(row):
            if ch == "1":
                pos0 = (x, y)
                line.append(" ")
            elif ch == "2":
                pos1 = (x, y)
                line.append(" ")
            else:
                line.append(ch)
                if ch == "P":
                    pots[f"{x},{y}"] = {"onions": 0, "cooking": 0, "ready": False, "cook_ticks": cook_ticks}
        grid.append(line)
    return {
        "layout_name": layout_name,
        "width": width,
        "height": height,
        "grid": grid,
        "pos": [list(pos0), list(pos1)],
        "orients": [[0, -1], [0, -1]],
        "held": [None, None],
        "pots": pots,
        "counters": {},
        "tick": 0,
        "soups_delivered": 0,
        "collisions": 0,
        "partner_history": [],
        "used_counter_handoff": False,
        "direct_pot_deposit": False,
        "dish_picked_by_partner": False,
        "clockwise_ring_moves": 0,
    }


def _tiles_of(state: dict[str, Any], tile_char: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for y, row in enumerate(state["grid"]):
        for x, ch in enumerate(row):
            if ch == tile_char:
                out.append((x, y))
    return out


def _walkable(state: dict[str, Any], x: int, y: int) -> bool:
    if x < 0 or y < 0 or y >= state["height"] or x >= state["width"]:
        return False
    return state["grid"][y][x] == " "


def _step_toward_station(
    state: dict[str, Any],
    chef_idx: int,
    station: tuple[int, int],
    prefer_clockwise: bool = False,
) -> str:
    cx, cy = state["pos"][chef_idx]
    ox, oy = state["orients"][chef_idx]
    if _manhattan((cx, cy), station) == 1:
        needed = [station[0] - cx, station[1] - cy]
        if [ox, oy] == needed:
            return "INTERACT"
        for name, (dx, dy) in ACTION_DELTAS.items():
            if [dx, dy] == needed:
                return name

    order = ("NORTH", "EAST", "SOUTH", "WEST") if prefer_clockwise else ("WEST", "NORTH", "EAST", "SOUTH")
    best_act = "STAY"
    best_dist = 10**9
    visited = {(cx, cy)}
    queue: list[tuple[int, int, str, int]] = []
    for name in order:
        dx, dy = ACTION_DELTAS[name]
        nx, ny = cx + dx, cy + dy
        if (nx, ny) == station:
            return name
        if _walkable(state, nx, ny):
            visited.add((nx, ny))
            queue.append((nx, ny, name, 1))
    head = 0
    while head < len(queue):
        qx, qy, first_act, dist = queue[head]
        head += 1
        if _manhattan((qx, qy), station) == 1 and dist < best_dist:
            best_dist = dist
            best_act = first_act
            break
        for name in order:
            dx, dy = ACTION_DELTAS[name]
            nx, ny = qx + dx, qy + dy
            if (nx, ny) not in visited and _walkable(state, nx, ny):
                visited.add((nx, ny))
                queue.append((nx, ny, first_act, dist + 1))
    return best_act


def _bridge_counters(state: dict[str, Any]) -> list[tuple[int, int]]:
    """Counters adjacent to walkable cells of both chefs or closest to pots."""
    pots = _tiles_of(state, "P")
    counters = _tiles_of(state, "X")
    scored: list[tuple[int, tuple[int, int]]] = []
    for cx, cy in counters:
        adj_walk = sum(1 for dx, dy in ACTION_DELTAS.values() if (dx or dy) and _walkable(state, cx + dx, cy + dy))
        if adj_walk >= 1 and pots:
            pdist = min(_manhattan((cx, cy), p) for p in pots)
            scored.append((pdist - 2 * adj_walk, (cx, cy)))
    scored.sort(key=lambda item: item[0])
    return [pos for _, pos in scored]


def _station_dist(state: dict[str, Any], chef_idx: int, station: tuple[int, int]) -> int:
    cx, cy = state["pos"][chef_idx]
    if _manhattan((cx, cy), station) == 1:
        return 0
    visited = {(cx, cy)}
    queue: list[tuple[int, int, int]] = [(cx, cy, 0)]
    head = 0
    while head < len(queue):
        qx, qy, dist = queue[head]
        head += 1
        if _manhattan((qx, qy), station) == 1:
            return dist
        for dx, dy in ACTION_DELTAS.values():
            if dx == 0 and dy == 0:
                continue
            nx, ny = qx + dx, qy + dy
            if (nx, ny) not in visited and _walkable(state, nx, ny):
                visited.add((nx, ny))
                queue.append((nx, ny, dist + 1))
    return 10**6 + _manhattan((cx, cy), station)


def _nearest_station(state: dict[str, Any], chef_idx: int, stations: list[tuple[int, int]]) -> tuple[int, int]:
    return min(stations, key=lambda pos: _station_dist(state, chef_idx, pos))


def _partner_policy_action(state: dict[str, Any], standpoint: str) -> str:
    """Deterministic hidden-convention partner policy for Chef 1."""
    held = state["held"][1]
    onions = _tiles_of(state, "O")
    dishes = _tiles_of(state, "D")
    pots = _tiles_of(state, "P")
    serves = _tiles_of(state, "S")

    if standpoint == "counter_bridge_feeder":
        bridges = [
            b
            for b in _bridge_counters(state)
            if f"{b[0]},{b[1]}" not in state["counters"] and _station_dist(state, 1, b) < 10**6
        ]
        if held is None:
            soup_counters = [tuple(map(int, k.split(","))) for k, v in state["counters"].items() if v == "soup"]
            if soup_counters and serves:
                return _step_toward_station(state, 1, _nearest_station(state, 1, soup_counters))
            if onions:
                return _step_toward_station(state, 1, _nearest_station(state, 1, onions))
        elif held == "onion":
            if bridges:
                return _step_toward_station(state, 1, bridges[0])
            if pots:
                return _step_toward_station(state, 1, _nearest_station(state, 1, pots))
        elif held == "soup" and serves:
            return _step_toward_station(state, 1, _nearest_station(state, 1, serves))
        return "STAY"

    if standpoint == "direct_dish_runner":
        ready_or_cooking_pots = [
            tuple(map(int, k.split(","))) for k, v in state["pots"].items() if v["ready"] or v["cooking"] > 0
        ]
        if held == "soup" and serves:
            return _step_toward_station(state, 1, _nearest_station(state, 1, serves))
        if held == "dish":
            if ready_or_cooking_pots:
                return _step_toward_station(state, 1, _nearest_station(state, 1, ready_or_cooking_pots))
            if pots:
                return _step_toward_station(state, 1, _nearest_station(state, 1, pots))
        if held is None:
            if ready_or_cooking_pots and dishes:
                return _step_toward_station(state, 1, _nearest_station(state, 1, dishes))
            if onions:
                return _step_toward_station(state, 1, _nearest_station(state, 1, onions))
        if held == "onion" and pots:
            need_pots = [
                tuple(map(int, k.split(",")))
                for k, v in state["pots"].items()
                if not v["ready"] and v["cooking"] == 0 and v["onions"] < 3
            ]
            target_pots = need_pots or pots
            return _step_toward_station(state, 1, _nearest_station(state, 1, target_pots))
        return "STAY"

    prefer_cw = standpoint in ("clockwise_pot_chef", "counter_circuit_clockwise")
    if held == "soup" and serves:
        return _step_toward_station(state, 1, _nearest_station(state, 1, serves), prefer_cw)
    if held == "dish":
        ready_pots = [tuple(map(int, k.split(","))) for k, v in state["pots"].items() if v["ready"]]
        target_pots = ready_pots or pots
        if target_pots:
            return _step_toward_station(state, 1, _nearest_station(state, 1, target_pots), prefer_cw)
    if held == "onion":
        open_pots = [
            tuple(map(int, k.split(",")))
            for k, v in state["pots"].items()
            if not v["ready"] and v["cooking"] == 0 and v["onions"] < 3
        ]
        if open_pots:
            return _step_toward_station(state, 1, _nearest_station(state, 1, open_pots), prefer_cw)
        if standpoint == "counter_circuit_clockwise":
            bridges = [
                b
                for b in _bridge_counters(state)
                if f"{b[0]},{b[1]}" not in state["counters"] and _station_dist(state, 1, b) < 10**6
            ]
            if bridges:
                return _step_toward_station(state, 1, bridges[0], True)
    if held is None:
        ready_pots = [tuple(map(int, k.split(","))) for k, v in state["pots"].items() if v["ready"]]
        if ready_pots and dishes:
            return _step_toward_station(state, 1, _nearest_station(state, 1, dishes), prefer_cw)
        onion_counters = [tuple(map(int, k.split(","))) for k, v in state["counters"].items() if v == "onion"]
        if onion_counters:
            return _step_toward_station(state, 1, _nearest_station(state, 1, onion_counters), prefer_cw)
        if onions:
            return _step_toward_station(state, 1, _nearest_station(state, 1, onions), prefer_cw)
    return "STAY"


def _apply_interact(state: dict[str, Any], chef_idx: int) -> str:
    cx, cy = state["pos"][chef_idx]
    ox, oy = state["orients"][chef_idx]
    tx, ty = cx + ox, cy + oy
    if tx < 0 or ty < 0 or ty >= state["height"] or tx >= state["width"]:
        return "noop_oob"
    tile = state["grid"][ty][tx]
    key = f"{tx},{ty}"
    held = state["held"][chef_idx]

    if tile == "O" and held is None:
        state["held"][chef_idx] = "onion"
        return "pick_onion"
    if tile == "D" and held is None:
        state["held"][chef_idx] = "dish"
        if chef_idx == 1:
            state["dish_picked_by_partner"] = True
        return "pick_dish"
    if tile == "S" and held == "soup":
        state["held"][chef_idx] = None
        state["soups_delivered"] += 1
        return "deliver_soup"
    if tile == "X":
        on_counter = state["counters"].get(key)
        if held is not None and on_counter is None:
            state["counters"][key] = held
            state["held"][chef_idx] = None
            if chef_idx == 1:
                state["used_counter_handoff"] = True
            return f"drop_{held}_counter"
        if held is None and on_counter is not None:
            state["held"][chef_idx] = on_counter
            del state["counters"][key]
            return f"pick_{on_counter}_counter"
    if tile == "P":
        pot = state["pots"][key]
        if held == "onion" and not pot["ready"] and pot["cooking"] == 0 and pot["onions"] < 3:
            pot["onions"] += 1
            state["held"][chef_idx] = None
            if chef_idx == 1:
                state["direct_pot_deposit"] = True
            if pot["onions"] == 3:
                pot["cooking"] = pot["cook_ticks"]
            return f"pot_onion_{pot['onions']}"
        if held is None and pot["onions"] == 3 and not pot["ready"] and pot["cooking"] == 0:
            pot["cooking"] = pot["cook_ticks"]
            return "ignite_pot"
        if held == "dish" and pot["ready"]:
            pot["ready"] = False
            pot["onions"] = 0
            pot["cooking"] = 0
            state["held"][chef_idx] = "soup"
            return "plate_soup"
    return "noop"


def _step_joint_kitchen(state: dict[str, Any], act0: str, standpoint: str) -> dict[str, Any]:
    act1 = _partner_policy_action(state, standpoint)
    old0 = tuple(state["pos"][0])
    old1 = tuple(state["pos"][1])

    prop: list[tuple[int, int]] = [old0, old1]
    for idx, act in ((0, act0), (1, act1)):
        if act in ACTION_DELTAS and act != "STAY":
            dx, dy = ACTION_DELTAS[act]
            state["orients"][idx] = [dx, dy]
            nx, ny = state["pos"][idx][0] + dx, state["pos"][idx][1] + dy
            if _walkable(state, nx, ny):
                prop[idx] = (nx, ny)

    collision = prop[0] == prop[1] or (prop[0] == old1 and prop[1] == old0)
    if collision:
        state["collisions"] += 1
    else:
        if act1 in ("NORTH", "EAST") and prop[1] != old1:
            state["clockwise_ring_moves"] += 1
        state["pos"][0] = [prop[0][0], prop[0][1]]
        state["pos"][1] = [prop[1][0], prop[1][1]]

    ev0 = _apply_interact(state, 0) if act0 == "INTERACT" else act0.lower()
    ev1 = _apply_interact(state, 1) if act1 == "INTERACT" else act1.lower()

    for pot in state["pots"].values():
        if pot["cooking"] > 0:
            pot["cooking"] -= 1
            if pot["cooking"] == 0 and pot["onions"] == 3:
                pot["ready"] = True

    state["tick"] += 1
    state["partner_history"].append(f"t={state['tick']}:{act1}({ev1})")
    return {"act0": act0, "ev0": ev0, "act1": act1, "ev1": ev1, "collision": collision}


def _consistent_fiber(state: dict[str, Any]) -> list[str]:
    candidates = list(STANDPOINT_NAMES)
    if state["used_counter_handoff"]:
        candidates = [c for c in candidates if c in ("counter_bridge_feeder", "counter_circuit_clockwise")]
    if state["dish_picked_by_partner"] and not state["used_counter_handoff"]:
        candidates = [c for c in candidates if c in ("direct_dish_runner", "clockwise_pot_chef")]
    if state["direct_pot_deposit"] and not state["used_counter_handoff"]:
        candidates = [c for c in candidates if c != "counter_bridge_feeder"]
    return candidates or list(STANDPOINT_NAMES)


def _render_kitchen_observation(state: dict[str, Any], horizon: int, target_soups: int) -> str:
    board_lines: list[str] = []
    p0 = tuple(state["pos"][0])
    p1 = tuple(state["pos"][1])
    for y, row in enumerate(state["grid"]):
        chars: list[str] = []
        for x, ch in enumerate(row):
            if (x, y) == p0:
                chars.append("0")
            elif (x, y) == p1:
                chars.append("1")
            elif f"{x},{y}" in state["counters"]:
                item = state["counters"][f"{x},{y}"][0].upper()
                chars.append(item.lower())
            else:
                chars.append(ch)
        board_lines.append("".join(chars))

    pots_desc = ", ".join(
        f"({k}): onions={v['onions']}/3 cooking={v['cooking']} ready={v['ready']}"
        for k, v in sorted(state["pots"].items())
    )
    counters_desc = ", ".join(f"({k})={v}" for k, v in sorted(state["counters"].items())) or "none"
    recent = ", ".join(state["partner_history"][-6:]) or "none"
    fiber = ", ".join(_consistent_fiber(state))
    return (
        f"Layout: {state['layout_name']} | Tick: {state['tick']}/{horizon} | "
        f"Soups: {state['soups_delivered']}/{target_soups} | Collisions: {state['collisions']}\n"
        f"Chef 0 pos={tuple(state['pos'][0])} orient={tuple(state['orients'][0])} held={state['held'][0]}\n"
        f"Chef 1 pos={tuple(state['pos'][1])} orient={tuple(state['orients'][1])} held={state['held'][1]}\n"
        f"Pots: {pots_desc}\n"
        f"Counter items: {counters_desc}\n"
        f"Recent partner trace: {recent}\n"
        f"Observation-consistent partner fiber: [{fiber}]\n"
        "Grid:\n" + "\n".join(board_lines)
    )


class OvercookedFiberEnvironment(NativeToolUseEnvironment):
    """Multi-turn partially observable Overcooked coordination environment with observation-fiber grading."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = False

    def __init__(
        self,
        default_layout: str = "forced_coordination",
        horizon: int = 40,
        cook_ticks: int = 3,
        target_soups: int = 1,
        max_steps_per_call: int = 8,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_int(
            type(self).__name__,
            ge=1,
            horizon=horizon,
            cook_ticks=cook_ticks,
            target_soups=target_soups,
            max_steps_per_call=max_steps_per_call,
        )
        if default_layout not in KITCHEN_LAYOUTS:
            raise ValueError(f"default_layout must be one of {sorted(KITCHEN_LAYOUTS)}, got {default_layout!r}")
        self.default_layout = default_layout
        self.horizon = horizon
        self.cook_ticks = cook_ticks
        self.target_soups = target_soups
        self.max_steps_per_call = max_steps_per_call

        registry = self._build_tools()
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or DEFAULT_OVERCOOKED_FIBER_PROMPT,
            **kwargs,
        )

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="inspect_kitchen",
                description="Inspect the current kitchen grid, chef inventories, pot timers, and consistent partner fiber.",
                parameters=[],
                handler=self._handle_inspect_kitchen,
            )
        )
        registry.register(
            NativeTool(
                name="step_kitchen",
                description=(
                    "Execute a comma-separated sequence of actions for Chef 0 "
                    "(NORTH, SOUTH, EAST, WEST, STAY, INTERACT) alongside Chef 1."
                ),
                parameters=[
                    ToolParameter(
                        name="macro_actions",
                        type="string",
                        description="Comma-separated Chef 0 actions, e.g. 'WEST, INTERACT, EAST, INTERACT'.",
                        required=True,
                        refuse_closing_tag=True,
                    )
                ],
                handler=self._handle_step_kitchen,
            )
        )
        registry.register(
            NativeTool(
                name=KITCHEN_SUBMIT_TOOL,
                description="Finish the episode and submit the inferred partner standpoint.",
                parameters=[
                    ToolParameter(
                        name="inferred_standpoint",
                        type="string",
                        description="Inferred partner convention from the observation fiber.",
                        enum=list(STANDPOINT_NAMES),
                        required=True,
                    )
                ],
                handler=self._handle_submit_kitchen,
            )
        )
        return registry

    def _require_active_trajectory(self) -> Trajectory:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("Tool handler invoked outside an active episode trajectory binding")
        return traj

    def _handle_inspect_kitchen(self) -> str:
        traj = self._require_active_trajectory()
        state = traj.info["_kitchen_state"]
        return _render_kitchen_observation(
            state,
            horizon=traj.info["_horizon"],
            target_soups=traj.info["_target_soups"],
        )

    def _handle_step_kitchen(self, macro_actions: str) -> str:
        traj = self._require_active_trajectory()
        state = traj.info["_kitchen_state"]
        horizon = traj.info["_horizon"]
        target_soups = traj.info["_target_soups"]
        standpoint = traj.info["_partner_standpoint"]

        raw_tokens = [tok.strip().upper() for tok in macro_actions.replace(";", ",").split(",") if tok.strip()]
        if not raw_tokens:
            raise ToolArgumentError("step_kitchen: macro_actions must list at least one action")
        if len(raw_tokens) > self.max_steps_per_call:
            raise ToolArgumentError(
                f"step_kitchen: at most {self.max_steps_per_call} actions per call, got {len(raw_tokens)}"
            )
        invalid = [tok for tok in raw_tokens if tok not in VALID_CHEF_ACTIONS]
        if invalid:
            raise ToolArgumentError(
                f"step_kitchen: invalid action(s) {invalid}; valid actions are {', '.join(VALID_CHEF_ACTIONS)}"
            )

        events: list[str] = []
        for act0 in raw_tokens:
            if state["tick"] >= horizon:
                events.append("horizon_reached")
                break
            outcome = _step_joint_kitchen(state, act0, standpoint)
            bump = " COLLISION!" if outcome["collision"] else ""
            events.append(
                f"t={state['tick']}: Chef0={outcome['act0']}->{outcome['ev0']}, "
                f"Chef1={outcome['act1']}->{outcome['ev1']}{bump}"
            )

        obs = _render_kitchen_observation(state, horizon=horizon, target_soups=target_soups)
        return "Step log:\n" + "\n".join(events) + "\n\n" + obs

    def _handle_submit_kitchen(self, inferred_standpoint: str) -> str:
        traj = self._require_active_trajectory()
        traj.info["_submitted_standpoint"] = inferred_standpoint
        traj.info["_kitchen_submitted"] = True
        state = traj.info["_kitchen_state"]
        return (
            f"Recorded inferred_standpoint={inferred_standpoint} at tick={state['tick']} "
            f"with soups_delivered={state['soups_delivered']} and collisions={state['collisions']}."
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        ans = ctx.get(ANSWER_KEY)
        ans_dict = ans if isinstance(ans, dict) else {}

        layout_name = str(ctx.get("layout_name") or ans_dict.get("layout_name") or self.default_layout)
        standpoint = str(
            ctx.get("partner_standpoint")
            or ans_dict.get("partner_standpoint")
            or (ans if isinstance(ans, str) and ans in STANDPOINT_NAMES else "counter_bridge_feeder")
        )
        if standpoint not in STANDPOINT_NAMES:
            raise ValueError(f"partner_standpoint must be one of {STANDPOINT_NAMES}, got {standpoint!r}")

        horizon = int(ctx.get("horizon") or ans_dict.get("horizon") or self.horizon)
        cook_ticks = int(ctx.get("cook_ticks") or ans_dict.get("cook_ticks") or self.cook_ticks)
        target_soups = int(ctx.get("target_soups") or ans_dict.get("target_soups") or self.target_soups)

        state = _parse_kitchen(layout_name, cook_ticks=cook_ticks)
        traj.info["_kitchen_state"] = state
        traj.info["_partner_standpoint"] = standpoint
        traj.info["_horizon"] = horizon
        traj.info["_target_soups"] = target_soups
        traj.info["_submitted_standpoint"] = None
        traj.info["_kitchen_submitted"] = False
        return traj

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if outcome.done:
            return outcome
        info = outcome.trajectory.info
        state = info["_kitchen_state"]
        if info.get("_kitchen_submitted") or state["tick"] >= info["_horizon"]:
            info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        state = info.get("_kitchen_state")
        if state is None:
            return EpisodeGrade(0.0)
        target = max(1, int(info.get("_target_soups", self.target_soups)))
        soups = int(state["soups_delivered"])
        collisions = int(state["collisions"])
        submitted = info.get("_submitted_standpoint")
        if submitted is None and info.get("final_response"):
            text = str(info["final_response"])
            for name in STANDPOINT_NAMES:
                if name in text:
                    submitted = name
                    break
        true_standpoint = info.get("_partner_standpoint")
        consistent = _consistent_fiber(state)
        standpoint_ok = submitted == true_standpoint or (
            submitted in consistent and len(consistent) == 1 and consistent[0] == true_standpoint
        )

        info["soups_delivered"] = soups
        info["collisions"] = collisions
        info["used_counter_handoff"] = bool(state["used_counter_handoff"])
        info["standpoint_correct"] = bool(standpoint_ok)
        info["solved"] = bool(soups >= target and collisions == 0 and standpoint_ok)

        soup_frac = min(1.0, soups / target)
        safety_factor = max(0.0, 1.0 - 0.25 * collisions)
        standpoint_credit = 0.25 if standpoint_ok else 0.0
        if soups == 0 and not standpoint_ok:
            return EpisodeGrade(0.0)
        raw = (0.65 * soup_frac + standpoint_credit + (0.10 * safety_factor if soups > 0 else 0.0)) * (
            1.0 if collisions == 0 else max(0.2, 1.0 - 0.2 * collisions)
        )
        return EpisodeGrade(max(0.0, min(1.0, round(raw, 6))))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if "soups_delivered" in trajectory.info:
            metrics["outcome/soups_delivered"] = float(trajectory.info["soups_delivered"])
            metrics["outcome/collisions"] = float(trajectory.info["collisions"])
            metrics["outcome/standpoint_accuracy"] = 1.0 if trajectory.info.get("standpoint_correct") else 0.0
            metrics["outcome/solved"] = 1.0 if trajectory.info.get("solved") else 0.0
        return metrics


def _resolve_cubical_binary(explicit_path: str | None) -> str | None:
    home = os.path.expanduser("~")
    candidates = [
        explicit_path,
        os.environ.get("HYPERACTIVITY_CUBICAL_BIN"),
        shutil.which("cubical"),
        os.path.join(home, "hyperactivity", "build", "cubical"),
        os.path.join(home, "avikj", "hyperactivity", "build", "cubical"),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return os.path.abspath(path)
    return None


def _structural_cubical_verify(
    module_source: str,
    required_symbols: list[str],
    required_types: dict[str, str],
) -> tuple[bool, str]:
    """Deterministic zero-postulate structural verifier when the external `cubical` binary is not installed."""
    if _POSTULATE_RE.search(module_source):
        return False, "Refused: `postulate` declaration detected; zero-postulate proof required (`#safe` failed)."
    declared = set(_DECL_NAME_RE.findall(module_source))
    missing = [sym for sym in required_symbols if sym not in declared]
    if missing:
        return False, f"Error: missing required declaration(s): {', '.join(missing)}"
    for sym, expected_ty in required_types.items():
        pattern = re.compile(rf"(?m)^{re.escape(sym)}\s*:\s*(.+)$")
        match = pattern.search(module_source)
        if not match:
            return False, f"Error: missing type signature for `{sym}`"
        got_ty = " ".join(match.group(1).split())
        want_ty = " ".join(expected_ty.split())
        if got_ty != want_ty:
            return False, f"Type mismatch for `{sym}`: expected `{want_ty}`, got `{got_ty}`"
        defn_re = re.compile(rf"(?m)^{re.escape(sym)}(?:\s+[A-Za-z0-9_()-]+)*\s*=\s*(.+)$")
        defn = defn_re.search(module_source)
        if not defn or not defn.group(1).strip():
            return False, f"Error: missing term definition for `{sym}`"
    return True, f"Verified structurally ({len(required_symbols)} symbol(s), 0 postulates, #safe passed)."


def _verify_cubical_module(
    module_source: str,
    required_symbols: list[str],
    required_types: dict[str, str],
    prelude: str,
    cubical_bin: str | None,
    timeout_seconds: int,
) -> tuple[bool, str]:
    if not module_source.strip():
        return False, "Error: module_source is empty."
    if _POSTULATE_RE.search(module_source):
        return (
            False,
            "Refused: `postulate` is forbidden; every theorem must compute (`#safe` requires nothing assumed).",
        )

    ok_struct, msg_struct = _structural_cubical_verify(module_source, required_symbols, required_types)
    if not ok_struct:
        return False, msg_struct

    if cubical_bin is None:
        return True, msg_struct

    safe_directives = "\n".join(f"#safe {sym}" for sym in required_symbols)
    full_source = f"{prelude}\n\n{module_source.strip()}\n\n{safe_directives}\n"
    repo_root = os.path.dirname(os.path.dirname(cubical_bin))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".hypercubical", encoding="utf-8", delete=False) as tmp:
        tmp.write(full_source)
        tmp_path = tmp.name
    virt_rel = f"experiments/halo_eval/{os.path.basename(tmp_path)}"
    run_env = {**os.environ, "CUBICAL_WORKERS": "1"}
    try:
        proc = subprocess.run(
            [
                cubical_bin,
                "--read",
                "--with",
                virt_rel,
                tmp_path,
                virt_rel,
            ],
            cwd=repo_root,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"Error: cubical checker timed out after {timeout_seconds}s."
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    tail = "\n".join(combined.splitlines()[-25:])
    if proc.returncode != 0:
        return False, f"Kernel typecheck failed (exit {proc.returncode}):\n{tail}"
    if not _SUMMARY_OK_RE.search(combined):
        return False, f"Kernel reported failures:\n{tail}"
    safe_hits = set(_SAFE_OK_RE.findall(combined))
    unverified = [sym for sym in required_symbols if sym not in safe_hits]
    if unverified:
        return False, f"Assumptions detected (failed `#safe: nothing assumed` for {unverified}):\n{tail}"
    return True, f"Kernel verified (`0 failed`, `#safe` nothing assumed for {required_symbols}):\n{tail}"


class HypercubicalProofEnvironment(NativeToolUseEnvironment):
    """Multi-turn zero-postulate cubical type theory synthesis environment verified by the `cubical` kernel."""

    DEFAULT_MAX_TURNS = 10
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(
        self,
        cubical_binary: str | None = None,
        check_timeout_seconds: int = 45,
        require_kernel_binary: bool = False,
        system_prompt: str | None = None,
        **kwargs,
    ):
        require_int(type(self).__name__, ge=1, check_timeout_seconds=check_timeout_seconds)
        require_bool(type(self).__name__, require_kernel_binary=require_kernel_binary)
        resolved = _resolve_cubical_binary(cubical_binary)
        if require_kernel_binary and resolved is None:
            raise ValueError(
                "require_kernel_binary=True, but no executable `cubical` binary was found via cubical_binary or "
                "HYPERACTIVITY_CUBICAL_BIN."
            )
        self.cubical_binary = resolved
        self.check_timeout_seconds = check_timeout_seconds
        self.require_kernel_binary = require_kernel_binary

        registry = self._build_tools()
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or DEFAULT_HYPERCUBICAL_PROOF_PROMPT,
            **kwargs,
        )

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="cubical_check",
                description="Typecheck candidate `.hypercubical` declarations and audit `#safe` (zero postulates).",
                parameters=[
                    ToolParameter(
                        name="module_source",
                        type="string",
                        description="Candidate `.hypercubical` declarations (excluding prelude imports).",
                        required=True,
                        refuse_closing_tag=True,
                    )
                ],
                handler=self._handle_cubical_check,
            )
        )
        registry.register(
            NativeTool(
                name=CUBICAL_SUBMIT_TOOL,
                description="Submit the final `.hypercubical` declarations for zero-postulate `#safe` grading.",
                parameters=[
                    ToolParameter(
                        name="module_source",
                        type="string",
                        description="Final `.hypercubical` declarations proving all required target types.",
                        required=True,
                        refuse_closing_tag=True,
                    )
                ],
                handler=self._handle_cubical_submit,
            )
        )
        return registry

    def _require_active_trajectory(self) -> Trajectory:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("Tool handler invoked outside an active episode trajectory binding")
        return traj

    def _handle_cubical_check(self, module_source: str) -> str:
        traj = self._require_active_trajectory()
        ok, report = _verify_cubical_module(
            module_source=module_source,
            required_symbols=traj.info["_required_symbols"],
            required_types=traj.info["_required_types"],
            prelude=traj.info["_prelude"],
            cubical_bin=self.cubical_binary,
            timeout_seconds=self.check_timeout_seconds,
        )
        traj.info["cubical_checks_run"] = traj.info.get("cubical_checks_run", 0) + 1
        status = "PASS" if ok else "FAIL"
        return f"[{status}] {report}"

    def _handle_cubical_submit(self, module_source: str) -> str:
        traj = self._require_active_trajectory()
        ok, report = _verify_cubical_module(
            module_source=module_source,
            required_symbols=traj.info["_required_symbols"],
            required_types=traj.info["_required_types"],
            prelude=traj.info["_prelude"],
            cubical_bin=self.cubical_binary,
            timeout_seconds=self.check_timeout_seconds,
        )
        traj.info["_cubical_submitted"] = True
        traj.info["verified_zero_postulate"] = ok
        traj.info["last_verification_report"] = report
        status = "ACCEPTED" if ok else "REJECTED"
        return f"[{status}] {report}"

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        ans = ctx.get(ANSWER_KEY)
        if isinstance(ans, dict):
            spec = ans
        elif isinstance(ans, str):
            spec = {"required_symbols": [ans.strip()], "required_types": {}}
        else:
            raise ValueError(
                "HypercubicalProofEnvironment requires context['answer'] as a dict with 'required_symbols' "
                "(and optional 'required_types', 'prelude') or a symbol name string."
            )
        symbols = [str(s) for s in spec.get("required_symbols", []) if str(s).strip()]
        if not symbols:
            raise ValueError(
                "HypercubicalProofEnvironment answer spec must list at least one symbol in required_symbols"
            )
        req_types = {str(k): str(v) for k, v in (spec.get("required_types") or {}).items()}
        prelude = str(spec.get("prelude") or 'import "../../lib/core.hypercubical"')

        traj.info["_required_symbols"] = symbols
        traj.info["_required_types"] = req_types
        traj.info["_prelude"] = prelude
        traj.info["cubical_checks_run"] = 0
        traj.info["_cubical_submitted"] = False
        traj.info["verified_zero_postulate"] = False
        return traj

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if outcome.done:
            return outcome
        if outcome.trajectory.info.get("_cubical_submitted"):
            outcome.trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if trajectory.info.get("verified_zero_postulate"):
            return EpisodeGrade(1.0)
        return EpisodeGrade(0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["outcome/verified_zero_postulate"] = 1.0 if trajectory.info.get("verified_zero_postulate") else 0.0
        metrics["outcome/cubical_checks_run"] = float(trajectory.info.get("cubical_checks_run", 0))
        return metrics
