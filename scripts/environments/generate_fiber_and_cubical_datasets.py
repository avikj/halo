#!/usr/bin/env python3
"""Generate multi-difficulty JSONL datasets for `overcooked_fiber` and `hypercubical_proof` environmental GRPO."""

import argparse
import json
from pathlib import Path

from halo.environments.tasks.observation_fiber import KITCHEN_LAYOUTS, STANDPOINT_NAMES

CUBICAL_CURRICULUM: list[dict] = [
    {
        "id": "path_refl",
        "difficulty": "easy",
        "prompt": (
            "Synthesize a zero-postulate `.hypercubical` definition `refl-path` with exact type:\n"
            "`refl-path : {A : Type} → (x : A) → x ≡ x`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["refl-path"],
            "required_types": {"refl-path": "{A : Type} → (x : A) → x ≡ x"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "path_sym",
        "difficulty": "easy",
        "prompt": (
            "Synthesize a zero-postulate `.hypercubical` definition `sym-path` using De Morgan reversal `~ i`:\n"
            "`sym-path : {A : Type} → {x y : A} → x ≡ y → y ≡ x`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["sym-path"],
            "required_types": {"sym-path": "{A : Type} → {x y : A} → x ≡ y → y ≡ x"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "cong_path",
        "difficulty": "easy",
        "prompt": (
            "Synthesize `ap-path` proving functorial action of functions on cubical paths without postulates:\n"
            "`ap-path : {A B : Type} → (f : A → B) → {x y : A} → x ≡ y → f x ≡ f y`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["ap-path"],
            "required_types": {"ap-path": "{A B : Type} → (f : A → B) → {x y : A} → x ≡ y → f x ≡ f y"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "funext_pointwise",
        "difficulty": "medium",
        "prompt": (
            "Prove cubical function extensionality `fun-ext` in one dimension variable without postulates:\n"
            "`fun-ext : {A B : Type} → {f g : A → B} → ((x : A) → f x ≡ g x) → f ≡ g`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["fun-ext"],
            "required_types": {"fun-ext": "{A B : Type} → {f g : A → B} → ((x : A) → f x ≡ g x) → f ≡ g"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "funext_hap",
        "difficulty": "medium",
        "prompt": (
            "Define `fun-hap` extracting pointwise equality from function equality without postulates:\n"
            "`fun-hap : {A B : Type} → {f g : A → B} → f ≡ g → (x : A) → f x ≡ g x`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["fun-hap"],
            "required_types": {"fun-hap": "{A B : Type} → {f g : A → B} → f ≡ g → (x : A) → f x ≡ g x"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "sym_involutive",
        "difficulty": "medium",
        "prompt": (
            "Prove that De Morgan path reversal is strictly involutive (`sym (sym p) ≡ p`) via `refl` path:\n"
            "`sym-invol : {A : Type} → {x y : A} → (p : x ≡ y) → (λ i → p (~ (~ i))) ≡ p`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["sym-invol"],
            "required_types": {"sym-invol": "{A : Type} → {x y : A} → (p : x ≡ y) → (λ i → p (~ (~ i))) ≡ p"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "pair_path_intro",
        "difficulty": "medium",
        "prompt": (
            "Construct a path in a non-dependent product `A × B` from component paths without postulates:\n"
            "`pair-eq : {A B : Type} → {a0 a1 : A} → {b0 b1 : B} → a0 ≡ a1 → b0 ≡ b1 → Path (A × B) (a0 , b0) (a1 , b1)`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["pair-eq"],
            "required_types": {
                "pair-eq": (
                    "{A B : Type} → {a0 a1 : A} → {b0 b1 : B} → a0 ≡ a1 → b0 ≡ b1 → Path (A × B) (a0 , b0) (a1 , b1)"
                )
            },
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "warrants_monotone",
        "difficulty": "hard",
        "prompt": (
            "Prove observation-fiber warrant monotonicity: if `SafeAt` holds over every state in the observation "
            "fiber `(s : S) → o s ≡ y → P s` and `P` implies `Q` pointwise, then `Q` is warranted across the fiber:\n"
            "`warrant-map : {S Y : Type} → (o : S → Y) → {P Q : S → Type} → ((s : S) → P s → Q s) → "
            "(y : Y) → ((s : S) → o s ≡ y → P s) → (s : S) → o s ≡ y → Q s`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["warrant-map"],
            "required_types": {
                "warrant-map": (
                    "{S Y : Type} → (o : S → Y) → {P Q : S → Type} → ((s : S) → P s → Q s) → "
                    "(y : Y) → ((s : S) → o s ≡ y → P s) → (s : S) → o s ≡ y → Q s"
                )
            },
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "fiber_refinement_sound",
        "difficulty": "hard",
        "prompt": (
            "Prove standpoint-fiber refinement soundness: given two observation maps `o1 : S → Y1` and `o2 : S → Y2`, "
            "a joint-observation warrant `(s : S) → Path (Y1 × Y2) (o1 s , o2 s) (y1 , y2) → P s` yields `P s` from "
            "component observation witnesses `o1 s ≡ y1` and `o2 s ≡ y2`:\n"
            "`fiber-refine : {S Y1 Y2 : Type} → (o1 : S → Y1) → (o2 : S → Y2) → {P : S → Type} → "
            "{y1 : Y1} → {y2 : Y2} → ((s : S) → Path (Y1 × Y2) (o1 s , o2 s) (y1 , y2) → P s) → "
            "(s : S) → o1 s ≡ y1 → o2 s ≡ y2 → P s`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["fiber-refine"],
            "required_types": {
                "fiber-refine": (
                    "{S Y1 Y2 : Type} → (o1 : S → Y1) → (o2 : S → Y2) → {P : S → Type} → "
                    "{y1 : Y1} → {y2 : Y2} → ((s : S) → Path (Y1 × Y2) (o1 s , o2 s) (y1 , y2) → P s) → "
                    "(s : S) → o1 s ≡ y1 → o2 s ≡ y2 → P s"
                )
            },
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
    {
        "id": "bool_not_invol",
        "difficulty": "hard",
        "prompt": (
            "Prove `not (not b) ≡ b` on `Bool` by pattern matching without postulates:\n"
            "`not-invol : (b : Bool) → not (not b) ≡ b`\n"
            "Verify with `cubical_check` and submit with `cubical_submit`."
        ),
        "answer": {
            "required_symbols": ["not-invol"],
            "required_types": {"not-invol": "(b : Bool) → not (not b) ≡ b"},
            "prelude": 'import "../../lib/core.hypercubical"',
        },
    },
]


def build_overcooked_rows(repeats: int) -> list[dict]:
    rows: list[dict] = []
    tiers = [
        ("easy", 36, 2, 1),
        ("medium", 48, 3, 2),
        ("hard", 64, 4, 3),
    ]
    for rep in range(repeats):
        for layout_name in sorted(KITCHEN_LAYOUTS):
            for standpoint in STANDPOINT_NAMES:
                diff, horizon, cook_ticks, target_soups = tiers[rep % len(tiers)]
                prompt = (
                    f"Coordinate as Chef 0 on layout `{layout_name}` (horizon={horizon}, cook_ticks={cook_ticks}) "
                    f"to deliver at least {target_soups} soup(s) with 0 chef collisions while identifying Chef 1's "
                    "hidden standpoint from observed actions. Call `inspect_kitchen`, step with `step_kitchen`, and "
                    "finish via `submit_kitchen_episode`."
                )
                rows.append(
                    {
                        "id": f"oc_{layout_name}_{standpoint}_r{rep}",
                        "difficulty": diff,
                        "prompt": prompt,
                        "layout_name": layout_name,
                        "partner_standpoint": standpoint,
                        "horizon": horizon,
                        "cook_ticks": cook_ticks,
                        "target_soups": target_soups,
                        "answer": {
                            "layout_name": layout_name,
                            "partner_standpoint": standpoint,
                            "horizon": horizon,
                            "cook_ticks": cook_ticks,
                            "target_soups": target_soups,
                        },
                    }
                )
    return rows


def build_cubical_rows(repeats: int) -> list[dict]:
    rows: list[dict] = []
    for rep in range(repeats):
        for item in CUBICAL_CURRICULUM:
            rows.append(
                {
                    "id": f"{item['id']}_r{rep}",
                    "difficulty": item["difficulty"],
                    "prompt": item["prompt"],
                    "answer": item["answer"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/observation_fiber"))
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    oc_path = args.output_dir / "overcooked_fiber_rl.jsonl"
    hc_path = args.output_dir / "hypercubical_proof_rl.jsonl"

    oc_rows = build_overcooked_rows(args.repeats)
    hc_rows = build_cubical_rows(args.repeats * 2)

    with oc_path.open("w", encoding="utf-8") as f:
        for row in oc_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with hc_path.open("w", encoding="utf-8") as f:
        for row in hc_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
