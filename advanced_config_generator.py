#!/usr/bin/env python3
"""
Advanced configuration generator for Calico solver.

Provides flexible options for generating configurations with different cats,
design goals, and combination strategies.
"""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path
from typing import Any


class ConfigGenerator:
    """Flexible configuration generator for Calico solver."""

    def __init__(self):
        self.all_design_goals = [
            "SIX_UNIQUE",
            "THREE_PAIRS",
            "TWO_TRIPLETS",
            "THREE_TWO_ONE",
            "TWO_TWO_ONE_ONE",
            "FOUR_TWO",
        ]

        self.all_cats = [
            "leo",
            "cira",
            "rumi",
            "millie",
            "coconut",
            "gwenivere",
            "tibbit",
            "tecolote",
            "callie",
            "almond",
        ]

    def generate_configurations(
        self, cats: list[str], design_goals: list[str] = None, num_goals: int = 3, use_permutations: bool = True
    ) -> list[dict[str, Any]]:
        """
        Generate configurations based on the provided parameters.

        Args:
            cats: List of cat names to use
            design_goals: List of design goals to choose from (defaults to all)
            num_goals: Number of design goals per configuration
            use_permutations: If True, use permutations; if False, use combinations

        Returns:
            List of configuration dictionaries
        """
        if design_goals is None:
            design_goals = self.all_design_goals.copy()

        # Generate goal combinations/permutations
        if use_permutations:
            goal_combos = list(permutations(design_goals, num_goals))
        else:
            goal_combos = list(combinations(design_goals, num_goals))

        configurations = []
        for goal_combo in goal_combos:
            config = {"design_goals": list(goal_combo), "cats": cats.copy()}
            configurations.append(config)

        return configurations

    def save_configurations(self, configs: list[dict[str, Any]], filename: str):
        """Save configurations to a JSON file with compact array formatting."""
        output_file = Path(filename)

        # Create JSON string with custom formatting
        json_lines = ["["]
        for i, config in enumerate(configs):
            indent = "  "
            line = f"{indent}{{"
            line += f'"design_goals": {json.dumps(config["design_goals"])}, '
            line += f'"cats": {json.dumps(config["cats"])}'
            line += "}"
            if i < len(configs) - 1:
                line += ","
            json_lines.append(line)
        json_lines.append("]")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(json_lines))

        print(f"Generated {len(configs)} configurations")
        print(f"Output saved to: {output_file.absolute()}")

    def display_preview(self, configs: list[dict[str, Any]], num_preview: int = 5):
        """Display a preview of the first few configurations."""
        print(f"\nFirst {min(num_preview, len(configs))} configurations:")
        for i, config in enumerate(configs[:num_preview], 1):
            print(f"{i}: {config}")


def main():
    parser = argparse.ArgumentParser(description="Generate Calico solver configurations")
    parser.add_argument(
        "--cats", nargs="+", default=["leo", "cira", "rumi"], help="List of cat names to use (default: leo cira rumi)"
    )
    parser.add_argument(
        "--design-goals", nargs="+", help="List of design goals to choose from (default: all available)"
    )
    parser.add_argument(
        "--num-goals", type=int, default=3, help="Number of design goals per configuration (default: 3)"
    )
    parser.add_argument(
        "--combinations", action="store_true", help="Use combinations instead of permutations (order doesn't matter)"
    )
    parser.add_argument(
        "--output",
        default="generated_configurations.json",
        help="Output filename (default: generated_configurations.json)",
    )
    parser.add_argument("--preview", type=int, default=5, help="Number of configurations to preview (default: 5)")

    args = parser.parse_args()

    generator = ConfigGenerator()

    # Validate cats
    invalid_cats = [cat for cat in args.cats if cat not in generator.all_cats]
    if invalid_cats:
        print(f"Warning: Unknown cats: {invalid_cats}")
        print(f"Available cats: {generator.all_cats}")

    # Validate design goals if provided
    design_goals = args.design_goals
    if design_goals:
        invalid_goals = [goal for goal in design_goals if goal not in generator.all_design_goals]
        if invalid_goals:
            print(f"Warning: Unknown design goals: {invalid_goals}")
            print(f"Available design goals: {generator.all_design_goals}")
            return

    # Generate configurations
    configurations = generator.generate_configurations(
        cats=args.cats, design_goals=design_goals, num_goals=args.num_goals, use_permutations=not args.combinations
    )

    # Save and display
    generator.save_configurations(configurations, args.output)
    generator.display_preview(configurations, args.preview)

    # Print summary
    combo_type = "combinations" if args.combinations else "permutations"
    total_goals = len(design_goals) if design_goals else len(generator.all_design_goals)
    print("\nSummary:")
    print(f"- Cats: {args.cats}")
    print(f"- Design goals: {total_goals} available")
    print(f"- Using {combo_type} of {args.num_goals} design goals")
    print(f"- Total configurations: {len(configurations)}")


if __name__ == "__main__":
    main()
