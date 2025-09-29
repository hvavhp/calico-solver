#!/usr/bin/env python3
"""
Configuration generator for Calico solver.

Generates all permutations of 3 design goals from the available set,
using fixed cats: leo, cira, rumi.
"""

import json
from itertools import permutations
from pathlib import Path


def main():
    # Fixed cats as requested
    cats = ["leo", "cira", "rumi"]

    # All available design goals from the enum
    design_goals = ["SIX_UNIQUE", "THREE_PAIRS", "TWO_TRIPLETS", "THREE_TWO_ONE", "TWO_TWO_ONE_ONE", "FOUR_TWO"]

    # Generate all permutations of 3 design goals
    configurations = []

    for design_goal_combo in permutations(design_goals, 3):
        config = {"design_goals": list(design_goal_combo), "cats": cats.copy()}
        configurations.append(config)

    # Output to JSON file with compact array formatting
    output_file = Path("generated_configurations.json")

    # Create JSON string with custom formatting
    json_lines = ["["]
    for i, config in enumerate(configurations):
        indent = "  "
        line = f"{indent}{{"
        line += f'"design_goals": {json.dumps(config["design_goals"])}, '
        line += f'"cats": {json.dumps(config["cats"])}'
        line += "}"
        if i < len(configurations) - 1:
            line += ","
        json_lines.append(line)
    json_lines.append("]")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(json_lines))

    print(f"Generated {len(configurations)} configurations")
    print(f"Output saved to: {output_file.absolute()}")

    # Display first few configurations as preview
    print("\nFirst 5 configurations:")
    for i, config in enumerate(configurations[:5], 1):
        print(f"{i}: {config}")


if __name__ == "__main__":
    main()
