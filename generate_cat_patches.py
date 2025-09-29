#!/usr/bin/env python3
"""
Generate cat patches files for all cats using BOARD_2 setting.

This program creates a QuiltBoard with the BOARD_2 edge tile configuration
and generates patch files for all available cats by calling their get_patches() methods.
The patch files are saved to the data/ directory.
"""

from core.enums.cat_scoring import CatScoringTiles
from core.enums.design_goal import DesignGoalTiles
from core.enums.edge_tile_settings import EdgeTileSettings
from core.models.quilt_board import QuiltBoard


def main():
    """Generate cat patches for all cats using BOARD_2 setting."""

    print("Creating QuiltBoard with BOARD_2 edge setting...")
    # Create a QuiltBoard with BOARD_2 setting and design goal tiles
    design_goals = [
        DesignGoalTiles.THREE_PAIRS.value,
        DesignGoalTiles.THREE_TWO_ONE.value,
        DesignGoalTiles.FOUR_TWO.value,
    ]
    quilt_board = QuiltBoard(edge_setting=EdgeTileSettings.BOARD_2, design_goal_tiles=design_goals)

    print("Getting all available cats...")
    # Get all cats from the enum
    all_cats = list(CatScoringTiles)

    print(f"Found {len(all_cats)} cats: {[cat.value.name for cat in all_cats]}")

    print("\nGenerating patches for each cat...")
    for cat_enum in all_cats:
        cat_tile = cat_enum.value
        cat_name = cat_tile.name

        print(f"  Generating patches for {cat_name}...")
        try:
            patches = cat_tile.get_patches(quilt_board)
            print(f"    ✓ Generated {len(patches)} patches for {cat_name}")
            print(f"    ✓ Saved to data/{cat_name.lower()}_patches.json")
        except Exception as e:
            print(f"    ✗ Error generating patches for {cat_name}: {e}")

    print("\nDone! All cat patch files have been generated.")
    print("Files are saved in the data/ directory with format: {cat_name}_patches.json")


if __name__ == "__main__":
    main()
