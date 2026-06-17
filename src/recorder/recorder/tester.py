#!/usr/bin/env python3
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACK_PATH = ROOT / "track.csv"
MAP_PATH = ROOT / "runtime" / "landmark_map.json"

def main():
    plt.figure(figsize=(12, 8))
    
    gt_df = None
    try:
        gt_df = pd.read_csv(TRACK_PATH, header=None)
        gt_df.columns = ["label", "x", "y", "c1", "c2", "c3", "c4"]
    except FileNotFoundError:
        pass

    try:
        with open(MAP_PATH, 'r') as f:
            slam_map = json.load(f)
        
        all_landmarks = slam_map.get("landmarks", [])
        confident = [lm for lm in all_landmarks if lm["observations"] >= 3]
        ghosts = [lm for lm in all_landmarks if lm["observations"] < 3]

        # --- AUTO-ALIGNMENT LOGIC ---
        # Shift the ground truth to match the odometry start position for easy visual comparison
        if gt_df is not None and confident:
            gt_center_x, gt_center_y = gt_df["x"].mean(), gt_df["y"].mean()
            slam_center_x = np.mean([lm["x"] for lm in confident])
            slam_center_y = np.mean([lm["y"] for lm in confident])
            
            offset_x = slam_center_x - gt_center_x
            offset_y = slam_center_y - gt_center_y
            
            gt_df["x"] += offset_x
            gt_df["y"] += offset_y

        if gt_df is not None:
            plt.scatter(gt_df["x"], gt_df["y"], c='lightgray', s=100, label="Ground Truth (Auto-Centered)", alpha=0.5)

        if ghosts:
            gx = [lm["x"] for lm in ghosts]
            gy = [lm["y"] for lm in ghosts]
            plt.scatter(gx, gy, c='red', s=15, alpha=0.3, label=f"Unconfident/Ghosts ({len(ghosts)})")

        if confident:
            sx = [lm["x"] for lm in confident]
            sy = [lm["y"] for lm in confident]
            plt.scatter(sx, sy, c='blue', s=60, marker='x', label=f"SLAM Built Map ({len(confident)})")
            
    except FileNotFoundError:
        print("landmark_map.json not found.")

    plt.title("SLAM Performance Evaluation: Map Confidence Check")
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.axis("equal")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()