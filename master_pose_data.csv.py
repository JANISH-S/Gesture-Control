import pandas as pd

# Load existing master dataset (or create it if it doesn't exist)
try:
    master_df = pd.read_csv("master_pose_data.csv")
except FileNotFoundError:
    print("[!] master_pose_data.csv not found. Creating new one.")
    master_df = pd.DataFrame()

# Load new pose data (e.g. standing)
new_data = pd.read_csv("standing_pose_data.csv")

# Append new data
combined_df = pd.concat([master_df, new_data], ignore_index=True)

# Save updated master file
combined_df.to_csv("master_pose_data.csv", index=False)

print("[✅] Added standing_pose_data.csv to master_pose_data.csv")

