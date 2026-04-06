"""Quick script to inspect kass_frames.xlsx structure."""
import pandas as pd

df = pd.read_excel("data/kass_frames.xlsx")
print("Shape:", df.shape)
print("\nColumns:", list(df.columns))

# Check which videos have actual frame data (not all NaN)
frame_cols = [c for c in df.columns if "Frame" in c]
print(f"\nFrame columns: {frame_cols}")

has_data = df[frame_cols].notna().any(axis=1)
print(f"\nVideos with GT frame data: {has_data.sum()} / {len(df)}")
if has_data.sum() > 0:
    print("\nVideos with data:")
    print(df.loc[has_data, ["Video Name"] + frame_cols].to_string())
else:
    print("\nNo videos have been annotated with frame data yet.")
    print("All frame columns are NaN.")
    print("\nTo use the GT vs SR visualization, you need to annotate videos in kass_frames.xlsx")
    print("by filling in the start/end frame numbers for each phase.")
