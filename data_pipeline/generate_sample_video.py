"""
data_pipeline/generate_sample_video.py

Generates a realistic synthetic test video (sample_walking_hazards.mp4)
simulating an egocentric walking perspective with approaching obstacles
(chair, person, and a curb/drop-off).
Useful for testing the video input mode and verifying real audible sound alerts!
"""

import os
import cv2
import numpy as np

def generate_sample_navigation_video(
    output_path: str = "sample_walking_hazards.mp4",
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    duration_s: float = 12.0
):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = int(fps * duration_s)
    print(f"Generating synthetic test video '{output_path}' ({total_frames} frames)...")

    for i in range(total_frames):
        t = i / float(fps)
        frame = np.full((height, width, 3), 40, dtype=np.uint8) # Dark room background

        # Draw corridor walls and floor
        # Horizon at y=240, floor y in [240..480]
        pts_floor = np.array([
            [180, 240], [460, 240],
            [width, height], [0, height]
        ], np.int32)
        cv2.fillPoly(frame, [pts_floor], (95, 95, 95)) # Grey walkway

        # Sidewalk guide lines
        cv2.line(frame, (180, 240), (0, height), (180, 180, 180), 2)
        cv2.line(frame, (460, 240), (width, height), (180, 180, 180), 2)

        # Subtle walking sway (camera bob)
        bob_y = int(6.0 * np.sin(2.0 * np.pi * 1.8 * t))

        # Event 1: Approaching an obstacle (chair/box) from t=2.0s to t=6.5s
        if 2.0 <= t <= 6.5:
            # Scale grows as user walks closer
            progress = (t - 2.0) / 4.5 # 0.0 to 1.0
            # Distance from 4.0m down to 1.1m (entering Tier 1 zone!)
            box_w = int(40 + progress * 160)
            box_h = int(50 + progress * 190)
            center_x = int(320 + np.sin(t) * 15)
            # Contact point moves down towards the bottom
            bottom_y = int(270 + progress * 170) + bob_y
            top_y = max(10, bottom_y - box_h)
            x1 = max(10, center_x - box_w // 2)
            x2 = min(width - 10, center_x + box_w // 2)

            # Draw obstacle (e.g. orange chair / hazard object)
            cv2.rectangle(frame, (x1, top_y), (x2, bottom_y), (0, 140, 255), -1)
            cv2.rectangle(frame, (x1, top_y), (x2, bottom_y), (255, 255, 255), 2)
            cv2.putText(frame, "CHAIR", (x1 + 10, top_y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Event 2: Curb / Drop-off at t=7.5s to t=11.5s
        if 7.5 <= t <= 11.5:
            progress = (t - 7.5) / 4.0
            curb_y = int(310 + progress * 140) + bob_y
            # Drop-off step: dark void below curb line
            cv2.rectangle(frame, (0, curb_y), (width, height), (20, 20, 20), -1)
            # Yellow warning line at edge
            cv2.line(frame, (0, curb_y), (width, curb_y), (0, 255, 255), 4)
            cv2.putText(frame, "DROP-OFF CURB", (200, curb_y - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Time overlay
        cv2.putText(frame, f"Time: {t:.1f}s / {duration_s:.1f}s", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        out.write(frame)

    out.release()
    print(f"Sample video successfully saved to: {output_path}")
    return output_path

if __name__ == "__main__":
    generate_sample_navigation_video()
