"""
Keep every N-th frame of each video in dataset/videos/ and save it as a .jpg in dataset/images/.
Images are named after their video (e.g. mov1_0003.jpg), so each image can be traced back
to its session when splitting into training and validation.
"""

import cv2
import os

VIDEO_FOLDER = os.path.join("dataset", "videos")
IMAGE_FOLDER = os.path.join("dataset", "images")
FRAME_STEP = 30  # keep every 30th frame = one image per second at 30 fps


def main():
    os.makedirs(IMAGE_FOLDER, exist_ok=True)

    for filename in sorted(os.listdir(VIDEO_FOLDER)):
        session = os.path.splitext(filename)[0]  # "mov1.mp4" -> "mov1"
        video = cv2.VideoCapture(os.path.join(VIDEO_FOLDER, filename))

        frame_number = 0
        n_saved = 0
        while True:
            ret, frame = video.read()
            if not ret: break  # end of video

            if frame_number % FRAME_STEP == 0:
                cv2.imwrite(os.path.join(IMAGE_FOLDER, f"{session}_{n_saved:04d}.jpg"), frame)
                n_saved += 1
            frame_number += 1

        video.release()
        print(f"{filename}: {frame_number} frames -> {n_saved} images")


if __name__ == "__main__":
    main()
