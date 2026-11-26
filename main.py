import cv2
import csv
import os
import time
from helpers import detector as det
from helpers import image_manipulation as manip

# ----- CONSTANTS ----- #
CAMERA_INDEX = 0  # laptop camera
# CAMERA_INDEX = "http://192.168.2.121:4747/video"  # phone (DroidCam)

MODEL = "best"
RUN_NAME = "03_finetuned"
SCORE_THRESHOLD = 0.35     # boxes with a lower score are not shown


# ----- GLOBALS ----- #
t_prev = None  # time of the previous get_fps() call ; used in fps calculation

def get_fps():
    global t_prev

    t_now = time.perf_counter()

    # Get delta t
    dt = 1 if t_prev is None else t_now - t_prev

    t_prev = t_now

    return 1/dt

def process_frame(frame, net, names):

    # Run the detector and time it
    t_start = time.perf_counter()
    detections = det.detect(net, frame, SCORE_THRESHOLD)
    t_detect = time.perf_counter() - t_start

    # Draw boxes and class names
    manip.draw_detections(frame, detections, names)

    # FPS and info text
    fps = get_fps()
    manip.draw_text(frame, f"FPS: {fps:.1f}  {MODEL}", 0)
    manip.draw_text(frame, f"Detections: {len(detections)}", 1)

    # One row of measurements for this frame (time in ms)
    measurement = [fps, t_detect * 1000, len(detections)]

    return frame, measurement

def save_frame(frame, number):
    # Save the shown frame (with boxes) for counting correct / false / missed detections
    path = os.path.join("results", "frames")
    os.makedirs(path, exist_ok=True)
    cv2.imwrite(os.path.join(path, f"{RUN_NAME}_{number:02d}.png"), frame)

def save_data(filename, data):
    path = "results"
    os.makedirs(path, exist_ok=True)

    # One row per frame: frame number + the measurement from process_frame
    with open(os.path.join(path, filename), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "model", "threshold", "fps", "t_detect_ms", "n_detections"])
        for i, measurement in enumerate(data):
            writer.writerow([i, MODEL, SCORE_THRESHOLD] + measurement)


def main():

    # Load the model
    net, names = det.load_model(MODEL)

    # Start capture on camera X
    camera = cv2.VideoCapture(CAMERA_INDEX)

    # Store measurements, one row per frame
    measurements = []
    n_saved = 0

    while True:
        # Get next frame
        ret, frame_bgr = camera.read()  # ret[bool] If frame read; frame[np array]
        if not ret: continue

        # Process and show the new frame
        frame, measurement = process_frame(frame_bgr, net, names)
        cv2.imshow('frame', frame)
        measurements.append(measurement)

        # q = quit, s = save this frame
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            save_frame(frame, n_saved)
            n_saved += 1


    # Clean exit
    camera.release()
    cv2.destroyAllWindows()

    # Save results
    save_data(f"{RUN_NAME}.csv", measurements)


if __name__ == "__main__":
    main()
