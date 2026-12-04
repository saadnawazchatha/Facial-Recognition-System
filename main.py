import argparse
import time
import cv2
from detection import SCRFDDetector
def main(*, use_cuda=True):
    # Initialize SCRFD face detector
    detector = SCRFDDetector(use_cuda=use_cuda)
    # Open the default camera
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("[ERROR] Unable to open camera.")
        camera.release()
        return
    # Set camera resolution
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # Yellow color (OpenCV uses BGR)
    yellow = (0, 255, 255)
    print(f"[INFO] Running on {detector.device}")
    print("[INFO] Press Q or ESC to exit.")
    try:
        while True:
            start_time = time.perf_counter()
            # Capture camera frame
            success, frame = camera.read()
            if not success:
                break
            # Mirror the camera feed
            frame = cv2.flip(frame, 1)
            # Detect faces using SCRFD
            detections = detector.detect(frame)
            # Draw yellow bounding boxes
            for x1, y1, x2, y2, confidence in detections:
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    yellow,
                    2
                )
                # Display detection confidence
                cv2.putText(
                    frame,
                    f"Face: {confidence:.1%}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    yellow,
                    2
                )
            # Calculate FPS
            fps = 1 / max(time.perf_counter() - start_time, 1e-6)
            # Display detection information
            information = [
                "Model: SCRFD-10G",
                f"Device: {detector.device}",
                f"FPS: {fps:.1f}",
                f"Faces: {len(detections)}"
            ]
            for index, text in enumerate(information):
                cv2.putText(
                    frame,
                    text,
                    (15, 30 + index * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    yellow,
                    2
                )
            # Display live camera feed
            cv2.imshow("SCRFD Face Detection", frame)
            # Exit when Q or ESC is pressed
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SCRFD face detection on the webcam.")
    parser.add_argument(
        "--cpu", action="store_true",
        help="Use the CPU. By default the detector tries NVIDIA CUDA first.",
    )
    main(use_cuda=not parser.parse_args().cpu)
