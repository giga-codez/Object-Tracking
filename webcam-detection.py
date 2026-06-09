import cv2
from ultralytics import YOLO
import time

# ========================= CONFIGURATION =========================
MODEL = "yolov8n.pt"        # Good balance for CPU: yolov8n, yolov11n, yolov8s
CONFIDENCE_THRESHOLD = 0.5
WEBCAM_INDEX = 0            # 0 = default webcam

# Optional: You can use smaller model for better speed on CPU
# MODEL = "yolov11n.pt"
# ================================================================

def main():
    print(f"Loading model: {MODEL} ...")
    model = YOLO(MODEL)  # Automatically downloads if not present
    
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    
    # Improve webcam performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit\n")
    
    prev_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Run YOLO detection
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

        # Draw results on frame
        annotated_frame = results.plot()   # Ultralytics has nice built-in plotting

        # Calculate and display FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        # Display FPS on frame
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2)

        cv2.imshow("YOLO Real-time Detection - Press Q to quit", annotated_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()