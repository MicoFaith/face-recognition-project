import argparse
import os
import cv2
import mediapipe as mp
import time

mp_face = mp.solutions.face_detection

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()

    save_dir = f"dataset/{args.name}"
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)

    # ✅ Check if camera opened properly
    if not cap.isOpened():
        print("❌ Camera not found or cannot be opened.")
        return

    detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

    saved = 0
    print("✅ Camera started. Press ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        if results.detections:
            for det in results.detections:
                h, w, _ = frame.shape
                box = det.location_data.relative_bounding_box
                x, y, bw, bh = int(box.xmin*w), int(box.ymin*h), int(box.width*w), int(box.height*h)

                face = frame[y:y+bh, x:x+bw]
                if face.size == 0:
                    continue

                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face = cv2.resize(gray, (200,200))

                if saved < args.count:
                    cv2.imwrite(f"{save_dir}/img_{saved}.jpg", face)
                    saved += 1
                    print(f"✅ Saved image {saved}/{args.count}")

                cv2.rectangle(frame, (x,y), (x+bw,y+bh), (0,255,0), 2)
                cv2.putText(frame, f"{args.name} {saved}/{args.count}",
                           (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Face Capture", frame)

        if cv2.waitKey(1) == 27 or saved >= args.count:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Capture complete.")

if __name__ == "__main__":
    main()
