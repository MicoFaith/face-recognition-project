import cv2, json, mediapipe as mp

mp_face = mp.solutions.face_detection

def main():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("models/lbph_model.yml")

    with open("models/label_map.json") as f:
        label_map = json.load(f)

    cap = cv2.VideoCapture(0)
    detector = mp_face.FaceDetection(0.5)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        if results.detections:
            for det in results.detections:
                box = det.location_data.relative_bounding_box
                x, y, bw, bh = int(box.xmin*w), int(box.ymin*h), int(box.width*w), int(box.height*h)

                face = frame[y:y+bh, x:x+bw]
                if face.size == 0:
                    continue

                gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face = cv2.resize(gray, (200,200))

                label, conf = recognizer.predict(face)
                name = label_map.get(str(label), "Unknown")

                cv2.rectangle(frame, (x,y), (x+bw,y+bh), (0,255,0), 2)
                cv2.putText(frame, f"{name} {conf:.0f}", (x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Predict", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
