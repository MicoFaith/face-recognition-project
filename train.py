import os, json, cv2, numpy as np

def main():
    images = []
    labels = []
    label_map = {}
    label_id = 0

    for name in os.listdir("dataset"):
        path = f"dataset/{name}"
        if not os.path.isdir(path):
            continue
        label_map[label_id] = name

        for file in os.listdir(path):
            img = cv2.imread(f"{path}/{file}", cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (200,200))
            images.append(img)
            labels.append(label_id)

        label_id += 1

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))

    os.makedirs("models", exist_ok=True)
    recognizer.save("models/lbph_model.yml")

    with open("models/label_map.json", "w") as f:
        json.dump(label_map, f)

    print("Training complete.")

if __name__ == "__main__":
    main()
