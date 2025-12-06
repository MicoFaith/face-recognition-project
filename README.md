Requirements

Python 3.10 – 3.12

Webcam

Install dependencies:

pip install -r requirements.txt

Step 1: Capture Face Images

Collect face images for at least two different people.

Run:

python capture.py --name Faith --count 80
python capture.py --name Friend --count 80

This will:

Open your webcam

Detect your face using MediaPipe

Save face images inside the dataset/ folder

Step 2: Train the Recognition Model

Train the LBPH model using captured images:

python train.py

This will generate:

models/
├── lbph_model.yml
└── label_map.json

Step 3: Run Real-Time Face Recognition

Start the real-time recognition system:

python predict.py

The system will:

Detect faces with MediaPipe

Recognize faces using LBPH

Display the person’s name and confidence score

How the System Works

Detection Stage:
MediaPipe finds face locations and draws bounding boxes.

Recognition Stage:
LBPH extracts facial features and matches them with trained data.

This is a classical AI Without Machine Learning pipeline.
