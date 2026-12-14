import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk
from sklearn.neighbors import KNeighborsClassifier

PROJECT = Path(__file__).resolve().parent
IDENTITIES = PROJECT / "data/identities"
MODEL_FILE = PROJECT / "models/emotion_model.keras"
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
DISTANCE_LIMIT = 2000


def train_knn():
    pixels = []
    names = []
    IDENTITIES.mkdir(parents=True, exist_ok=True)

    for person in IDENTITIES.iterdir():
        if not person.is_dir():
            continue
        for path in person.iterdir():
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            face = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if face is not None:
                small_face = cv2.resize(face, (50, 50))
                pixels.append(small_face.flatten())
                names.append(person.name)

    if not pixels:
        return None

    knn = KNeighborsClassifier(n_neighbors=min(3, len(pixels)))
    knn.fit(pixels, names)
    return knn


def identify(face, knn):
    if knn is None:
        return "Unknown"

    small_face = cv2.resize(face, (50, 50))
    pixels = small_face.reshape(1, 2500)
    distances, indices = knn.kneighbors(pixels)
    if distances[0][0] > DISTANCE_LIMIT:
        return "Unknown"
    return knn.predict(pixels)[0]


def predict_emotion(face, model):
    if model is None:
        return "Unavailable"

    small_face = cv2.resize(face, (48, 48))
    pixels = small_face.astype("float32") / 255
    prediction = model.predict(pixels.reshape(1, 48, 48, 1), verbose=0)
    return EMOTIONS[np.argmax(prediction[0])]


class FaceApp:
    def __init__(self, root):
        self.root = root
        root.title("Face and Emotion Recognition")
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.knn = train_knn()
        self.model = None
        if MODEL_FILE.exists():
            from tensorflow import keras
            self.model = keras.models.load_model(MODEL_FILE)

        self.recognizing = False
        self.registering = ""
        self.camera = cv2.VideoCapture(0)

        self.preview = tk.Label(root)
        self.preview.pack()

        controls = tk.Frame(root)
        controls.pack(padx=8, pady=8)
        tk.Label(controls, text="Name").pack(side="left")
        self.name = tk.Entry(controls, width=15)
        self.name.pack(side="left", padx=4)
        tk.Button(controls, text="Register Person", command=self.register).pack(side="left")
        tk.Button(controls, text="Start Recognition", command=self.start).pack(side="left")
        tk.Button(controls, text="Stop Recognition", command=self.stop).pack(side="left")

        self.status = tk.Label(root, text="Ready")
        self.status.pack(pady=4)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update_frame()

    def register(self):
        if self.registering or not self.camera.isOpened():
            return
        name = self.name.get().strip()
        if not name or not name.replace(" ", "").isalnum():
            self.status.config(text="Use letters, numbers and spaces for the name.")
            return

        self.recognizing = False
        self.registering = name
        self.count = 0
        self.folder = IDENTITIES / name
        self.folder.mkdir(exist_ok=True)
        self.number = 1
        self.status.config(text="Look at the camera.")

    def save_face(self, face):
        # Skip existing files when registering the same name again.
        path = self.folder / f"{self.number}.png"
        while path.exists():
            self.number += 1
            path = self.folder / f"{self.number}.png"

        if not cv2.imwrite(str(path), cv2.resize(face, (50, 50))):
            self.registering = ""
            self.status.config(text="Could not save the face.")
            return

        self.count += 1
        self.status.config(text=f"Saving {self.registering}: {self.count}/25")
        if self.count == 25:
            self.knn = train_knn()
            self.status.config(text=f"Registered {self.registering}")
            self.registering = ""

    def start(self):
        if self.camera.isOpened() and not self.registering:
            self.recognizing = True
            self.status.config(text="Recognition started")

    def stop(self):
        if self.recognizing:
            self.recognizing = False
            self.status.config(text="Stopped")

    def update_frame(self):
        success, frame = self.camera.read()
        if not success:
            self.camera.release()
            self.recognizing = False
            self.preview.config(image="")
            self.status.config(text="Webcam unavailable. Check the camera and restart.")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if self.registering and len(faces) != 1:
            self.status.config(text="Keep exactly one face in view.")

        for x, y, w, h in faces:
            face = gray[y:y + h, x:x + w]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if self.registering and len(faces) == 1:
                self.save_face(face)
            elif self.recognizing:
                name = identify(face, self.knn)
                emotion = predict_emotion(face, self.model)
                top = max(20, y - 28)
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(frame, "Person: " + name, (x, top), font, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, "Emotion: " + emotion, (x, top + 23), font, 0.6, (0, 255, 0), 2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview.config(image=self.photo)
        self.root.after(150 if self.registering else 30, self.update_frame)

    def close(self):
        self.camera.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceApp(root)
    root.mainloop()
