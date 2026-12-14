import shutil
from pathlib import Path

import cv2
import kagglehub
import numpy as np
from requests.exceptions import ConnectionError
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# The position of each folder matches the prediction labels in main.py.
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def get_dataset_path(project):
    local = project / "fer2013"
    for split in ("train", "test"):
        for emotion in CLASSES:
            folder = local / split / emotion
            if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
                try:
                    return Path(kagglehub.dataset_download("msambare/fer2013"))
                except ConnectionError:
                    # A versioned request can use the cache without checking Kaggle.
                    return Path(kagglehub.dataset_download("msambare/fer2013/versions/1"))
    return local


def load_images(folder):
    images = []
    labels = []
    for label, emotion in enumerate(CLASSES):
        start_count = len(images)
        for path in (folder / emotion).iterdir():
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                images.append(cv2.resize(image, (48, 48)))
                labels.append(label)
        if len(images) == start_count:
            raise ValueError(f"No images in {folder / emotion}")

    pixels = np.array(images, dtype="float32") / 255
    return pixels.reshape(-1, 48, 48, 1), np.array(labels)


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(48, 48, 1)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.025),
        layers.RandomTranslation(0.08, 0.08),
    ])
    for filters in (32, 64, 128):
        for _ in range(2):
            model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D())
        model.add(layers.Dropout(0.2))

    model.add(layers.Flatten())
    model.add(layers.Dense(128, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(len(CLASSES), activation="softmax"))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(project, epochs=40):
    keras.utils.set_random_seed(42)
    dataset = get_dataset_path(project)
    print("Path to dataset files:", dataset)
    images, labels = load_images(dataset / "train")
    x_train, x_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.1, stratify=labels, random_state=42
    )
    del images, labels

    models = project / "models"
    models.mkdir(exist_ok=True)
    checkpoint = models / "emotion_best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                         min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, verbose=1),
    ]
    model = build_model()
    model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=epochs, batch_size=64, callbacks=callbacks, verbose=2,
    )

    best = keras.models.load_model(checkpoint)
    test_images, test_labels = load_images(dataset / "test")
    loss, accuracy = best.evaluate(test_images, test_labels, verbose=0)
    print(f"Test accuracy: {accuracy:.2%}, test loss: {loss:.4f}")

    target = models / "emotion_model.keras"
    if target.exists():
        shutil.copy2(target, models / "emotion_previous.keras")
    checkpoint.replace(target)
    print("Saved model:", target)


if __name__ == "__main__":
    train(Path(__file__).resolve().parent)
