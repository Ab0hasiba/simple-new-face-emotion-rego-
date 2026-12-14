# Webcam face and expression recognition

OpenCV uses a Haar cascade to find faces in a Tkinter preview. Scikit-learn KNN identifies registered people. An optional TensorFlow/Keras CNN predicts seven facial expressions.

## Run

Use Python 3.12 with T-kinter and a webcam. Run these commands from the project folder.

```sh
python -m pip install -r requirements.txt
python main.py
```

Enter a name and click **Register Person**. Keep just one face in view until the app saves 25 grayscale images in `data/identities/<name>/`. Click **Start Recognition** to see labels and **Stop Recognition** to return to the preview.

KNN trains at startup and after registration. It compares 50×50 pixel values and shows **Unknown** if the closest image is too far away. This basic educational method can make mistakes when lighting, camera angles or backgrounds change.

## Train the optional expression model

The training script downloads FER2013 through KaggleHub (`msambare/fer2013`) and prints the dataset path. The first download requires internet access. If you already have images in all seven subfolders under both `fer2013/train/` and `fer2013/test/`, the script uses those local files instead.

```text
angry  disgust  fear  happy  neutral  sad  surprise
```

Run `python train_emotion.py` for up to 40 epochs. If Kaggle is unreachable, the script tries cached version 1. It reserves 10% of the training images for validation, keeping the class proportions similar. Random flips, rotations and shifts apply only during training.

The script halves the learning rate after three epochs without improvement in validation loss and stops after eight. It saves the lowest validation loss checkpoint to `models/emotion_best.keras` and evaluates it on the test set once training finishes. It then backs up the current model to `models/emotion_previous.keras` and installs the new model as `models/emotion_model.keras`, even if test accuracy is lower. Restart the app to load it. Without a model, identification still works and the emotion label reads **Unavailable**.

