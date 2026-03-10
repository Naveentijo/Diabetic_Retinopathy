import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# PATHS
# =========================

IMG_DIR = r"C:\Users\navee\Downloads\train.zip.001\train"
LABELS_PATH = r"C:\Users\navee\Downloads\train.zip.001\trainLabels.csv"

IMG_SIZE = 224
MAX_IMAGES = 6000   # 🔥 limit for storage/time — increase later

# =========================
# RETINA PREPROCESSING
# =========================

def preprocess_retina(path):
    img = cv2.imread(path)

    if img is None:
        return None

    # remove black borders
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)[1]
    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x,y,w,h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]

    # resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # contrast enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0)
    l = clahe.apply(l)
    img = cv2.merge((l,a,b))
    img = cv2.cvtColor(img, cv2.COLOR_LAB2BGR)

    img = img / 255.0
    return img.astype(np.float32)

# =========================
# LOAD LABELS
# =========================

print("Loading labels...")
df = pd.read_csv(LABELS_PATH)

df["path"] = df["image"].apply(
    lambda x: os.path.join(IMG_DIR, x + ".jpeg")
)

df = df[df["path"].apply(os.path.exists)]

# optional subset for speed
df = df.sample(min(MAX_IMAGES, len(df)), random_state=42)

print("Images used:", len(df))
print(df["level"].value_counts())

# =========================
# LOAD + PREPROCESS IMAGES
# =========================

images = []
labels = []

print("Preprocessing images...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    img = preprocess_retina(row["path"])
    if img is not None:
        images.append(img)
        labels.append(row["level"])

X = np.array(images)
y = np.array(labels)

print("Image tensor shape:", X.shape)

# =========================
# TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# FEATURE EXTRACTOR (CNN)
# =========================

print("Loading EfficientNet feature extractor...")

base_model = keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# extract features
print("Extracting CNN features...")
train_features = base_model.predict(X_train, batch_size=32, verbose=1)
test_features  = base_model.predict(X_test, batch_size=32, verbose=1)

print("Feature shape:", train_features.shape)

# =========================
# RANDOM FOREST ENSEMBLE
# =========================

print("Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    n_jobs=-1,
    class_weight="balanced"
)

rf.fit(train_features, y_train)

# =========================
# EVALUATION
# =========================

pred = rf.predict(test_features)

print("\nClassification Report:")
print(classification_report(y_test, pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))