"""Face Mask Classification project code, exported from the reproducible notebook."""
# Run the notebook in code/ for section-by-section execution.
# This script is a compact reference; the notebook is the primary reproducible artifact.

from pathlib import Path

import xml.etree.ElementTree as ET

from collections import Counter

import csv

import shutil

import random

import copy



import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from PIL import Image



BASE_DIR = Path.cwd()

IMAGE_DIR = BASE_DIR / "images"

ANNOTATION_DIR = BASE_DIR / "annotations"

OUTPUT_DIR = BASE_DIR / "cropped_faces"



print("PROJECT DIRECTORY:", BASE_DIR)

print("Images Folder Exists:", IMAGE_DIR.exists())

print("Annotations Folder Exists:", ANNOTATION_DIR.exists())



image_files = list(IMAGE_DIR.glob("*.png"))

xml_files = list(ANNOTATION_DIR.glob("*.xml"))



print("\n========== DATASET INFORMATION ==========")

print("Total Images:", len(image_files))

print("Total XML Files:", len(xml_files))



label_counts = Counter()

total_faces = 0

missing_images = []

invalid_xml = []



for xml_file in xml_files:

    try:

        tree = ET.parse(xml_file)

        root = tree.getroot()

        filename = root.findtext("filename")



        if not filename or not (IMAGE_DIR / filename).is_file():

            missing_images.append(filename or xml_file.name)

            continue



        for obj in root.findall("object"):

            label = obj.findtext("name")

            if label:

                label_counts[label] += 1

                total_faces += 1

    except ET.ParseError:

        invalid_xml.append(xml_file.name)



print("\n========== FACE ANNOTATIONS ==========")

print("Total Annotated Faces:", total_faces)

print("\n========== LABEL DISTRIBUTION ==========")

for label, count in sorted(label_counts.items()):

    print(f"{label}: {count}")



print("\n========== DATA QUALITY ==========")

print("Missing Image References:", len(missing_images))

print("Invalid XML Files:", len(invalid_xml))

print("\nDATASET INSPECTION COMPLETED!")



OUTPUT_DIR.mkdir(exist_ok=True)

for label in ["with_mask", "without_mask"]:

    (OUTPUT_DIR / label).mkdir(exist_ok=True)



records = []

counts = {"with_mask": 0, "without_mask": 0}

skipped = 0



for xml_file in sorted(ANNOTATION_DIR.glob("*.xml")):

    root = ET.parse(xml_file).getroot()

    filename = root.findtext("filename")



    if not filename:

        skipped += 1

        continue



    image_path = IMAGE_DIR / filename

    if not image_path.exists():

        skipped += 1

        continue



    with Image.open(image_path) as original:

        image = original.convert("RGB")



        for i, obj in enumerate(root.findall("object")):

            name = obj.findtext("name")

            box = obj.find("bndbox")



            if box is None:

                skipped += 1

                continue



            if name == "with_mask":

                label = "with_mask"

            elif name in ["without_mask", "mask_weared_incorrect"]:

                label = "without_mask"

            else:

                skipped += 1

                continue



            xmin = int(float(box.findtext("xmin")))

            ymin = int(float(box.findtext("ymin")))

            xmax = int(float(box.findtext("xmax")))

            ymax = int(float(box.findtext("ymax")))



            width, height = image.size

            xmin = max(0, xmin)

            ymin = max(0, ymin)

            xmax = min(width, xmax)

            ymax = min(height, ymax)



            if xmax <= xmin or ymax <= ymin:

                skipped += 1

                continue



            if xmax - xmin < 10 or ymax - ymin < 10:

                skipped += 1

                continue



            face = image.crop((xmin, ymin, xmax, ymax))

            output_name = f"{image_path.stem}_face{i}.jpg"

            face.save(OUTPUT_DIR / label / output_name, quality=95)



            counts[label] += 1

            records.append({

                "image": output_name,

                "source_image": filename,

                "original_label": name,

                "class": label,

                "xmin": xmin, "ymin": ymin,

                "xmax": xmax, "ymax": ymax

            })



with open(OUTPUT_DIR / "face_metadata.csv", "w",

          newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=records[0].keys())

    writer.writeheader()

    writer.writerows(records)



print("FACE CROPPING COMPLETED!")

print("With Mask:", counts["with_mask"])

print("Without Mask:", counts["without_mask"])

print("Total Cropped Faces:", len(records))

print("Skipped:", skipped)

print("Output Folder:", OUTPUT_DIR)



reasons = Counter()



for xml_file in ANNOTATION_DIR.glob("*.xml"):

    try:

        root = ET.parse(xml_file).getroot()

    except ET.ParseError:

        reasons["Invalid XML"] += 1

        continue



    filename = root.findtext("filename")

    if not filename:

        reasons["Missing filename"] += 1

        continue



    image_path = IMAGE_DIR / filename

    if not image_path.exists():

        reasons["Missing image"] += 1

        continue



    with Image.open(image_path) as img:

        width, height = img.size

        for obj in root.findall("object"):

            name = obj.findtext("name")

            box = obj.find("bndbox")

            if name not in ["with_mask", "without_mask", "mask_weared_incorrect"]:

                reasons["Unknown label"] += 1

                continue

            if box is None:

                reasons["Missing bounding box"] += 1

                continue



            xmin = max(0, int(box.findtext("xmin")))

            ymin = max(0, int(box.findtext("ymin")))

            xmax = min(width, int(box.findtext("xmax")))

            ymax = min(height, int(box.findtext("ymax")))



            if xmax <= xmin or ymax <= ymin:

                reasons["Invalid bounding box"] += 1

            elif xmax - xmin < 10 or ymax - ymin < 10:

                reasons["Too small"] += 1



print("SKIP REASON ANALYSIS")

for reason, count in reasons.items():

    print(reason, ":", count)

print("Total skipped reasons:", sum(reasons.values()))



fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for row, label in enumerate(["with_mask", "without_mask"]):

    folder = OUTPUT_DIR / label

    files = sorted(folder.glob("*.jpg"))

    samples = random.Random(42).sample(files, min(5, len(files)))

    for col, file in enumerate(samples):

        img = Image.open(file)

        axes[row, col].imshow(img)

        axes[row, col].set_title(label)

        axes[row, col].axis("off")

plt.tight_layout()

plt.show()



for label in ["with_mask", "without_mask"]:

    files = list((OUTPUT_DIR / label).glob("*.jpg"))

    sizes = Counter()

    for file in files:

        with Image.open(file) as img:

            sizes[img.size] += 1

    print("\n", label)

    print("Total:", len(files))

    print("Smallest sizes:", sizes.most_common(10))



for threshold in [16, 20, 24, 32]:

    print(f"\nMinimum Size: {threshold}x{threshold}")

    for label in ["with_mask", "without_mask"]:

        files = list((OUTPUT_DIR / label).glob("*.jpg"))

        good = 0

        for file in files:

            with Image.open(file) as img:

                if img.width >= threshold and img.height >= threshold:

                    good += 1

        print(label, ":", good)



CLEAN_DIR = BASE_DIR / "cleaned_faces"

THRESHOLD = 24



for label in ["with_mask", "without_mask"]:

    source = OUTPUT_DIR / label

    target = CLEAN_DIR / label

    target.mkdir(parents=True, exist_ok=True)



    for file in source.glob("*.jpg"):

        with Image.open(file) as img:

            if img.width >= THRESHOLD and img.height >= THRESHOLD:

                shutil.copy2(file, target / file.name)



    print(label, ":", len(list(target.glob("*.jpg"))))



print("\nCLEAN DATASET CREATED!")



from sklearn.model_selection import GroupShuffleSplit



df = pd.read_csv(OUTPUT_DIR / "face_metadata.csv")

df = df[

    df.apply(

        lambda r: (CLEAN_DIR / r["class"] / r["image"]).exists(),

        axis=1

    )

].copy()



groups = df["source_image"]



split1 = GroupShuffleSplit(

    n_splits=1, test_size=0.15, random_state=42

)

train_val_idx, test_idx = next(split1.split(df, groups=groups))

train_val = df.iloc[train_val_idx].copy()

test = df.iloc[test_idx].copy()



split2 = GroupShuffleSplit(

    n_splits=1, test_size=0.17647, random_state=42

)

train_idx, val_idx = next(

    split2.split(train_val, groups=train_val["source_image"])

)

train = train_val.iloc[train_idx]

val = train_val.iloc[val_idx]



splits = {"train": train, "validation": val, "test": test}

SPLIT_DIR = BASE_DIR / "dataset_split"



for split_name, data in splits.items():

    for label in ["with_mask", "without_mask"]:

        (SPLIT_DIR / split_name / label).mkdir(parents=True, exist_ok=True)

    for _, row in data.iterrows():

        src = CLEAN_DIR / row["class"] / row["image"]

        dst = SPLIT_DIR / split_name / row["class"] / row["image"]

        shutil.copy2(src, dst)



for name, data in splits.items():

    print(f"\n{name.upper()}")

    print(data["class"].value_counts())

    print("Total:", len(data))

print("\nDATASET SPLIT COMPLETED!")



from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (

    accuracy_score, classification_report, confusion_matrix

)



def load_images(folder):

    X, y = [], []

    for label, target in [("with_mask", 1), ("without_mask", 0)]:

        for file in sorted((folder / label).glob("*.jpg")):

            with Image.open(file) as img:

                img = img.convert("RGB").resize((32, 32))

                X.append(np.asarray(img).flatten())

                y.append(target)

    return np.array(X), np.array(y)



X_train, y_train = load_images(SPLIT_DIR / "train")

X_val, y_val = load_images(SPLIT_DIR / "validation")

X_test, y_test = load_images(SPLIT_DIR / "test")



baseline = LogisticRegression(

    max_iter=1000, class_weight="balanced", random_state=42

)

baseline.fit(X_train, y_train)



val_pred = baseline.predict(X_val)

print("LOGISTIC REGRESSION BASELINE")

print("Validation Accuracy:", accuracy_score(y_val, val_pred))

print(classification_report(

    y_val, val_pred,

    target_names=["Without Mask", "With Mask"],

    zero_division=0

))

print("Confusion Matrix:")

print(confusion_matrix(y_val, val_pred))



import torch

import torchvision



print("PyTorch:", torch.__version__)

print("Torchvision:", torchvision.__version__)

print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")

print("CNN Environment Ready!")



import torch.nn as nn

from torchvision import datasets, transforms

from torch.utils.data import DataLoader



torch.manual_seed(42)

device = torch.device("cpu")



transform = transforms.Compose([

    transforms.Resize((32, 32)),

    transforms.ToTensor(),

    transforms.Normalize((0.5,)*3, (0.5,)*3)

])



train_data = datasets.ImageFolder(SPLIT_DIR / "train", transform=transform)

val_data = datasets.ImageFolder(SPLIT_DIR / "validation", transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

val_loader = DataLoader(val_data, batch_size=32, shuffle=False)



print("Class mapping:", train_data.class_to_idx)

print("Training images:", len(train_data))

print("Validation images:", len(val_data))



class FaceMaskCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)

        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 4 * 4, 64),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(64, 2)

        )



    def forward(self, x):

        return self.classifier(self.features(x))



model = FaceMaskCNN().to(device)



counts = torch.bincount(torch.tensor(train_data.targets)).float()

class_weights = len(train_data) / (2 * counts)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)



best_val_loss = float("inf")

best_model = copy.deepcopy(model.state_dict())



for epoch in range(10):

    model.train()

    train_loss = 0.0

    for images, labels in train_loader:

        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()



    model.eval()

    val_loss = 0.0

    all_preds, all_labels = [], []

    with torch.no_grad():

        for images, labels in val_loader:

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            all_preds.extend(outputs.argmax(dim=1).numpy())

            all_labels.extend(labels.numpy())



    train_loss /= len(train_loader)

    val_loss /= len(val_loader)

    print(

        f"Epoch {epoch+1}/10 | Train Loss: {train_loss:.4f} | "

        f"Validation Loss: {val_loss:.4f}"

    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_model = copy.deepcopy(model.state_dict())



model.load_state_dict(best_model)

model.eval()



predictions, actuals = [], []

with torch.no_grad():

    for images, labels in val_loader:

        outputs = model(images)

        predictions.extend(outputs.argmax(1).numpy())

        actuals.extend(labels.numpy())



print("\nCNN VALIDATION RESULTS")

print("Accuracy:", accuracy_score(actuals, predictions))

print(classification_report(

    actuals, predictions,

    labels=[1, 0],

    target_names=["Without Mask", "With Mask"],

    zero_division=0

))

print("Confusion Matrix:")

print(confusion_matrix(actuals, predictions, labels=[1, 0]))



torch.save(model.state_dict(), BASE_DIR / "face_mask_cnn.pth")

print("\nCNN TRAINING COMPLETED!")



test_data = datasets.ImageFolder(

    SPLIT_DIR / "test", transform=transform

)

test_loader = DataLoader(test_data, batch_size=32, shuffle=False)



lr_predictions = baseline.predict(X_test)

cnn_predictions = []

cnn_actuals = []



model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        cnn_predictions.extend((1 - predictions).numpy())

        cnn_actuals.extend((1 - labels).numpy())



for name, predictions in [

    ("Logistic Regression", lr_predictions),

    ("CNN", cnn_predictions)

]:

    print("\n", name)

    print("Test Accuracy:", accuracy_score(y_test, predictions))

    print(classification_report(

        y_test, predictions,

        labels=[0, 1],

        target_names=["Without Mask", "With Mask"],

        zero_division=0

    ))

    print("Confusion Matrix:")

    print(confusion_matrix(y_test, predictions, labels=[0, 1]))



ERROR_DIR = BASE_DIR / "results" / "misclassified"

(ERROR_DIR / "false_positive").mkdir(parents=True, exist_ok=True)

(ERROR_DIR / "false_negative").mkdir(parents=True, exist_ok=True)



false_positive = []

false_negative = []



model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        for i in range(len(labels)):

            actual = 1 - labels[i].item()

            predicted = 1 - predictions[i].item()

            if actual == 0 and predicted == 1:

                false_positive.append((images[i], actual, predicted))

            elif actual == 1 and predicted == 0:

                false_negative.append((images[i], actual, predicted))



fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for row, errors in enumerate([false_positive, false_negative]):

    for col in range(5):

        axes[row, col].axis("off")

        if col < len(errors):

            image = errors[col][0].permute(1, 2, 0).numpy()

            image = image * 0.5 + 0.5

            axes[row, col].imshow(image)

            axes[row, col].set_title(

                "False Positive" if row == 0 else "False Negative"

            )

plt.tight_layout()

plt.show()

print("False Positives:", len(false_positive))

print("False Negatives:", len(false_negative))



samples = []

for label in ["with_mask", "without_mask"]:

    file = sorted((SPLIT_DIR / "test" / label).glob("*.jpg"))[0]

    samples.append((file, label))



fig, axes = plt.subplots(2, 3, figsize=(10, 6))

for row, (file, label) in enumerate(samples):

    img = Image.open(file).convert("RGB").resize((32, 32))

    original = transform(img)



    border_test = original.clone()

    border_test[:, :6, :] = 0

    border_test[:, -6:, :] = 0

    border_test[:, :, :6] = 0

    border_test[:, :, -6:] = 0



    lower_test = original.clone()

    lower_test[:, 16:, :] = 0



    batch = torch.stack([original, border_test, lower_test])

    with torch.no_grad():

        probs = torch.softmax(model(batch), dim=1)

        preds = probs.argmax(1)



    for col, (tensor, title) in enumerate(zip(

        [original, border_test, lower_test],

        ["Original", "Border Hidden", "Lower Face Hidden"]

    )):

        view = tensor.permute(1, 2, 0).numpy() * 0.5 + 0.5

        axes[row, col].imshow(view)

        axes[row, col].set_title(

            f"{title}\nPrediction: {train_data.classes[preds[col]]}"

        )

        axes[row, col].axis("off")

plt.tight_layout()

plt.show()



model.eval()

results = {"original": 0, "border_hidden": 0, "lower_face_hidden": 0}

total = 0



with torch.no_grad():

    for images, labels in test_loader:

        original_pred = model(images).argmax(1)



        border = images.clone()

        border[:, :, :6, :] = 0

        border[:, :, -6:, :] = 0

        border[:, :, :, :6] = 0

        border[:, :, :, -6:] = 0



        lower = images.clone()

        lower[:, :, 16:, :] = 0



        border_pred = model(border).argmax(1)

        lower_pred = model(lower).argmax(1)



        results["original"] += (original_pred == labels).sum().item()

        results["border_hidden"] += (border_pred == original_pred).sum().item()

        results["lower_face_hidden"] += (lower_pred == original_pred).sum().item()

        total += len(labels)



print("SHORTCUT TEST RESULTS")

print("Total Images:", total)

for name, count in results.items():

    print(name, ":", count, "/", total)

print("\nPercentage:")

for name, count in results.items():

    print(name, ":", round(count / total * 100, 2), "%")



backgrounds = {"White": 1.0, "Gray": 0.0, "Black": -1.0}

results = {}



with torch.no_grad():

    for name, color in backgrounds.items():

        total = 0

        same_prediction = 0

        correct = 0



        for images, labels in test_loader:

            original_pred = model(images).argmax(1)

            changed = images.clone()

            changed[:, :, :6, :] = color

            changed[:, :, -6:, :] = color

            changed[:, :, :, :6] = color

            changed[:, :, :, -6:] = color

            new_pred = model(changed).argmax(1)



            same_prediction += (new_pred == original_pred).sum().item()

            correct += (new_pred == labels).sum().item()

            total += len(labels)



        results[name] = {

            "Consistency": round(same_prediction / total * 100, 2),

            "Accuracy": round(correct / total * 100, 2)

        }



print("BACKGROUND REPLACEMENT RESULTS")

for name, result in results.items():

    print(f"\n{name} Background")

    print("Prediction Consistency:", result["Consistency"], "%")

    print("Test Accuracy:", result["Accuracy"], "%")


