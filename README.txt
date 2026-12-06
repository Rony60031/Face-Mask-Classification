FACE MASK CLASSIFICATION — CODE AND SCREENSHOT PACKAGE

Contents
--------
code/
  Face_Mask_Classification_Reproducible.ipynb
      Main notebook, organized in execution order.
  Face_Mask_Classification_Code.py
      Combined code-cell reference.
screenshots/
  Actual screenshots supplied during the project, renamed and numbered
  for easy matching with the report.

Important
---------
1. The notebook expects the original dataset folders `images/` and
   `annotations/` at the project root, alongside the notebook.
2. It creates `cropped_faces/`, `cleaned_faces/`, `dataset_split/`,
   `results/`, and the saved model file during execution.
3. Run notebook cells from top to bottom in the project's .venv kernel.
4. The package does not include the original dataset ZIP, all cropped
   images, or the trained .pth model. Those remain in the user's project
   folder and can be added separately if needed.
5. The notebook code records the workflow shared in this conversation.
   Reported metrics are transcribed from the user's actual output
   screenshots; re-running may produce small variations.
6. The source dataset does not provide person identity labels. The
   recorded split groups by original source image, not by known identity.
7. The border replacement experiment shows context sensitivity and
   should not be described as proof of background-independent recognition.

Project results recorded from actual screenshots
-------------------------------------------------
Original images: 853
XML files: 853
Annotated faces: 4,072
Initial cropped faces: 3,603
Cleaned faces (minimum 24x24): 1,783
Train / validation / test: 1,214 / 297 / 272
Logistic Regression test accuracy: 90.07%
CNN test accuracy: 94.85%
CNN false positives / false negatives: 6 / 8

Screenshot index
----------------
01 Dataset inspection
02 Annotations folder
03 Images folder
04 XML annotation structure
05 Project folder
06 Initial notebook location (historical setup evidence)
07 Notebook in project root
08 Kernel and VS Code setup
09 Face cropping output
10 Skip reason analysis
11 Sample cropped faces
12 Crop dimensions
13 32px quality threshold
14 Threshold comparison
15 Clean dataset output
16 Train/validation/test split
17 Logistic Regression validation
18 PyTorch verification
19 CNN validation/training
20 Final test model comparison
21 False positive/false negative examples
22 Two-sample occlusion test
23 Full-test occlusion consistency
24 Background replacement test
