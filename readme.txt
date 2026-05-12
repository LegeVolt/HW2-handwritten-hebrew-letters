HW2 - Classifier for Handwritten Hebrew Letters (k-NN on HHD_v0)
-----------------------------------------------------------------

Submitters:
    Bar Ifergan - 324010602
    Saar Danon - 318322716


Description
-----------
The program trains and evaluates a k-Nearest Neighbors classifier on
the HHD_v0 dataset of handwritten Hebrew letters (27 classes,
~5057 images). The pipeline is:

1. Pre-processing for each image:
   - convert to greyscale
   - pad to a square with white padding (cv2.copyMakeBorder)
   - resize to 32x32 (cv2.resize)
   - flatten to a 1024-dim feature vector

2. Split the dataset randomly into 80% train / 10% validation /
   10% test, stratified per letter (so every letter appears in each
   split at the same ratio).

3. Train k-NN (sklearn.neighbors.KNeighborsClassifier, Euclidean
   distance) for k = 1, 3, 5, 7, 9, 11, 13, 15. Evaluate each k on
   the validation set and pick the k with the highest accuracy.

4. With the chosen k, evaluate on the test set and write:
   - results.txt          - chosen k + per-letter accuracy
   - confusion_matrix.csv - 27x27 confusion matrix on the test set


Files
-----
- hhd_kNN.ipynb         the main notebook (all stages above)
- readme.txt            this file
- requirements.txt      Python package list
- results.txt           output of stage 4 (created by the notebook)
- confusion_matrix.csv  output of stage 4 (created by the notebook)
- hhd/                  the HHD_v0 dataset (27 folders 0..26)


Environment
-----------
- Python 3.10 or newer
- Packages (see requirements.txt):
    opencv-python
    numpy
    scikit-learn
    pandas
    matplotlib

Tested on macOS. Should also work on Windows and Linux as long as
the packages above are installed.


How to run
----------
1. Install the packages:
       pip install -r requirements.txt

2. Make sure the dataset folder `hhd/` sits next to the notebook and
   contains 27 sub-folders named 0, 1, ..., 26, each with PNG images
   of the corresponding letter.

3. Open hhd_kNN.ipynb in Jupyter / VS Code and Run All.
   The notebook prints progress, draws an accuracy-vs-k plot, and
   writes results.txt and confusion_matrix.csv into the project
   folder.


Assumptions on the input
------------------------
- The dataset directory is named `hhd` and lives next to the
  notebook.
- Sub-folders are named 0..26 (one per letter).
- Image files are PNG / JPG that OpenCV can read.
- The random split uses a fixed seed (RANDOM_STATE = 42) so the
  results are reproducible. Change the seed at the top of the
  notebook to get a different split.


Reference
---------
[1] I. Rabaev, B. Kurar Barakat, A. Churkin and J. El-Sana.
    The HHD Dataset. The 17th International Conference on
    Frontiers in Handwriting Recognition, pp. 228-233, 2020.
