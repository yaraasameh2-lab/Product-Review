# Product Review Classifier

A desktop application that analyzes a product review written in English and classifies its sentiment. The project includes a Jupyter notebook for data exploration and model training, plus a Tkinter GUI for predictions with a saved machine learning pipeline.

## Project files

- [`Product_Review_Classifier_Complete_Notebook.ipynb`](./Product_Review_Classifier_Complete_Notebook.ipynb) — explores the data, trains and evaluates models, and saves the final pipeline.
- [`gui.py`](./gui.py) — desktop interface for classifying reviews.
- [`Dataset-SA.csv`](./Dataset-SA.csv) — project dataset. [Download the dataset](./Dataset-SA.csv).
- `Models/final_review_pipeline.joblib` — trained pipeline created by running the notebook; required by the GUI.

Keep `gui.py`, the notebook, `Dataset-SA.csv`, and the `Models` folder in the project directory as described below. The notebook searches for CSV files in `Dataset/` and in the current directory, so the included CSV can be kept beside the notebook.

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab (for model training)
- Python packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib notebook
```

Tkinter is included with most standard Windows Python installations.

## Dataset

The included file is named `Dataset-SA.csv`. The notebook expects a review-text column named `Review`, `review_text`, or `text`, and a sentiment-label column named `Sentiment`, `sentiment`, or `label`. Optional columns such as `Summary`, `Rate`, and `product_name` can also be used for exploratory analysis.

If you use a different dataset or have multiple CSV files in the project, set `DATA_PATH` near the start of the notebook to the desired file path. The notebook otherwise selects the first CSV it finds in `Dataset/` or the current directory.

## Train and run

1. Place the dataset beside the notebook, or in a `Dataset/` folder.
2. Open `Product_Review_Classifier_Complete_Notebook.ipynb` and run its cells in order. The notebook creates `Models/final_review_pipeline.joblib`.
3. From the project directory, launch the GUI:

```bash
python gui.py
```

4. Enter an English product review and choose **Analyze Review**. Choose **Clear** to reset the input and result.

The GUI expects the saved model at `Models/final_review_pipeline.joblib`, relative to `gui.py`. Run the notebook first if that file does not exist.

## Model and processing

The notebook preprocesses review text with a TF-IDF vectorizer using unigrams and bigrams, then trains and compares several classifiers. It includes model evaluation and hyperparameter tuning. The final notebook cell saves the **Linear SVM** pipeline for use by the GUI.

The GUI displays a confidence score only when the loaded estimator supports `predict_proba`. The saved Linear SVM model (`LinearSVC`) does not provide that method, so the app will report that a confidence score is unavailable.

## Project workflow

```mermaid
flowchart LR
    A[Product review CSV] --> B[Clean and inspect data]
    B --> C[TF-IDF text features]
    C --> D[Train and evaluate classifiers]
    D --> E[Save Linear SVM pipeline]
    E --> F[ Tkinter desktop app ]
    F --> G[Predicted sentiment]
```

## Reported model scores

The notebook's final cell reports these scores for the selected Linear SVM model:

```mermaid
xychart-beta
    title "Linear SVM test scores"
    x-axis [Accuracy, "Macro F1"]
    y-axis "Score (%)" 0 --> 100
    bar [87.78, 65.92]
```

Accuracy measures the share of correct predictions overall. Macro F1 averages the F1 score across sentiment classes, giving each class equal weight. Scores can change if you retrain with a different dataset or setup.
## Evaluation notes

The notebook uses a stratified 80/20 train/test split with random state 42. Reported metrics depend on the dataset and training run and may differ with other data or package versions. The text-processing configuration is set up for English reviews.

