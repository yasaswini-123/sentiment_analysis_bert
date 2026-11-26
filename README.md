# 🎬 BERT-Based Movie Review Sentiment Analysis

## 📌 1. Project Overview

This project implements a **BERT-based Movie Review Sentiment Analysis System** using the IMDb movie review dataset.

The project uses the pretrained `bert-base-uncased` Transformer model and fine-tunes it for binary sentiment classification. It predicts whether a movie review expresses a **Positive** or **Negative** sentiment.

A Streamlit application provides an interactive interface where users can enter movie reviews and receive sentiment predictions with confidence scores.

---

## 🎯 2. Objectives

- Understand and implement BERT for Natural Language Processing.
- Fine-tune a pretrained BERT model for sentiment classification.
- Preprocess and tokenize IMDb movie reviews.
- Evaluate the model using accuracy, precision, recall, and F1-score.
- Visualize training performance and classification results.
- Build an interactive Streamlit application for sentiment prediction.

---

## 📂 3. Dataset

**Dataset:** IMDb Large Movie Review Dataset (ACL IMDb)

The project uses the IMDb Movie Reviews Dataset released by Stanford AI.

The original dataset contains 50,000 labelled movie reviews divided into positive and negative categories.

### Official Dataset Download

Download the dataset from the official Stanford AI website:

**Dataset Website:**

https://ai.stanford.edu/~amaas/data/sentiment/

**Direct Download:**

https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz

### Download Dataset Using Terminal (Ubuntu/Linux)

Run these commands from your project directory:

```bash
# Create dataset directory
mkdir -p dataset

# Download IMDb dataset
wget -O dataset/aclImdb_v1.tar.gz \
https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz

# Extract the downloaded dataset
tar -xzf dataset/aclImdb_v1.tar.gz -C dataset

# Verify extracted files
ls dataset/aclImdb
```

### Dataset Structure

After extraction, the dataset will have the following structure:

```text
dataset/
└── aclImdb/
    ├── train/
    │   ├── pos/
    │   ├── neg/
    │   └── unsup/
    ├── test/
    │   ├── pos/
    │   └── neg/
    ├── imdb.vocab
    ├── imdbEr.txt
    └── README
```

### Original Dataset Distribution

| Dataset | Number of Reviews |
|---|---:|
| Original training dataset | 25,000 |
| Original testing dataset | 25,000 |
| **Total labelled reviews** | **50,000** |

### Dataset Used for This Experiment

The notebook uses stratified subsets of the original dataset:

| Dataset | Number of Reviews |
|---|---:|
| Training | 6,000 |
| Validation | 1,500 |
| Testing | 3,000 |
| **Total used** | **10,500** |

The training and validation subsets are selected from the original training data. The test subset is selected separately from the official test data.

The unlabelled `unsup` reviews are not used in this supervised classification experiment.

### Sentiment Labels

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Positive |

**Important:** The IMDb dataset is not included in this GitHub repository because of its large size. Download and extract it locally before running the notebook or training scripts.

---

## 🧠 4. Model Architecture

The project uses the pretrained **BERT Base Uncased** model.

BERT is a Transformer-based language model that uses bidirectional contextual representations to understand relationships between words in a sentence.

The model was loaded using Hugging Face's `AutoModelForSequenceClassification` with two output classes.

### Tokenization

The BERT tokenizer converts movie reviews into token IDs and attention masks.

Configuration:

| Parameter | Value |
|---|---|
| Model | `bert-base-uncased` |
| Maximum sequence length | 128 |
| Padding | `max_length` |
| Truncation | Enabled |
| Output classes | 2 |

### Model Processing Workflow

1. A movie review is provided as input.
2. The BERT tokenizer converts the text into token IDs.
3. Attention masks identify valid tokens and padding.
4. BERT processes the token representations through its Transformer encoder.
5. The classification head generates scores for two sentiment classes.
6. The predicted class is selected based on the model output.

### Output Classes

- `0` – Negative
- `1` – Positive

---

## ⚙️ 5. Training Configuration

The model is fine-tuned using PyTorch and Hugging Face Transformers.

| Parameter | Value |
|---|---|
| Pretrained Model | `bert-base-uncased` |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Batch Size | 8 |
| Epochs | 1 |
| Loss Function | CrossEntropyLoss |
| Maximum Sequence Length | 128 |
| Device Recorded | CPU |
| Framework | PyTorch |

### Training Process

1. Load the pretrained BERT model and tokenizer.
2. Prepare and tokenize the movie reviews.
3. Create PyTorch datasets and DataLoaders.
4. Configure the optimizer and loss function.
5. Fine-tune the model using training data.
6. Monitor training and validation performance.
7. Save the trained model.
8. Evaluate the model using the test subset.

---

## 📊 6. Training Results

The recorded training and validation results are:

| Metric | Result |
|---|---:|
| Training Loss | 0.4097 |
| Training Accuracy | 80.40% |
| Validation Loss | 0.3316 |
| Validation Accuracy | 87.00% |

---

## 🧪 7. Model Evaluation

The model was evaluated using a separate test subset containing 3,000 reviews.

### Test Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.92 | 0.80 | 0.85 | 1,500 |
| Positive | 0.82 | 0.93 | 0.87 | 1,500 |
| **Accuracy** | - | - | **0.86** | **3,000** |

### Evaluation Metrics

- **Accuracy:** Measures the percentage of correctly classified reviews.
- **Precision:** Measures how many predicted reviews of a particular class are correct.
- **Recall:** Measures how many actual reviews of a particular class are correctly identified.
- **F1-score:** Represents the harmonic mean of precision and recall.
- **Confusion Matrix:** Shows the distribution of correct and incorrect predictions.

---

## 📈 8. Visualizations

The project includes the following visualizations:

### 1. Training and Validation Accuracy

Displays training and validation accuracy across the training process.

### 2. Training and Validation Loss

Shows how the training and validation losses change during model fine-tuning.

### 3. Confusion Matrix

Visualizes the actual and predicted sentiment classifications.

These visualizations help understand the model's training performance and classification behaviour.

---

## 🖥️ 9. Streamlit Application

A Streamlit application was developed to make the trained BERT model accessible through an interactive interface.

### Application Features

- Enter a movie review.
- Predict positive or negative sentiment.
- Display the prediction confidence.
- Analyze different movie reviews interactively.

### Application Workflow

1. User enters a movie review.
2. The review is tokenized using the BERT tokenizer.
3. The trained BERT model processes the input.
4. The model generates sentiment scores.
5. The application displays the predicted sentiment and confidence.

The application uses the saved model and does not retrain it for every prediction.

---

## 🗂️ 10. Project Structure

```text
SENTIMENT_ANALYSIS_BERT/
│
├── dataset/
│   └── aclImdb/
│       ├── train/
│       ├── test/
│       ├── imdb.vocab
│       ├── imdbEr.txt
│       └── README
│
├── bert_sentiment_model/
│   └── Locally saved trained model files
│
├── output/
│   ├── Screenshot from ...png
│   └── ...
│
├── app.py
│
├── sentiment_analysis_movie_Bert(1).ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** The structure above documents the expected project organization. Keep it synchronized with the actual files in your repository.

The dataset and trained model directory are kept locally and excluded from GitHub because of their large size.

---

## 🛠️ 11. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Model training and tensor operations |
| Hugging Face Transformers | Pretrained BERT model and tokenizer |
| BERT | Contextual text representation and classification |
| Scikit-learn | Dataset splitting and evaluation metrics |
| NumPy | Numerical operations |
| Matplotlib | Training visualizations |
| Seaborn | Confusion matrix visualization |
| Streamlit | Interactive web application |
| Google Colab | Model development and experimentation |
| Jupyter Notebook | Code development and experimentation |

---

## 🚀 12. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd SENTIMENT_ANALYSIS_BERT
```

### Step 3: Create a Virtual Environment

For Ubuntu/Linux:

```bash
python3 -m venv newenv
```

Activate the environment:

```bash
source newenv/bin/activate
```

### Step 4: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Step 5: Download and Prepare the Dataset

The dataset is not included in the repository.

Download and extract it using:

```bash
mkdir -p dataset

wget -O dataset/aclImdb_v1.tar.gz \
https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz

tar -xzf dataset/aclImdb_v1.tar.gz -C dataset
```

Verify the dataset:

```bash
ls dataset/aclImdb
```

### Step 6: Prepare the Trained BERT Model

The trained model directory is excluded from GitHub.

Make sure the saved BERT model and tokenizer files are available in:

```text
bert_sentiment_model/
```

If the model was saved separately in Google Colab, download the model folder and place it in the project directory.

The model directory should contain the configuration, model weights, and tokenizer files generated by Hugging Face.

### Step 7: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

---

## 📌 13. Important Notes

- The project uses the pretrained `bert-base-uncased` model.
- The model is fine-tuned for binary sentiment classification.
- The experiment uses 6,000 training reviews, 1,500 validation reviews, and 3,000 test reviews.
- The official IMDb dataset contains 50,000 labelled reviews.
- The trained model directory is excluded from GitHub.
- The dataset is excluded from GitHub because of its large size.
- Download the dataset and provide the trained model separately before running the application.
- The Streamlit application performs inference using the saved model without retraining.

---

## 🎓 14. Learning Outcomes

Through this project, I explored:

- Transformer-based NLP models.
- BERT tokenization and contextual embeddings.
- Fine-tuning pretrained language models.
- Text classification using PyTorch.
- Hugging Face Transformers.
- Model evaluation and performance visualization.
- Deploying an NLP model using Streamlit.

---

## 👩‍💻 15. Author

**Yasaswini**

B.Tech – Computer Science and Engineering


## ⭐ 16. Acknowledgements

- Stanford AI – IMDb Large Movie Review Dataset
- Google Colab
- Hugging Face Transformers
- PyTorch
- Scikit-learn
- Streamlit

---
