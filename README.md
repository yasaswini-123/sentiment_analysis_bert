# BERT-Based Movie Review Sentiment Analysis

## Project Overview

This project implements a **BERT-based Movie Review Sentiment Analysis System** using the IMDb movie review dataset.

The project uses the pretrained `bert-base-uncased` Transformer model and fine-tunes it for binary sentiment classification. It predicts whether a movie review expresses a **Positive** or **Negative** sentiment.

A Streamlit application provides an interactive interface where users can enter movie reviews and receive sentiment predictions with confidence scores.

## Objectives

- Understand and implement BERT for Natural Language Processing.
- Fine-tune a pretrained BERT model for sentiment classification.
- Preprocess and tokenize IMDb movie reviews.
- Evaluate the model using accuracy, precision, recall, and F1-score.
- Visualize training performance and classification results.
- Build an interactive Streamlit application for sentiment prediction.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- BERT (`bert-base-uncased`)
- Scikit-learn
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Google Colab
- Jupyter Notebook

## Dataset

The project uses the **IMDb Movie Reviews Dataset (ACL IMDb)**.

The original dataset contains:

- 25,000 training reviews
- 25,000 testing reviews
- Positive and negative sentiment labels

### Dataset Used for This Experiment

The notebook uses stratified subsets of the original dataset:

| Dataset | Number of Reviews |
|---|---:|
| Training | 6,000 |
| Validation | 1,500 |
| Testing | 3,000 |
| **Total used** | **10,500** |

### Sentiment Labels

- `0` – Negative
- `1` – Positive

## Model Architecture

The project uses the pretrained **BERT Base Uncased** model.

BERT is a Transformer-based language model that uses bidirectional contextual representations to understand relationships between words in a sentence.

The model was loaded using Hugging Face's `AutoModelForSequenceClassification` with two output classes.

### Tokenization

The BERT tokenizer converts movie reviews into token IDs and attention masks.

Configuration:

- Model: `bert-base-uncased`
- Maximum sequence length: 128
- Padding: `max_length`
- Truncation: Enabled

## Training Configuration

| Parameter | Value |
|---|---|
| Pretrained Model | bert-base-uncased |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Batch Size | 8 |
| Epochs | 1 |
| Loss Function | CrossEntropyLoss |
| Maximum Sequence Length | 128 |
| Device Recorded | CPU |

## Training Results

The recorded training and validation results are:

| Metric | Result |
|---|---:|
| Training Loss | 0.4097 |
| Training Accuracy | 80.40% |
| Validation Loss | 0.3316 |
| Validation Accuracy | 87.00% |

## Model Evaluation

The model was evaluated using a separate test subset containing 3,000 reviews.

### Test Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.92 | 0.80 | 0.85 | 1,500 |
| Positive | 0.82 | 0.93 | 0.87 | 1,500 |
| **Accuracy** | | | **0.86** | **3,000** |

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Visualizations

The project includes:

- Training and validation accuracy graph
- Training and validation loss graph
- Confusion matrix

These visualizations help understand the model's training performance and classification behavior.

## Streamlit Application

A Streamlit application was developed to make the trained BERT model accessible through an interactive interface.

### Application Features

- Enter a movie review.
- Predict positive or negative sentiment.
- Display the prediction confidence.
- Analyze different movie reviews interactively.

## Project Structure

```text
SENTIMENT_ANALYSIS_BERT/
│
├── bert_sentiment_model/          # Locally saved trained model
│
├── output/
│   ├── Screenshot from ...png
│   └── ...
│
├── app.py                         # Streamlit application
│
├── sentiment_analysis_movie_Bert(1).ipynb
│                                   # Model training and evaluation
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** The trained model directory is kept locally and excluded from GitHub because of its large file size.

## Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd SENTIMENT_ANALYSIS_BERT
```

### 3. Create a Virtual Environment

```bash
python3 -m venv newenv
```

Activate it on Linux:

```bash
source newenv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** To run predictions, the trained BERT model files must be available in the expected `bert_sentiment_model/` directory. They are not included in this GitHub repository.

## Learning Outcomes

Through this project, I explored:

- Transformer-based NLP models.
- BERT tokenization and contextual embeddings.
- Fine-tuning pretrained language models.
- Text classification using PyTorch.
- Model evaluation and performance visualization.
- Deploying an NLP model using Streamlit.

## Author

**Yasaswini**

B.Tech – Computer Science and Engineering