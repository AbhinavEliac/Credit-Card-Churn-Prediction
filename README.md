# 💳 Credit Card Customer Churn Prediction using Deep Learning (MLP)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

An end-to-end Deep Learning binary classification project designed to predict customer churn in credit card services using a **Multi-Layer Perceptron (MLP)** model implemented in **TensorFlow / Keras**.

---

## 📋 Table of Contents
- [📌 Project Overview](#-project-overview)
- [🧠 Deep Learning & MLP Fundamentals](#-deep-learning--mlp-fundamentals)
  - [What is a Multi-Layer Perceptron (MLP)?](#what-is-a-multi-layer-perceptron-mlp)
  - [Core Architectural Components](#core-architectural-components)
  - [Mathematical Formulation](#mathematical-formulation)
  - [Why MLP for Customer Churn Prediction?](#why-mlp-for-customer-churn-prediction)
- [📊 Dataset Description](#-dataset-description)
- [🛠️ Data Preprocessing & Feature Engineering](#️-data-preprocessing--feature-engineering)
- [🏗️ Model Architecture & Training](#️-model-architecture--training)
- [📁 Project Structure](#-project-structure)
- [🚀 Quickstart & Setup Guide](#-quickstart--setup-guide)
- [📈 Performance Evaluation & Metrics](#-performance-evaluation--metrics)
- [👨‍💻 Author](#-author)

---

## 📌 Project Overview

Customer churn occurs when credit card customers cancel their accounts or stop using services. For financial institutions and credit card companies, acquiring a new customer can cost 5x to 25x more than retaining an existing one.

This project builds a predictive Artificial Neural Network (**Multi-Layer Perceptron / MLP**) that analyzes customer demographic details, financial standing, product usage behaviors, and interaction history to identify customers who are at a high risk of churning (`Exited = 1`). 

By detecting churn early, banking institutions can deliver targeted retention campaigns, offers, and proactive support to retain high-value customers.

---

## 🧠 Deep Learning & MLP Fundamentals

### What is a Multi-Layer Perceptron (MLP)?

A **Multi-Layer Perceptron (MLP)** is a class of feedforward Artificial Neural Networks (ANN) consisting of at least three layers of nodes: an **input layer**, one or more **hidden layers**, and an **output layer**. Except for the input nodes, each node is a neuron that uses a non-linear activation function.

```
       INPUT LAYER                 HIDDEN LAYERS                OUTPUT LAYER
  (32 Feature Inputs)           (Dense Artificial Neurons)     (Binary Churn Probability)

     [ Feature 1 ] ─────────► [ Neuron 1 ] ───► [ Neuron A ]
     [ Feature 2 ] ─────────► [ Neuron 2 ] ───► [ Neuron B ] ───► [ Sigmoid ] ──► P(Churn)
          ...                   ...               ...
     [ Feature 32] ─────────► [ Neuron N ] ───► [ Neuron K ]
```

---

### Core Architectural Components

1. **Input Layer**:
   - Accepts preprocessed input features $X = [x_1, x_2, \dots, x_n]$.
   - In this project, categorical variables are one-hot encoded and numerical columns standard-scaled, yielding a 32-dimensional feature space.

2. **Hidden Dense Layers**:
   - Fully connected layers where every neuron receives inputs from all neurons of the preceding layer.
   - Computes weighted sums, adds bias vectors, and passes the output through a non-linear activation function.

3. **Activation Functions**:
   - **ReLU (Rectified Linear Unit)**: Used in hidden layers.
     $$f(x) = \max(0, x)$$
     *Allows the network to learn non-linear patterns without suffering from the vanishing gradient problem.*
   - **Sigmoid Activation**: Used in the single output neuron.
     $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
     *Squashes raw model logits into a real probability value bounded in $(0, 1)$.*

4. **Loss Function (Binary Cross-Entropy / Log Loss)**:
   - Quantifies the difference between predicted probabilities $\hat{y}_i$ and actual binary targets $y_i \in \{0, 1\}$:
     $$\mathcal{L}(y, \hat{y}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

5. **Optimization & Backpropagation**:
   - Uses gradient descent optimization algorithms (e.g., **Adam** / **SGD**) to compute partial derivatives via the chain rule ($\frac{\partial \mathcal{L}}{\partial W}$) and update network weights iteratively:
     $$W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial \mathcal{L}}{\partial W^{(l)}}$$

---

### Mathematical Formulation

For a layer $l$ with activation vector $a^{[l-1]}$ from the previous layer, weight matrix $W^{[l]}$, and bias vector $b^{[l]}$:

$$\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}$$
$$\mathbf{a}^{[l]} = g^{[l]}(\mathbf{z}^{[l]})$$

Where $g^{[l]}$ denotes the activation function of layer $l$.

---

### Why MLP for Customer Churn Prediction?

- **Non-Linear Feature Interaction**: Traditional linear models struggle to capture complex non-linear relationships (e.g., how credit limit interacts non-linearly with total revolving balance and quarterly transaction changes).
- **Tabular Representation Learning**: Dense layers dynamically learn latent feature representations directly from multi-dimensional financial metrics.
- **Probabilistic Scoring**: Provides calibrated confidence scores enabling risk-tier segmentation for business decision-making.

---

## 📊 Dataset Description

The dataset `credit_card_churn.csv` consists of **10,127 customer records** and **23 original attributes** covering demographic data, relationship duration, credit limits, transaction behaviors, and churn status.

### Attribute Summary Table

| Category | Column Name | Description |
| :--- | :--- | :--- |
| **Target Variable** | `Attrition_Flag` | Customer Activity Status (`Existing Customer` vs `Attrited Customer`) |
| **Demographics** | `Customer_Age` | Age of customer in years |
| | `Gender` | Male (M) or Female (F) |
| | `Dependent_count` | Number of dependents |
| | `Education_Level` | High School, Graduate, Uneducated, College, Post-Graduate, etc. |
| | `Marital_Status` | Married, Single, Divorced, Unknown |
| | `Income_Category` | Annual Income Category (<$40K, $40K-$60K, $60K-$80K, etc.) |
| **Account Info** | `Card_Category` | Type of credit card (Blue, Silver, Gold, Platinum) |
| | `Months_on_book` | Period of relationship with bank (months) |
| | `Total_Relationship_Count` | Total number of products held by customer |
| | `Credit_Limit` | Credit limit on credit card |
| | `Avg_Utilization_Ratio` | Average Card Utilization Ratio |
| **Behavioral Metrics** | `Total_Revolving_Bal` | Total Revolving Balance on credit card |
| | `Avg_Open_To_Buy` | Open to Buy Credit Limit (Average of last 12 months) |
| | `Total_Amt_Chng_Q4_Q1` | Change in Transaction Amount (Q4 over Q1) |
| | `Total_Trans_Amt` | Total Transaction Amount in last 12 months |
| | `Total_Trans_Ct` | Total Transaction Count in last 12 months |
| | `Total_Ct_Chng_Q4_Q1` | Change in Transaction Count (Q4 over Q1) |
| | `Months_Inactive_12_mon` | Number of months inactive in the last 12 months |
| | `Contacts_Count_12_mon` | Number of contacts in the last 12 months |

---

## 🛠️ Data Preprocessing & Feature Engineering

1. **Feature Drop & Data Cleaning**:
   - Dropped identifier column `CLIENTNUM`.
   - Removed pre-calculated Naive Bayes columns included in the original dataset metadata.

2. **Target Encoding**:
   - Converted target `Attrition_Flag` into binary target `Exited`:
     - `Existing Customer` $\rightarrow$ `0`
     - `Attrited Customer` $\rightarrow$ `1`

3. **Categorical Feature Encoding**:
   - Applied **One-Hot Encoding** (`pd.get_dummies` with `drop_first=True`) to encode nominal variables:
     - `Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`.
   - Resulted in **32 final features**.

4. **Train-Test Partitioning**:
   - Stratified split into **80% Training Set** and **20% Testing Set** (`random_state=42`).

5. **Feature Scaling**:
   - Applied `StandardScaler` to bring all numerical features onto a uniform scale (mean = 0, standard deviation = 1):
     $$z = \frac{x - \mu}{\sigma}$$
   - Prevents features with large magnitude ranges (e.g., `Credit_Limit`, `Total_Trans_Amt`) from dominating weight updates during gradient descent.

---

## 🏗️ Model Architecture & Training

The Multi-Layer Perceptron architecture is implemented using **Keras Sequential API**:

```python
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# Model Initialization
model = Sequential([
    Dense(units=64, activation='relu', input_shape=(32,)),
    Dense(units=32, activation='relu'),
    Dense(units=16, activation='relu'),
    Dense(units=1, activation='sigmoid')
])

# Compilation
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Recall(), tf.keras.metrics.Precision()]
)
```

---

## 📁 Project Structure

```
Churn_Prediction_DL/
│
├── credit_card_churn.csv                           # Raw Credit Card Dataset
├── credit_card_customer_churn_rate_prediction.ipynb # Complete Notebook (EDA, Preprocessing, MLP)
├── requirements.txt                                # Python Dependencies
└── README.md                                       # Project Documentation
```

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system.

### 2. Clone Repository
```bash
git clone https://github.com/Abhinavgupta15/Churn_Prediction_DL.git
cd Churn_Prediction_DL
```

### 3. Create Virtual Environment
```bash
# Windows
python -m venv env
env\Scripts\activate

# macOS / Linux
python3 -m venv env
source env/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook
```bash
jupyter notebook credit_card_customer_churn_rate_prediction.ipynb
```

---

## 📈 Performance Evaluation & Metrics

In credit card churn prediction, minimizing **False Negatives** (failing to identify a customer who is about to churn) is critical. The model is evaluated across multiple metrics:

- **Accuracy**: Overall proportion of correctly classified customers.
- **Precision**: Proportion of true churners among all predicted churners.
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall (Sensitivity)**: Proportion of actual churners correctly caught by the model.
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1-Score**: Harmonic mean of Precision and Recall.
  $$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **ROC-AUC**: Evaluates model discrimination capability across all classification thresholds.

---

## 👨‍💻 Author

**Abhinav Gupta**
- **Email**: [abhinavgupta15.ag@gmail.com](mailto:abhinavgupta15.ag@gmail.com)
- **GitHub**: [@Abhinavgupta15](https://github.com/)

---

<p center="center">
  <i>If you found this project helpful, give it a ⭐️ on GitHub!</i>
</p>
