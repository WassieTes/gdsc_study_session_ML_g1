🩺 Breast Cancer Detection using Logistic Regression

This project implements a Logistic Regression model to detect breast cancer (benign or malignant) using the Wisconsin Breast Cancer (Original) Dataset.
The project demonstrates a complete machine learning workflow including data cleaning, preprocessing, model training, and evaluation using Python and scikit-learn.

📌 Project Overview

Breast cancer is one of the most common cancers worldwide. Early detection significantly improves survival rates.
This project applies Logistic Regression, a supervised machine learning algorithm, to classify tumors as:

Benign (0)

Malignant (1)

The model is trained on real medical data and evaluated using standard classification metrics.

📂 Dataset

Name: Wisconsin Breast Cancer (Original) Dataset

Source: UCI Machine Learning Repository

Format: CSV file

File used: breast_cancer_bd.csv

🔑 Dataset Features

The dataset contains 11 attributes:

Sample code number (ID)

Clump Thickness

Uniformity of Cell Size

Uniformity of Cell Shape

Marginal Adhesion

Single Epithelial Cell Size

Bare Nuclei

Bland Chromatin

Normal Nucleoli

Mitoses

Class (Target variable)

🎯 Target Variable

Class = 2 → Benign (mapped to 0)

Class = 4 → Malignant (mapped to 1)

⚙️ Technologies Used

Python 3

Jupyter Notebook

pandas

numpy

matplotlib

seaborn

scikit-learn

🧠 Machine Learning Workflow

Load dataset from CSV

Inspect dataset structure and missing values

Handle missing values (? → NaN)

Convert all columns to numeric

Drop unnecessary ID column

Encode target variable

Feature scaling using StandardScaler

Train-test split (70% training, 30% testing)

Train Logistic Regression model

Evaluate model using:

Accuracy

Confusion Matrix

Classification Report

Visualize results

📊 Model Evaluation

The model is evaluated using:

Accuracy Score

Confusion Matrix

Precision, Recall, F1-score

The Logistic Regression model achieves an accuracy of approximately 95–97%, indicating strong performance on this dataset.

🖥️ How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/your-username/breast-cancer-detection.git
cd breast-cancer-detection
2️⃣ Install Required Libraries
pip install pandas numpy matplotlib seaborn scikit-learn
3️⃣ Run the Jupyter Notebook
jupyter notebook
📌 Results

The Logistic Regression model successfully classifies breast cancer tumors.

Data preprocessing plays a crucial role in improving model performance.

Feature scaling significantly improves convergence and accuracy.

🚀 Future Improvements

Add ROC Curve and AUC score

Compare with other models (SVM, Random Forest, KNN)

Deploy the model using Streamlit or Flask

Hyperparameter tuning

📜 License

This project is for educational purposes and is free to use and modify.

🙌 Acknowledgments

UCI Machine Learning Repository

scikit-learn documentation

GDG / GDSC Machine Learning Study Session
