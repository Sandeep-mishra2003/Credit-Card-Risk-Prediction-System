# 💳 End-to-End Credit Default Prediction System

An end-to-end Machine Learning web application that predicts whether a customer will default on their credit card payment next month.

This project demonstrates a production-style ML pipeline including training, transformation, prediction, and Flask deployment.

---

## 🚀 Project Overview

Financial institutions need to identify high-risk customers to reduce credit losses.  
This system predicts the likelihood of credit card default using historical customer financial data.

---

## 🏗️ Project Architecture

### Training Pipeline
Raw Data  
→ Data Ingestion  
→ Data Transformation  
→ Model Training  
→ Model & Preprocessor Saved  

### Prediction Pipeline
User Uploads CSV  
→ Preprocessing  
→ Model Prediction  
→ Output CSV Download  

---

## 🛠️ Tech Stack

- Python  
- Flask  
- Scikit-learn  
- Pandas  
- NumPy  
- HTML / CSS  

---

## 📂 Project Structure

├── app.py  
├── requirements.txt  
├── src/  
│   ├── components/  
│   ├── pipeline/  
│   ├── utils/  
├── templates/  
├── static/  
└── artifacts/  


## ⚙️ How To Run

1. Clone the repository  
2. Create virtual environment  
3. Install requirements  
4. Run `python app.py`  
5. Open http://localhost:5000/

---

## 📁 Model Training & Prediction

### 🔹 Train the Model

Open in browser:

http://localhost:5000/train

This will train the model and save the trained artifacts.

### 🔹 Generate Predictions

Open in browser:

http://localhost:5000/predict

Upload a CSV file (without the target column).  
The system will automatically download a CSV file containing predictions.
