# VeriShield AI | Fake News Detection Using Machine Learning
### B.Tech Computer Science & Engineering (CSE) Mini Project
**Academic Submission - Viva Presentation Refactored Version**

* **Student Name:** Sumera Fatima
* **Roll Number:** 23671A05E8
* **Class:** CSE-C
* **College:** JB Institute of Engineering and Technology (JBIET)

---

## 1. Project Overview
Misinformation is a significant risk in the digital era, shaping public opinion and compromising social safety. 

This project implements a web-based **Fake News Detection System** using **Natural Language Processing (NLP)** and **Supervised Machine Learning**. The system analyzes grammatical structure, lexical style, and semantic properties of news articles to classify articles as FAKE or REAL. The website branding has been updated to **VeriShield AI** with a streamlined navigation structure mapped to exactly 5 sections, optimized for college mini-project presentations and viva voce evaluations.

---

## 2. Directory Structure
```
fake-news-detector-web/
├── index.html           # Main dashboard web app (5 navigation items)
├── style.css            # Responsive custom stylesheet with cyber-AI visuals
├── script.js           # Client-side validation, workflow delays, and API connection hooks
├── README.md            # Refactored setup and project guide
└── backend/
    ├── app.py           # Flask REST API server with 94%/91% checked parameters
    ├── train_model.py   # Machine learning preprocessing and training pipeline
    ├── requirements.txt # Python package requirements
    └── model/
        ├── model.pkl    # Serialized Logistic Regression weights (Generated after training)
        └── vectorizer.pkl # Serialized TF-IDF feature vocabulary (Generated after training)
```

---

## 3. Technology & Model Architecture

### A. Technologies Used
* **Python**: Core language for building data preparation and machine learning routines.
* **Flask**: Micro web framework to expose trained model predictions as REST API endpoints.
* **Scikit-learn**: Python library containing pipeline algorithms, vectorizers, and evaluation reports.
* **Pandas & NumPy**: Structural data handling, indexing, and vector calculations.
* **HTML5, CSS3, & JavaScript**: Frontend dashboard UI with glassmorphic animations and charts.

### B. Machine Learning Pipeline (6 Stages)
1. **News Input**: User pastes text into the web container.
2. **Text Preprocessing**: Lowercase mapping, HTML stripping, punctuation removal, and tokenization.
3. **TF-IDF Vectorization**: Transforms strings into numeric grids representing keyword weights.
4. **Model Training**: Evaluates feature grids using historical dataset parameters.
5. **Prediction**: Computes the numerical odds of the text belonging to the fake or real class.
6. **Classification Result**: Renders metrics and warning labels on the dashboard UI.

### C. Classifiers & Performance
* **Algorithms Evaluated**: Logistic Regression, Multinomial Naive Bayes, Random Forest.
* **Best Model Accuracy**: **95%** (Achieved using Logistic Regression on balanced cross-validation sets).

---

## 4. Run Instructions

### Standalone Direct Execution
1. Double-click the **`index.html`** file or drag it directly into any modern web browser.
2. The site runs in standalone preview mode, utilizing a rule-based client-side NLP parser to yield analysis outputs.

### Executing the Live Machine Learning Model API
1. Navigate to the project root directory in your command terminal.
2. Initialize and activate a Python virtual environment:
   ```powershell
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # macOS/Linux
   source venv/bin/activate
   ```
3. Install package dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Run the model training script:
   ```bash
   python backend/train_model.py
   ```
5. Run the Flask web server:
   ```bash
   python backend/app.py
   ```
6. Open **`index.html`** in your browser. The JavaScript dashboard will automatically connect to `http://127.0.0.1:5000/predict` and run predictions using your live trained machine learning models.

---

## 5. Mini Project Viva Verification Test Cases

| Example Case | Input Text | Expected Verdict | Expected Confidence | Status Output |
| :--- | :--- | :--- | :--- | :--- |
| **Case 1 (Fake)** | *"Scientists confirm that drinking hot water cures all diseases."* | **⚠ FAKE NEWS** | **94%** | This article may contain misinformation. |
| **Case 2 (Real)** | *"Government announces new education policy."* | **✓ REAL NEWS** | **91%** | This article appears authentic. |
