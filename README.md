# 🌸 Iris Species Classifier

A supervised machine learning web application that classifies Iris flowers into three species — **Setosa**, **Versicolor**, and **Virginica** — based on four physical measurements: sepal length, sepal width, petal length, and petal width.

Built as **Project 2 (Data Classification Using AI)** for the DecodeLabs Industrial Training Kit.

🔗 **Live App:** _(add your Streamlit link here once deployed)_

---

## 📖 About

This project demonstrates the fundamental pipeline of supervised learning classification:

1. **Load & explore** the classic Iris dataset (150 samples, 3 balanced classes, 4 features)
2. **Scale** features using `StandardScaler` so no single measurement dominates distance calculations
3. **Split** data into training (80%) and testing (20%) sets
4. **Tune** the K value for K-Nearest Neighbors using 5-fold cross-validation (avoiding the overfitting trap of K=1)
5. **Train** a K-Nearest Neighbors (KNN) classifier
6. **Evaluate** using accuracy, F1 score, and a confusion matrix
7. **Deploy** as an interactive web app where users adjust sliders and get instant predictions

## ✨ Features

- Interactive sliders for sepal/petal measurements
- Real-time species prediction with confidence probabilities
- Visual probability bar chart
- Model performance details (confusion matrix, accuracy, F1 score)
- Clean, simple UI built with Streamlit

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| scikit-learn | Model training (KNN), scaling, evaluation metrics |
| Streamlit | Web app interface |
| pandas / NumPy | Data handling |

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~93% |
| F1 Score (macro) | ~0.93 |

## 🚀 Running Locally

Clone the repository and install dependencies:

```bash
git clone https://github.com/AbdulAakhirsaifullah/-iris-classifier.git
cd -iris-classifier
pip install -r requirements.txt
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## 📁 Project Structure

```
├── app.py                     # Streamlit web application
├── iris_classification.py     # Standalone script version (console output)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 📚 Dataset

The [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset) is a classic benchmark dataset in machine learning, containing 150 samples of iris flowers across 3 species, with 4 features measured in centimeters.

## 🔮 Future Improvements

- Compare KNN against other algorithms (Logistic Regression, Decision Tree, SVM)
- Add data visualization (scatter plots, pairplots) of the dataset
- Allow users to upload their own CSV for batch predictions
- Add unit tests for the model pipeline

## 📄 License

This project is for educational purposes as part of the DecodeLabs training program.
