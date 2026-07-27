# 🧠 Fake AI Image Detection using Deep Learning

## 📌 Project Overview

This project detects whether an image is **AI-generated** or **Real** using Deep Learning techniques. Multiple models were implemented and compared, including a basic CNN, a Regularized CNN, and Transfer Learning using ResNet50.

A Flask web application allows users to upload an image and instantly receive the prediction with confidence.

---

## 🚀 Features

- Detects AI-generated and Real images
- CNN based image classifier
- Regularized CNN with Dropout and L2 Regularization
- ResNet50 Transfer Learning model
- Flask Web Application
- Model comparison
- Confusion Matrix
- Classification Report
- ROC-AUC Curve
- Accuracy Visualization

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Flask
- NumPy
- Matplotlib
- Scikit-learn
- HTML
- CSS

---

## 📂 Project Structure

```
Fake_AI_Detection/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── fake_ai_model.h5
├── fake_ai_resnet_model.keras
│
├── dataset/
│   ├── train/
│   └── test/
│
├── templates/
├── static/
├── uploads/
├── images/
```

---

## 🧠 Models Used

### Base CNN
- Conv2D
- MaxPooling
- Dense Layer
- Sigmoid Output

### Regularized CNN
- Dropout
- L2 Regularization

### Transfer Learning
- ResNet50 (ImageNet)
- Fine Tuning

---

## 📊 Results

- CNN Model
- Regularized CNN
- ResNet50 Transfer Learning

Evaluation Metrics:

- Accuracy
- Loss
- Confusion Matrix
- Classification Report
- ROC-AUC Score

---

## 📸 Project Screenshots

### Home Page

*(Add screenshot here)*

### Prediction Result

*(Add screenshot here)*

### Accuracy Graph

*(Add screenshot here)*

### ROC Curve

*(Add screenshot here)*

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Fake_AI_Detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Flask application

```bash
python app.py
```

---

## 🎯 Future Improvements

- Vision Transformer (ViT)
- EfficientNet
- Explainable AI (Grad-CAM)
- Deepfake Video Detection
- Mobile Application

---

## 👩‍💻 Author

**Manasvi Ghorpade**

Computer Science Engineering Student

Interested in Machine Learning, Deep Learning, Computer Vision and Data Analytics.

---

## ⭐ If you found this project useful, please give it a Star.