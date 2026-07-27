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
<img width="2560" height="1515" alt="D33882C6-0714-42AF-A441-65849F510D8B_1_201_a" src="https://github.com/user-attachments/assets/cd8fd1dd-e583-4e8b-9550-18e5135121f2" />


### Prediction Result
<img width="2560" height="1515" alt="7863FCF4-A009-4D32-8956-A2D8AC4A9BF0_1_201_a" src="https://github.com/user-attachments/assets/9aebf743-4649-4144-89ba-ccbe8920da69" />


### Accuracy Graph
<img width="1280" height="832" alt="1F3C44A3-EF8D-4283-A108-65D2D106F266" src="https://github.com/user-attachments/assets/0852f651-d929-4b0b-982f-94ca4eaf1655" />


### ROC Curve

<img width="1280" height="832" alt="ACEA6770-8F0E-4EEE-9381-101191C0E6C7" src="https://github.com/user-attachments/assets/416de0ae-f52e-4815-800e-fd8a35b2539b" />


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
