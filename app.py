from flask import Flask,render_template,request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model(
    "/Users/manasavi_ghorpade/Desktop/Fake_AI_Detection/fake_ai_model.keras"
)

def preprocess(img):
    
    img = img.resize((32,32))
    img = np.array(img)/255.0
    img = np.expand_dims(img,axis=0)

    return img

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():

    file = request.files['file']
    img = Image.open(file)

    img = preprocess(img)

    pred = model.predict(img)[0][0]

    if pred > 0.5:
        label = "AI Generated Image"
    else:
        label = "Real Image"

    confidence = round((pred if pred>0.5 else 1-pred)*100,2)

    return render_template("index.html",
                           prediction=label,
                           confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)