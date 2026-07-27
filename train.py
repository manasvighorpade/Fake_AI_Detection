import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import regularizers
import numpy as np
import matplotlib.pyplot as plt
import os

train_dir = "/Users/manasavi_ghorpade/Desktop/Fake_AI_Detection/dataset/train"
test_dir = "/Users/manasavi_ghorpade/Desktop/Fake_AI_Detection/dataset/test"

train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(32, 32),
    batch_size=32
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(32, 32),
    batch_size=32,
    shuffle=False
)

print("Class Names:", train_dataset.class_names)


#NORMALIZATION
normalization_layer=layers.Rescaling(1./255)
train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
test_dataset = test_dataset.map(lambda x, y: (normalization_layer(x), y))

#CNN MODEL
model= keras.Sequential([

    keras.Input(shape=(32,32,3)),

    layers.Conv2D(32,(3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
  
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D((2,2)),
   

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),

    layers.Dense(128,activation='relu'),
    layers.Dense(1,activation='sigmoid')
])

#COMPILE MODEL
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

#TRAIN MODEL
history=model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=1
)

#Regularised CNN
model_reg= keras.Sequential([

    keras.Input(shape=(32,32,3)),

    layers.Conv2D(32,(3,3), activation='relu',
                  kernel_regularizer=regularizers.l2(0.001)),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Conv2D(64,(3,3),activation='relu',kernel_regularizer=regularizers.l2(0.001)),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Conv2D(128,(3,3),activation='relu',kernel_regularizer=regularizers.l2(0.001)),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Flatten(),

    layers.Dense(128,activation='relu',kernel_regularizer=regularizers.l2(0.001)),
    layers.Dropout(0.5),
    layers.Dense(1,activation='sigmoid')
])
model_reg.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_reg=model_reg.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=1
)

#MODEL COMPARISON

print("Base Model Final Validation Accuracy:",
      history.history['val_accuracy'][-1])

print("Regularized Model Final Validation Accuracy:",
      history_reg.history['val_accuracy'][-1])

#EVALUATE MODEL

print("\nBase Model Evaluation:")
base_loss,base_acc=model.evaluate(test_dataset)
print("Loss:",base_loss)
print("Accuracy:",base_acc)

print("\nRegularized Model Evaluation:")
reg_loss,reg_acc=model_reg.evaluate(test_dataset)
print("Loss:",reg_loss)
print("Accuracy:",reg_acc)

#FOR PREDICTIONS
from sklearn.metrics import confusion_matrix,classification_report
import numpy as np 
 
 # Get predictions directly
y_pred_base = model.predict(test_dataset)
y_pred_base = (y_pred_base > 0.5).astype(int).flatten()

y_pred_reg = model_reg.predict(test_dataset)
y_pred_reg = (y_pred_reg > 0.5).astype(int).flatten()

# Get true labels properly
y_true = np.concatenate([y.numpy() for x, y in test_dataset])

#CLASSIFICATION REPORT
print("\nBase Model Classification Report:")
print(classification_report(y_true, y_pred_base))

print("\nRegularized Model Classification Report:")
print(classification_report(y_true, y_pred_reg))

#CONFUSION MATRIX

print("\nConfusion Matrix for Base Model:")
print(confusion_matrix(y_true,y_pred_base))

print("\nConfusion Matrix for Regularized Model:")
print(confusion_matrix(y_true,y_pred_reg))

#PLOT GRAPHS
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Base Model Accuracy')
plt.legend(['Train','Validation'])
plt.show()

plt.figure()
plt.plot(history_reg.history['accuracy'])
plt.plot(history_reg.history['val_accuracy'])
plt.title('Regularized Model Accuracy')
plt.legend(['Train','Validation'])
plt.show()

#ROC CURVE
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

y_prob_base=model.predict(test_dataset).flatten()
y_prob_reg=model_reg.predict(test_dataset).flatten()

y_true=np.concatenate([y.numpy() for x ,y in test_dataset])

fpr_base,tpr_base,thresholds_base=roc_curve(y_true,y_prob_base)
roc_auc_base=auc(fpr_base,tpr_base)

fpr_reg,tpr_reg,thresholds_reg=roc_curve(y_true,y_prob_reg)
roc_auc_reg=auc(fpr_reg,tpr_reg)

plt.figure()

plt.plot(fpr_base,tpr_base,label=f'Base CNN(AUC={roc_auc_base:.2f})')
plt.plot(fpr_reg,tpr_reg,label=f'Regularized CNN(AUC={roc_auc_reg:.2f})')

plt.plot([0,1],[0,1],linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC AUC CURVE")
plt.legend()
plt.show()

#“Both models achieved high AUC values (>0.95), indicating strong separability. 
# The regularized model slightly reduced AUC, suggesting the base CNN was not significantly overfitting. 
# Therefore, regularization did not provide major generalization improvement in this case.”
train_dataset_resnet = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(224,224),
    batch_size=32
).take(600)

test_dataset_resnet = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(224,224),
    batch_size=32,
    shuffle=False
).take(120)

train_dataset_resnet = train_dataset_resnet.map(lambda x,y:(normalization_layer(x),y))
test_dataset_resnet = test_dataset_resnet.map(lambda x,y:(normalization_layer(x),y))
#ResNet50
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers,models

base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False

model_resnet = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model_resnet.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_resnet = model_resnet.fit(
    train_dataset_resnet,
    validation_data=test_dataset_resnet,
    epochs=1
)

base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

model_resnet.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_finetune = model_resnet.fit(
    train_dataset_resnet,
    validation_data=test_dataset_resnet,
    epochs=1
)

#SAVE model
model_resnet.save("fake_ai_resnet_model.keras")

