import tensorflow as tf
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt
import os
IMAGE_SIZE = 128
BATCH_SIZE = 64
CHANNELS = 3
EPOCHS = 20
"""from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)"""
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    r"C:\Users\gayat\OneDrive\Desktop\Project\train\New folder",
    shuffle=True,
    image_size = (IMAGE_SIZE,IMAGE_SIZE),
    batch_size = BATCH_SIZE
)
class_names = dataset.class_names
class_names
len(dataset)
plt.figure(figsize=(10,10))
for image_batch, label_batch in dataset.take(1):
    for i in range(12):
        ax = plt.subplot(3,4,i+1)
        plt.imshow(image_batch[i].numpy().astype("uint8"))
        plt.title(class_names[label_batch[i]])
        plt.axis("off")
def get_dataset_partitions_tf(ds, train_split=0.7, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    ds_size  = len(ds)
    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)
    train_size = int(train_split * ds_size)
    val_size  = int(val_split * ds_size)
    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)
    return train_ds, val_ds, test_ds
train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)
print(len(train_ds))
print(len(val_ds))
print(len(test_ds))
trains_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
resize_and_rescale = tf.keras.Sequential([
    tf.keras.layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),  # Use tf.keras.layers.Resizing directly
    tf.keras.layers.Rescaling(1.0/255)
])
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),  # Use tf.keras.layers directly
    #tf.keras.layers.RandomRotation(0.2)
])
input_shape = (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
n_classes = 6
model = models.Sequential([
    resize_and_rescale,
    data_augmentation,
    layers.Conv2D(32, (3,3), activation='relu', input_shape= input_shape),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, kernel_size = (3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, kernel_size = (3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),
    #layers.Conv2D(64, (3,3), activation = 'relu'),
    #layers.MaxPooling2D((2,2)),
    #layers.Conv2D(64, (3,3), activation = 'relu'),
    #layers.MaxPooling2D((2,2)),
    #layers.Conv2D(64, (3,3), activation = 'relu'),
    #layers.MaxPooling2D((2,2)),"""
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(n_classes, activation ='softmax'),

])
model.build(input_shape=input_shape)
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5)
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    validation_data=val_ds
)
scores = model.evaluate(test_ds)
scores
history
history.params
history.history.keys()
history.history['accuracy']
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']
plt.figure(figsize=(8,8))
plt.subplot(1,2,1)
plt.plot(range(EPOCHS), acc, label='Training Accuracy')
plt.plot(range(EPOCHS), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.subplot(1,2,2)
plt.plot(range(EPOCHS), loss, label='Training Loss')
plt.plot(range(EPOCHS), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()
import numpy as np
for images_batch, labels_batch in test_ds.take(1):
    first_image =images_batch[0].numpy().astype('uint8')
    first_label = labels_batch[0].numpy()

    print("first image to predict")
    plt.imshow(first_image)
    print("first image's actual label:", class_names[first_label])

    batch_prediction = model.predict(images_batch)
    print("predicted label: ",class_names[np.argmax(batch_prediction[0])])
def predict(model, img):
    img_array = tf.keras.preprocessing.image.img_to_array(images[i].numpy())
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)

    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence
plt.figure(figsize=(15,15))
for images, labels in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3,3,i+1)
        plt.imshow(images[i].numpy().astype("uint8"))

        predicted_class, confidence = predict(model, images[i].numpy())
        actual_class = class_names[labels[i]]
        plt.title(f"Actual: {actual_class}, \n Predicted: {predicted_class}, \n Confidence: {confidence}%")

        plt.axis("off")
def get_image_filename(image_tensor):
    """
    Retrieves the file name of an image tensor if it was loaded from a file.

    Args:
      image_tensor: A tensor representing the image.

    Returns:
      The file path of the image if available, otherwise None.
    """
    # Check if the tensor has a file attribute, which is populated when loading from files.
    file_path_tensor = image_tensor.file_path if hasattr(image_tensor, 'file_path') else None

    if file_path_tensor is not None:
      # If we have a file_path tensor, return its string value
      return file_path_tensor.numpy().decode("utf-8")

    return None

plt.figure(figsize=(15, 15))
for images, labels in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        image = images[i]
        plt.imshow(image.numpy().astype("uint8"))

        predicted_class, confidence = predict(model, image.numpy())
        actual_class = class_names[labels[i]]

        # Get the file name if available
        file_name = get_image_filename(image)
        if file_name:
            file_name = os.path.basename(file_name)  # Extract just the file name
            title_str = f"File: {file_name}\nActual: {actual_class}, \nPredicted: {predicted_class}, \nConfidence: {confidence}%"
        else:
            title_str = f"Actual: {actual_class}, \nPredicted: {predicted_class}, \nConfidence: {confidence}%"

        plt.title(title_str)
        plt.axis("off")
plt.show()
import os
save_dir = r"C:\Users\gayat\OneDrive\Desktop\Project"

# ✅ Create the folder if it doesn’t exist
os.makedirs(save_dir, exist_ok=True)

# ✅ Save the model inside the folder
model.save(os.path.join(save_dir, "my_model.keras")) 
image_path = r"C:\Users\gayat\OneDrive\Desktop\Project\train\New folder\Wet AMD\Wet AMD43_left_0_4759.jpeg"
predicted_class, confidence = predict(model,image_path)
print(f"🎯 Prediction: {predicted_class}, Confidence: {confidence}%")

import gradio as gr
import numpy as np
import gradio as gr
import numpy as np
import tensorflow as tf

# Assuming class_names is defined globally (from your previous code)
class_names = ['Hypertensivve Retinopathy','Invalid','Normal Fundus','Pathological Myopia','Proliferate DR','Wet AMD']

def predict_image(img):
    #Predicts the class of a single image
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create a batch of size 1
    predictions = model.predict(img_array)  # Assuming 'model' is defined globally
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    if confidence < 50:  # Adjust threshold as needed
        return f"Incorrect picture"
    return f"Prediction: {predicted_class}, Confidence: {confidence}%"
iface = gr.Interface(
    fn=predict_image,  # Call the prediction function
    inputs=gr.Image(type="pil"),
    #inputs=gr.Image(type="pil"),  # Specify input type as PIL Image
    outputs="text",
    title="Eye disease prediction",
    description="Upload an image and see what the classifier predicts.",
    live=True,
)

iface.launch()
import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os

# Set the model path (Update this with the actual path to your trained model)
model_path = "C:/Users/YourUsername/Desktop/Project/my_model.keras"  # Change 'YourUsername' accordingly

# Load the trained model
model = tf.keras.models.load_model(model_path)

# Define class names
class_names = ['Hypertensivve Retinopathy','Invalid','Normal Fundus','Pathological Myopia','Proliferate DR','Wet AMD']

def predict_image(image_path):
    #Predicts the class of an image given its file path.
    img = Image.open(image_path).convert("RGB")
    img = img.resize((256, 256))  # Resize to match model's input shape
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize
    
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * np.max(predictions[0]), 2)
    
    # If confidence is too low, assume it's an unrelated image
    if confidence < 50:  # Adjust threshold as needed
        return "Invalid Image", 0
    
    return predicted_class, confidence

def upload_image():
    #Handles image upload and displays prediction results.
    file_path = filedialog.askopenfilename()
    if not file_path:
        return
    
    img = Image.open(file_path)
    img = img.resize((300, 300))  # Resize for display
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk  # Keep reference
    
    predicted_class, confidence = predict_image(file_path)
    
    if predicted_class == "Invalid Image":
        messagebox.showerror("Error", "Invalid image! Please upload a valid eye disease image.")
        result_label.config(text="Prediction: None\nConfidence: None")
    else:
        result_label.config(text=f"Prediction: {predicted_class}\nConfidence: {confidence}%")

def test_model(test_images):
    #Runs predictions on a list of test images and prints results.
    for image_path in test_images:
        predicted_class, confidence = predict_image(image_path)
        print(f"Image: {image_path}\nPrediction: {predicted_class}\nConfidence: {confidence}%\n")

# Initialize Tkinter window
root = tk.Tk()
root.title("Eye Disease Prediction")
root.geometry("500x500")

# UI Elements
image_label = Label(root)
image_label.pack()

upload_button = Button(root, text="Upload Image", command=upload_image)
upload_button.pack()

result_label = Label(root, text="Prediction: None\nConfidence: None", font=("Arial", 12))
result_label.pack()

# Run the Tkinter event loop
root.mainloop()

# Example testing (Replace with actual test images)
# test_images = ["C:/Users/YourUsername/Desktop/Project/test1.jpg", "C:/Users/YourUsername/Desktop/Project/test2.jpg"]
# test_model(test_images)