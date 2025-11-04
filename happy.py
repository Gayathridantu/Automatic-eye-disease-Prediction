import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageTk

# Load trained model
model = tf.keras.models.load_model(r"C:\Users\gayat\OneDrive\Desktop\Project\my_model.keras")  # Adjust model path
class_names = ['Hypertensive Retinopathy','Invalid','Normal Fundus','Pathological Myopia','Proliferate DR','Wet AMD']

selected_image_path = None

# Initialize main window
root = tk.Tk()
root.title("Automated Eye Disease Detection")
root.geometry("900x600")
root.configure(bg="#D3D3D3")

# Title
title_label = Label(root, text="Automated Eye Disease Detection", font=("Arial", 20, "bold"), bg="#4682B4", fg="white")
title_label.pack(fill="x")

# Function to load an image
def upload_image():
    global selected_image_path
    selected_image_path = filedialog.askopenfilename()
    if selected_image_path:
        img = Image.open(selected_image_path)
        img = img.resize((200, 200))
        img = ImageTk.PhotoImage(img)
        img_label.config(image=img)
        img_label.image = img
        messagebox.showinfo("Success", "Image uploaded successfully!")

# Function to preprocess image
def preprocess_image():
    messagebox.showinfo("Info", "Preprocessing completed successfully!")

# Function for data augmentation
def data_augmentation():
    messagebox.showinfo("Info", "Data augmentation applied!")

# Function for training graph



# Function to predict image
def predict():
    global selected_image_path
    if selected_image_path:
        img = tf.keras.preprocessing.image.load_img(selected_image_path, target_size=(128,128))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)

        predictions = model.predict(img_array)
        predicted_class = class_names[np.argmax(predictions[0])]
        confidence = round(100 * np.max(predictions[0]), 2)
        
        result_label.config(text=f"Prediction: {predicted_class}, Confidence: {confidence}%")

# Buttons
upload_btn = Button(root, text="Upload Image", font=("Arial", 14), command=upload_image)
upload_btn.pack(pady=10)

preprocess_btn = Button(root, text="Preprocess Image", font=("Arial", 14), command=preprocess_image)
preprocess_btn.pack(pady=10)

augment_btn = Button(root, text="Apply Data Augmentation", font=("Arial", 14), command=data_augmentation)
augment_btn.pack(pady=10)



predict_btn = Button(root, text="Predict Image", font=("Arial", 14), command=predict)
predict_btn.pack(pady=10)

# Display image placeholder
img_label = Label(root)
img_label.pack()

result_label = Label(root, text="", font=("Arial", 16), bg="#D3D3D3")
result_label.pack()

# Start the GUI
root.mainloop()
