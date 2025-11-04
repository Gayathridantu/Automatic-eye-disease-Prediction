import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image as PILImage, ImageTk
from tkinter import *
import numpy as np
import tensorflow as tf
import sys
import io
import os
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt
global text

#Tikinter creation
root = tk.Tk()
root.title("Automatic Eye Disease Prediction")
root.geometry("1300x1200")
root.config(bg='turquoise')

font1 = ('times', 12, 'bold')
text=Text(root,height=30,width=80)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=100)
text.config(font=font1)


#global variables
IMAGE_SIZE = 128
BATCH_SIZE = 64
CHANNELS = 3
EPOCHS = 10
global model
#dataset uploading

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    r"C:\Users\gayat\OneDrive\Desktop\Project\train\New folder",
    shuffle=True,
    image_size = (IMAGE_SIZE,IMAGE_SIZE),
    batch_size = BATCH_SIZE
)

class_names = dataset.class_names
class_names
len(dataset)

#spliting of data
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
len(train_ds)
len(val_ds)
len(test_ds)


trains_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)

#preprocessing 

def preprocess():
    global text
    global model
    resize_and_rescale = tf.keras.Sequential([
    tf.keras.layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),  # Use tf.keras.layers.Resizing directly
    tf.keras.layers.Rescaling(1.0/255)])

    data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),  # Use tf.keras.layers directly
    #tf.keras.layers.RandomRotation(0.2)
    ])
    input_shape = (None,BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
    n_classes = len(class_names)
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
        #layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(n_classes, activation ='softmax'),

    ])
    model.build(input_shape=(None, IMAGE_SIZE, IMAGE_SIZE, CHANNELS))
    model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
    )
    text.delete('1.0', END)
    text.insert("end", "Preprocessing of image done successsfully")
    text.insert("end", "\n")
    # Redirect stdout to capture model summary
    if model is None:
        text.insert(tk.END, "Error: Model is not initialized!\n")
        return
    buffer = io.StringIO()
    sys.stdout = buffer
    model.summary()
    sys.stdout = sys.__stdout__  # Reset stdout
    # Insert model summary into text widget
    text.insert(tk.END, buffer.getvalue())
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
    global acc
    global val_acc
    global loss 
    global val_loss
    acc=history.history['accuracy']
    val_acc= history.history['val_accuracy']
    val_loss = history.history['val_loss']
    loss = history.history['loss']
    
# graph 
    model.save("retinal_model.keras")
    model = tf.keras.models.load_model("retinal_model.keras")

def graph_metrics():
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

# model test:
def predict_model(model, img):
        img_array = tf.keras.preprocessing.image.img_to_array(images[i].numpy())
        img_array = tf.expand_dims(img_array, 0)

        predictions = model.predict(img_array)

        predicted_class = class_names[np.argmax(predictions[0])]
        confidence = round(100 * (np.max(predictions[0])), 2)
        return predicted_class, confidence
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


#prediction
def predict_image(image_path):
    """Predicts the class of an image given its file path."""
    img = PILImage.open(image_path).convert("RGB")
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
    """Handles image upload and displays prediction results."""
    file_path = filedialog.askopenfilename()
    if not file_path:
        return
    
    img = PILImage.open(file_path)
    img = img.resize((300, 300))  # Resize for display
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk  # Keep reference
    
    predicted_class, confidence = predict_image(file_path)
    result_label.config(text=f"Prediction: {predicted_class}\nConfidence: {confidence}%")
# Initialize Tkinter window


# UI Elements
image_label = Label(root)
image_label.pack()
font1 = ('times', 13, 'bold')

    

font = ('times', 16, 'bold')
title = Label(root, text='Automatic Eye Disease Prediction')
title.config(bg='dark goldenrod', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)



  

pathlabel = Label(root)
pathlabel.config(bg='DarkOrange1', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=700,y=150)

filterButton = Button(root, text="Preprocessing",command=preprocess)
filterButton.place(x=700,y=200)
filterButton.config(font=font1) 


leftsvmButton = Button(root, text="Graph",command=graph_metrics)
leftsvmButton.place(x=700,y=300)
leftsvmButton.config(font=font1)

upload_button = Button(root, text="Upload Image", command=upload_image)
upload_button.pack()
upload_button.place(x=700,y=350)
upload_button.config(font=font1)

result_label = Label(root, text="Prediction: None\nConfidence: None", font=("Arial", 12))
result_label.pack()

font1 = ('times', 12, 'bold')
text=Text(root,height=30,width=80)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=100)
text.config(font=font1)


root.config(bg='turquoise')
root.mainloop()
# UI Elements
"""image_label = Label(root)
image_label.pack()

upload_button = Button(root, text="Upload Image")
upload_button.pack()

result_label = Label(root, text="Prediction: None\nConfidence: None", font=("Arial", 12))
result_label.pack()

# Run the Tkinter event loop
root.mainloop()"""