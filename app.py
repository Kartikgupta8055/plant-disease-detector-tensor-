import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# --- 1. Set Page Configuration ---
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# --- 2. Load The Model ---
# Use st.cache_resource to load the model only once
@st.cache_resource
def load_my_model():
    """Loads and returns the trained Keras model."""
    try:
        model = tf.keras.models.load_model('plant_disease_prediction_model.h5')
        print("Model loaded successfully") # For debugging
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_my_model()

# --- 3. Define Class Names ---
# !!! IMPORTANT !!!
# Update this list to match the classes your model predicts, in the correct order.
# !!! 2. UPDATE THIS: Must match your model's classes, in the correct order.
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]
# CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# --- 4. Preprocessing Function ---
def preprocess_image(image_file):
    """
    Preprocesses the uploaded image to match the model's input requirements.
    """
    # !!! IMPORTANT !!!
    # Update (224, 224) to the image size your model expects.
    img_size = (224, 224) 
    
    try:
        # Open the image file
        img = Image.open(image_file).convert('RGB')
        
        # Resize to the target size
        # Use ImageOps.fit to resize and crop (if needed) to the exact size
        img = ImageOps.fit(img, img_size, Image.Resampling.LANCZOS)
        
        # Convert to NumPy array
        img_array = np.array(img)
        
        # Normalize the image (if your model expects this)
        # Common normalization is scaling to [0, 1]
        img_array = img_array / 255.0
        
        # Add a batch dimension (e.g., (224, 224, 3) -> (1, 224, 224, 3))
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None

# --- 5. Build the Streamlit UI ---

st.title("🌿 Plant Disease Detector")
st.write("Upload an image of a plant leaf to detect its disease.")
st.write("---")

# File uploader
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    
    # Add a "Predict" button
    if st.button('Predict Disease'):
        if model is None:
            st.error("Model is not loaded. Please check the logs.")
        else:
            # Show a spinner while predicting
            with st.spinner('Analyzing the image...'):
                
                # Preprocess the image
                processed_image = preprocess_image(uploaded_file)
                
                if processed_image is not None:
                    try:
                        # Get model prediction
                        prediction = model.predict(processed_image)
                        
                        # Get the class with the highest probability
                        predicted_class_index = np.argmax(prediction[0])
                        predicted_class_name = CLASS_NAMES[predicted_class_index]
                        
                        # Get the confidence score
                        confidence = float(np.max(prediction[0])) * 100
                        
                        # Display the result
                        st.success(f"**Prediction:** {predicted_class_name}")
                        st.info(f"**Confidence:** {confidence:.2f}%")
                        
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

                        
