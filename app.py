import streamlit as st
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.IMAGENET1K_V1
model = resnet50(weights=weights)
model.eval()


# App title
st.title("PyTorch Image Classifier")

# Upload an image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess
    preprocess = weights.transforms()
    input_tensor = preprocess(img).unsqueeze(0)
    
    # Predict
    class_names = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    outputs = model(input_tensor)
    predicted_class = outputs.argmax(1).item()
    predicted_label = class_names[predicted_class]
    st.write(f"Predicted Class: **{predicted_label}**")
