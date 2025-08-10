# Instalar pacotes necessários
# !pip install tensorflow keras opencv-python scikit-learn numpy matplotlib

# Importar bibliotecas
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

base_model = VGG16(weights='imagenet', include_top=False)
model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_pool').output)

def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    features = model.predict(preprocessed_img)
    flattened_features = features.flatten()
    normalized_features = flattened_features / np.linalg.norm(flattened_features)
    return normalized_features

# No Colab, você pode fazer upload das imagens para uma pasta
from google.colab import files
uploaded = files.upload()

# Ou montar o Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Supondo que suas imagens estão em uma pasta chamada 'images'
image_dir = '/content/images'
image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]

# Extrair características para todas as imagens
features_list = []
for img_path in image_paths:
    features = extract_features(img_path, model)
    features_list.append(features)

# Converter para array numpy
features_array = np.array(features_list)

# Treinar modelo KNN para encontrar vizinhos mais próximos
knn = NearestNeighbors(n_neighbors=5, metric='cosine')
knn.fit(features_array)

def recommend_similar_images(query_img_path, knn_model, image_paths, n_recommendations=5):
    # Extrair características da imagem de consulta
    query_features = extract_features(query_img_path, model)
    
    # Encontrar imagens mais similares
    distances, indices = knn_model.kneighbors([query_features], n_neighbors=n_recommendations+1)
    
    # Exibir resultados
    plt.figure(figsize=(15, 10))
    
    # Exibir imagem de consulta
    plt.subplot(1, n_recommendations+1, 1)
    query_img = cv2.imread(query_img_path)
    query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
    plt.imshow(query_img)
    plt.title("Query Image")
    plt.axis('off')
    
    # Exibir imagens recomendadas
    for i in range(1, n_recommendations+1):
        plt.subplot(1, n_recommendations+1, i+1)
        recommended_img = cv2.imread(image_paths[indices[0][i]])
        recommended_img = cv2.cvtColor(recommended_img, cv2.COLOR_BGR2RGB)
        plt.imshow(recommended_img)
        plt.title(f"Similar {i}\nDist: {distances[0][i]:.2f}")
        plt.axis('off')
    
    plt.show()

    query_image_path = image_paths[0]  # Primeira imagem como exemplo

# Obter recomendações
recommend_similar_images(query_image_path, knn, image_paths)