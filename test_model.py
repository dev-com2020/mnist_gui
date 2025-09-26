import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import os

def test_model_with_image(image_path):
    """Testuje model z konkretnym obrazem"""
    
    # Ładowanie modelu
    print("Ładowanie modelu...")
    model = tf.keras.models.load_model('digit_recognition_model.h5')
    
    # Ładowanie i przetwarzanie obrazu
    print(f"Ładowanie obrazu: {image_path}")
    image = Image.open(image_path)
    
    # Konwersja do skali szarości
    gray_image = image.convert('L')
    
    # Sprawdzenie czy obraz ma białe tło (średnia jasność > 127)
    img_array = np.array(gray_image)
    mean_brightness = np.mean(img_array)
    
    # Inwersja kolorów tylko jeśli obraz ma białe tło
    if mean_brightness > 127:
        gray_image = ImageOps.invert(gray_image)
    
    # Zmiana rozmiaru do 28x28
    resized_image = gray_image.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Konwersja do numpy array i normalizacja
    processed_image = np.array(resized_image).astype('float32') / 255.0
    
    # Przygotowanie danych do predykcji
    input_data = processed_image.reshape(1, 784)
    
    # Predykcja
    print("Wykonywanie predykcji...")
    predictions = model.predict(input_data, verbose=0)
    
    # Wyniki
    predicted_digit = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    
    print(f"Przewidywana cyfra: {predicted_digit}")
    print(f"Pewność: {confidence:.2f}%")
    print("\nPrawdopodobieństwa dla wszystkich cyfr:")
    for i, prob in enumerate(predictions[0]):
        print(f"Cyfra {i}: {prob*100:.2f}%")
    
    return predicted_digit, confidence

def test_all_images():
    """Testuje model ze wszystkimi obrazami testowymi"""
    test_dirs = ["mnist_style_images", "handwritten_style_images", "test_images"]
    
    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            print(f"Katalog {test_dir} nie istnieje!")
            continue
        
        print(f"\n=== TESTOWANIE MODELU - {test_dir.upper()} ===\n")
        
        correct_predictions = 0
        total_predictions = 0
        
        for i in range(10):
            image_path = f"{test_dir}/digit_{i}.png"
            if os.path.exists(image_path):
                print(f"\n--- Test obrazu cyfry {i} ---")
                predicted_digit, confidence = test_model_with_image(image_path)
                
                if predicted_digit == i:
                    print("✓ POPRAWNA PREDYKCJA")
                    correct_predictions += 1
                else:
                    print("✗ BŁĘDNA PREDYKCJA")
                
                total_predictions += 1
                print("-" * 40)
        
        if total_predictions > 0:
            accuracy = (correct_predictions / total_predictions) * 100
            print(f"\n=== PODSUMOWANIE {test_dir.upper()} ===")
            print(f"Poprawne predykcje: {correct_predictions}/{total_predictions}")
            print(f"Dokładność: {accuracy:.2f}%")
            print("=" * 50)

if __name__ == "__main__":
    test_all_images()
