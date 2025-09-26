#!/usr/bin/env python3
"""
Skrypt demonstracyjny pokazujący działanie modelu rozpoznawania cyfr
bez interfejsu graficznego.
"""

import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import os
import glob

def load_model():
    """Ładuje wytrenowany model"""
    if not os.path.exists('digit_recognition_model.h5'):
        print("❌ Brak modelu! Uruchom najpierw: python3 train_model.py")
        return None
    
    try:
        model = tf.keras.models.load_model('digit_recognition_model.h5')
        print("✅ Model załadowany pomyślnie!")
        return model
    except Exception as e:
        print(f"❌ Błąd podczas ładowania modelu: {e}")
        return None

def preprocess_image(image_path):
    """Przetwarza obraz do formatu wymaganego przez model"""
    try:
        # Ładowanie obrazu
        image = Image.open(image_path)
        
        # Konwersja do skali szarości
        gray_image = image.convert('L')
        
        # Sprawdzenie jasności tła
        img_array = np.array(gray_image)
        mean_brightness = np.mean(img_array)
        
        # Inwersja kolorów jeśli potrzeba
        if mean_brightness > 127:
            gray_image = ImageOps.invert(gray_image)
        
        # Zmiana rozmiaru do 28x28
        resized_image = gray_image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Konwersja do numpy array i normalizacja
        processed_image = np.array(resized_image).astype('float32') / 255.0
        
        return processed_image.reshape(1, 784)
    
    except Exception as e:
        print(f"❌ Błąd podczas przetwarzania obrazu {image_path}: {e}")
        return None

def predict_digit(model, image_data):
    """Przewiduje cyfrę na podstawie danych obrazu"""
    try:
        predictions = model.predict(image_data, verbose=0)
        predicted_digit = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100
        
        return predicted_digit, confidence, predictions[0]
    
    except Exception as e:
        print(f"❌ Błąd podczas predykcji: {e}")
        return None, None, None

def demo_single_image(model, image_path, expected_digit=None):
    """Demonstracja rozpoznawania pojedynczego obrazu"""
    print(f"\n📸 Analizuję obraz: {image_path}")
    
    # Przetwarzanie obrazu
    image_data = preprocess_image(image_path)
    if image_data is None:
        return False
    
    # Predykcja
    predicted_digit, confidence, probabilities = predict_digit(model, image_data)
    if predicted_digit is None:
        return False
    
    # Wyświetlanie wyników
    print(f"🔢 Przewidywana cyfra: {predicted_digit}")
    print(f"📊 Pewność: {confidence:.2f}%")
    
    if expected_digit is not None:
        if predicted_digit == expected_digit:
            print("✅ POPRAWNA PREDYKCJA!")
        else:
            print(f"❌ BŁĘDNA PREDYKCJA (oczekiwano: {expected_digit})")
    
    # Top 3 prawdopodobieństwa
    top_indices = np.argsort(probabilities)[::-1][:3]
    print("🏆 Top 3 prawdopodobieństwa:")
    for i, idx in enumerate(top_indices, 1):
        print(f"   {i}. Cyfra {idx}: {probabilities[idx]*100:.2f}%")
    
    return predicted_digit == expected_digit if expected_digit is not None else True

def demo_all_test_images(model):
    """Demonstracja na wszystkich obrazach testowych"""
    test_dirs = ["mnist_style_images", "handwritten_style_images", "test_images"]
    
    total_correct = 0
    total_tested = 0
    
    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            continue
        
        print(f"\n{'='*60}")
        print(f"📁 TESTOWANIE KATALOGU: {test_dir.upper()}")
        print(f"{'='*60}")
        
        correct_in_dir = 0
        tested_in_dir = 0
        
        for digit in range(10):
            image_path = f"{test_dir}/digit_{digit}.png"
            if os.path.exists(image_path):
                if demo_single_image(model, image_path, digit):
                    correct_in_dir += 1
                    total_correct += 1
                tested_in_dir += 1
                total_tested += 1
        
        if tested_in_dir > 0:
            accuracy = (correct_in_dir / tested_in_dir) * 100
            print(f"\n📈 Wyniki dla {test_dir}:")
            print(f"   Poprawne: {correct_in_dir}/{tested_in_dir}")
            print(f"   Dokładność: {accuracy:.1f}%")
    
    if total_tested > 0:
        overall_accuracy = (total_correct / total_tested) * 100
        print(f"\n{'='*60}")
        print(f"📊 PODSUMOWANIE OGÓLNE")
        print(f"{'='*60}")
        print(f"Poprawne predykcje: {total_correct}/{total_tested}")
        print(f"Ogólna dokładność: {overall_accuracy:.1f}%")

def interactive_demo(model):
    """Interaktywna demonstracja"""
    print(f"\n{'='*60}")
    print("🎮 TRYB INTERAKTYWNY")
    print(f"{'='*60}")
    print("Podaj ścieżkę do obrazu z cyfrą (lub 'quit' aby zakończyć):")
    
    while True:
        try:
            image_path = input("\n📁 Ścieżka do obrazu: ").strip()
            
            if image_path.lower() in ['quit', 'exit', 'q']:
                print("👋 Do widzenia!")
                break
            
            if not os.path.exists(image_path):
                print("❌ Plik nie istnieje!")
                continue
            
            demo_single_image(model, image_path)
            
        except KeyboardInterrupt:
            print("\n👋 Do widzenia!")
            break
        except Exception as e:
            print(f"❌ Błąd: {e}")

def main():
    """Główna funkcja demonstracyjna"""
    print("🔢 DEMONSTRACJA ROZPOZNAWANIA CYFR")
    print("=" * 60)
    
    # Ładowanie modelu
    model = load_model()
    if model is None:
        return 1
    
    # Menu wyboru
    while True:
        print(f"\n{'='*40}")
        print("WYBIERZ OPCJĘ:")
        print("1. Test wszystkich obrazów przykładowych")
        print("2. Test pojedynczego obrazu (tryb interaktywny)")
        print("3. Zakończ")
        print("=" * 40)
        
        try:
            choice = input("Twój wybór (1-3): ").strip()
            
            if choice == '1':
                demo_all_test_images(model)
            elif choice == '2':
                interactive_demo(model)
            elif choice == '3':
                print("👋 Do widzenia!")
                break
            else:
                print("❌ Nieprawidłowy wybór!")
                
        except KeyboardInterrupt:
            print("\n👋 Do widzenia!")
            break
        except Exception as e:
            print(f"❌ Błąd: {e}")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
