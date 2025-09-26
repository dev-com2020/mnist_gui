import tensorflow as tf
import numpy as np
from tensorflow import keras
import os

# Hiperparametry
EPOCHS = 10
BATCH_SIZE = 256
VERBOSE = 1
NB_CLASSES = 10
N_HIDDEN = 128
VALIDATION_SPLIT = 0.2
RESHAPED = 784

def create_and_train_model():
    """Tworzy, trenuje i zapisuje model do rozpoznawania cyfr"""
    
    print("Ładowanie danych MNIST...")
    # Ładowanie danych MNIST
    mnist = keras.datasets.mnist
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    print("Normalizacja danych...")
    # Normalizacja danych
    X_train = X_train.reshape(60000, RESHAPED).astype('float32')
    X_test = X_test.reshape(10000, RESHAPED).astype('float32')
    X_train /= 255
    X_test /= 255
    
    # Konwersja etykiet do kategorii
    y_train = tf.keras.utils.to_categorical(y_train, NB_CLASSES)
    y_test = tf.keras.utils.to_categorical(y_test, NB_CLASSES)
    
    print("Budowanie modelu...")
    # Budowa modelu
    model = tf.keras.models.Sequential([
        keras.layers.Dense(N_HIDDEN, input_shape=(RESHAPED,), activation='relu'),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.1),
        keras.layers.Dense(NB_CLASSES, activation='softmax')
    ])
    
    # Kompilacja modelu
    model.compile(optimizer='Adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Trenowanie modelu...")
    # Trenowanie modelu
    model.fit(X_train, y_train,
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              verbose=VERBOSE,
              validation_split=VALIDATION_SPLIT)
    
    # Ewaluacja modelu
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f'Dokładność na zbiorze testowym: {test_acc:.4f}')
    
    # Zapisanie modelu
    model_path = 'digit_recognition_model.h5'
    model.save(model_path)
    print(f"Model zapisany jako: {model_path}")
    
    return model

if __name__ == "__main__":
    # Sprawdzenie czy model już istnieje
    if os.path.exists('digit_recognition_model.h5'):
        print("Model już istnieje. Ładowanie istniejącego modelu...")
        model = keras.models.load_model('digit_recognition_model.h5')
    else:
        print("Tworzenie nowego modelu...")
        model = create_and_train_model()
    
    print("Model gotowy do użycia!")
