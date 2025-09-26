import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tensorflow as tf
import numpy as np
from PIL import Image, ImageTk, ImageOps
import cv2
import os

class DigitRecognizer:
    def __init__(self, root):
        self.root = root
        self.root.title("Rozpoznawanie Odręcznie Pisanych Cyfr")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Ładowanie modelu
        self.model = None
        self.load_model()
        
        # Zmienne
        self.current_image = None
        self.processed_image = None
        
        # Tworzenie interfejsu
        self.create_widgets()
        
    def load_model(self):
        """Ładuje wytrenowany model"""
        try:
            if os.path.exists('digit_recognition_model.h5'):
                self.model = tf.keras.models.load_model('digit_recognition_model.h5')
                print("Model załadowany pomyślnie!")
            else:
                messagebox.showerror("Błąd", "Nie znaleziono pliku modelu. Uruchom najpierw train_model.py")
        except Exception as e:
            messagebox.showerror("Błąd", f"Błąd podczas ładowania modelu: {str(e)}")
    
    def create_widgets(self):
        """Tworzy elementy interfejsu użytkownika"""
        
        # Tytuł
        title_label = tk.Label(self.root, text="Rozpoznawanie Odręcznie Pisanych Cyfr", 
                              font=("Arial", 18, "bold"), bg='#f0f0f0', fg='#333')
        title_label.pack(pady=20)
        
        # Ramka dla przycisków
        button_frame = tk.Frame(self.root, bg='#f0f0f0')
        button_frame.pack(pady=10)
        
        # Przycisk wyboru pliku
        self.load_button = tk.Button(button_frame, text="Wybierz Obraz", 
                                    command=self.load_image, font=("Arial", 12),
                                    bg='#4CAF50', fg='white', padx=20, pady=10)
        self.load_button.pack(side=tk.LEFT, padx=10)
        
        # Przycisk rozpoznawania
        self.predict_button = tk.Button(button_frame, text="Rozpoznaj Cyfrę", 
                                       command=self.predict_digit, font=("Arial", 12),
                                       bg='#2196F3', fg='white', padx=20, pady=10,
                                       state=tk.DISABLED)
        self.predict_button.pack(side=tk.LEFT, padx=10)
        
        # Przycisk czyszczenia
        self.clear_button = tk.Button(button_frame, text="Wyczyść", 
                                     command=self.clear_results, font=("Arial", 12),
                                     bg='#f44336', fg='white', padx=20, pady=10)
        self.clear_button.pack(side=tk.LEFT, padx=10)
        
        # Ramka dla obrazów
        image_frame = tk.Frame(self.root, bg='#f0f0f0')
        image_frame.pack(pady=20, fill=tk.BOTH, expand=True)
        
        # Ramka dla oryginalnego obrazu
        original_frame = tk.LabelFrame(image_frame, text="Oryginalny Obraz", 
                                      font=("Arial", 12, "bold"), bg='#f0f0f0')
        original_frame.pack(side=tk.LEFT, padx=20, fill=tk.BOTH, expand=True)
        
        self.original_label = tk.Label(original_frame, text="Brak obrazu", 
                                      bg='white', width=30, height=15)
        self.original_label.pack(padx=10, pady=10)
        
        # Ramka dla przetworzonego obrazu
        processed_frame = tk.LabelFrame(image_frame, text="Przetworzony Obraz (28x28)", 
                                       font=("Arial", 12, "bold"), bg='#f0f0f0')
        processed_frame.pack(side=tk.RIGHT, padx=20, fill=tk.BOTH, expand=True)
        
        self.processed_label = tk.Label(processed_frame, text="Brak obrazu", 
                                       bg='white', width=30, height=15)
        self.processed_label.pack(padx=10, pady=10)
        
        # Ramka dla wyników
        result_frame = tk.LabelFrame(self.root, text="Wyniki Rozpoznawania", 
                                    font=("Arial", 12, "bold"), bg='#f0f0f0')
        result_frame.pack(pady=20, padx=20, fill=tk.X)
        
        # Etykieta z przewidywaną cyfrą
        self.result_label = tk.Label(result_frame, text="Przewidywana cyfra: -", 
                                    font=("Arial", 16, "bold"), bg='#f0f0f0', fg='#333')
        self.result_label.pack(pady=10)
        
        # Etykieta z pewnością
        self.confidence_label = tk.Label(result_frame, text="Pewność: -", 
                                        font=("Arial", 12), bg='#f0f0f0', fg='#666')
        self.confidence_label.pack(pady=5)
        
        # Ramka dla szczegółowych prawdopodobieństw
        prob_frame = tk.Frame(result_frame, bg='#f0f0f0')
        prob_frame.pack(pady=10)
        
        self.prob_labels = []
        for i in range(10):
            label = tk.Label(prob_frame, text=f"Cyfra {i}: 0.00%", 
                           font=("Arial", 10), bg='#f0f0f0')
            label.grid(row=i//5, column=i%5, padx=5, pady=2, sticky='w')
            self.prob_labels.append(label)
    
    def load_image(self):
        """Ładuje obraz z pliku"""
        file_path = filedialog.askopenfilename(
            title="Wybierz obraz z cyfrą",
            filetypes=[("Pliki obrazów", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif")]
        )
        
        if file_path:
            try:
                # Ładowanie obrazu
                self.current_image = Image.open(file_path)
                
                # Wyświetlanie oryginalnego obrazu
                self.display_original_image()
                
                # Przetwarzanie obrazu
                self.preprocess_image()
                
                # Aktywowanie przycisku rozpoznawania
                self.predict_button.config(state=tk.NORMAL)
                
            except Exception as e:
                messagebox.showerror("Błąd", f"Nie można załadować obrazu: {str(e)}")
    
    def display_original_image(self):
        """Wyświetla oryginalny obraz"""
        if self.current_image:
            # Skalowanie obrazu do wyświetlenia
            display_image = self.current_image.copy()
            display_image.thumbnail((250, 250), Image.Resampling.LANCZOS)
            
            # Konwersja do PhotoImage
            photo = ImageTk.PhotoImage(display_image)
            self.original_label.config(image=photo, text="")
            self.original_label.image = photo  # Zachowanie referencji
    
    def preprocess_image(self):
        """Przetwarza obraz do formatu wymaganego przez model"""
        if self.current_image:
            # Konwersja do skali szarości
            gray_image = self.current_image.convert('L')
            
            # Sprawdzenie czy obraz ma białe tło (średnia jasność > 127)
            img_array = np.array(gray_image)
            mean_brightness = np.mean(img_array)
            
            # Inwersja kolorów tylko jeśli obraz ma białe tło
            if mean_brightness > 127:
                gray_image = ImageOps.invert(gray_image)
            
            # Zmiana rozmiaru do 28x28
            resized_image = gray_image.resize((28, 28), Image.Resampling.LANCZOS)
            
            # Konwersja do numpy array
            self.processed_image = np.array(resized_image)
            
            # Normalizacja (0-255 -> 0-1)
            self.processed_image = self.processed_image.astype('float32') / 255.0
            
            # Wyświetlanie przetworzonego obrazu
            self.display_processed_image()
    
    def display_processed_image(self):
        """Wyświetla przetworzony obraz"""
        if self.processed_image is not None:
            # Konwersja z powrotem do 0-255 dla wyświetlenia
            display_array = (self.processed_image * 255).astype(np.uint8)
            
            # Tworzenie obrazu PIL
            pil_image = Image.fromarray(display_array, mode='L')
            
            # Powiększenie do lepszej widoczności
            pil_image = pil_image.resize((200, 200), Image.Resampling.NEAREST)
            
            # Konwersja do PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            self.processed_label.config(image=photo, text="")
            self.processed_label.image = photo  # Zachowanie referencji
    
    def predict_digit(self):
        """Rozpoznaje cyfrę na obrazie"""
        if self.model is None:
            messagebox.showerror("Błąd", "Model nie został załadowany!")
            return
        
        if self.processed_image is None:
            messagebox.showerror("Błąd", "Brak przetworzonego obrazu!")
            return
        
        try:
            # Przygotowanie danych do predykcji
            input_data = self.processed_image.reshape(1, 784)  # Spłaszczenie do 784 pikseli
            
            # Predykcja
            predictions = self.model.predict(input_data, verbose=0)
            
            # Wyniki
            predicted_digit = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            # Aktualizacja interfejsu
            self.result_label.config(text=f"Przewidywana cyfra: {predicted_digit}")
            self.confidence_label.config(text=f"Pewność: {confidence:.2f}%")
            
            # Aktualizacja prawdopodobieństw dla wszystkich cyfr
            for i, prob in enumerate(predictions[0]):
                self.prob_labels[i].config(text=f"Cyfra {i}: {prob*100:.2f}%")
                
                # Podświetlenie najwyższego prawdopodobieństwa
                if i == predicted_digit:
                    self.prob_labels[i].config(fg='red', font=("Arial", 10, "bold"))
                else:
                    self.prob_labels[i].config(fg='black', font=("Arial", 10, "normal"))
            
        except Exception as e:
            messagebox.showerror("Błąd", f"Błąd podczas rozpoznawania: {str(e)}")
    
    def clear_results(self):
        """Czyści wszystkie wyniki i obrazy"""
        self.current_image = None
        self.processed_image = None
        
        # Czyszczenie obrazów
        self.original_label.config(image="", text="Brak obrazu")
        self.processed_label.config(image="", text="Brak obrazu")
        
        # Czyszczenie wyników
        self.result_label.config(text="Przewidywana cyfra: -")
        self.confidence_label.config(text="Pewność: -")
        
        # Czyszczenie prawdopodobieństw
        for i, label in enumerate(self.prob_labels):
            label.config(text=f"Cyfra {i}: 0.00%", fg='black', font=("Arial", 10, "normal"))
        
        # Dezaktywowanie przycisku rozpoznawania
        self.predict_button.config(state=tk.DISABLED)

def main():
    root = tk.Tk()
    app = DigitRecognizer(root)
    root.mainloop()

if __name__ == "__main__":
    main()
