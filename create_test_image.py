import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def create_test_digit_images():
    """Tworzy przykładowe obrazy cyfr do testowania"""
    
    # Tworzenie katalogu na obrazy testowe
    test_dir = "test_images"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    # Tworzenie obrazów dla cyfr 0-9
    for digit in range(10):
        # Tworzenie białego obrazu 100x100
        img = Image.new('RGB', (100, 100), color='white')
        draw = ImageDraw.Draw(img)
        
        # Próba użycia większej czcionki
        try:
            # Próba załadowania systemowej czcionki
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 60)
        except:
            try:
                # Alternatywna czcionka
                font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 60)
            except:
                # Domyślna czcionka
                font = ImageFont.load_default()
        
        # Rysowanie cyfry na środku obrazu
        text = str(digit)
        
        # Obliczanie pozycji do wyśrodkowania tekstu
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (100 - text_width) // 2
        y = (100 - text_height) // 2
        
        # Rysowanie czarnej cyfry
        draw.text((x, y), text, fill='black', font=font)
        
        # Zapisywanie obrazu
        filename = f"{test_dir}/digit_{digit}.png"
        img.save(filename)
        print(f"Utworzono: {filename}")
    
    print(f"\nUtworzono {10} obrazów testowych w katalogu '{test_dir}'")

if __name__ == "__main__":
    create_test_digit_images()
