import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os

def create_mnist_style_images():
    """Tworzy obrazy cyfr w stylu bardziej podobnym do MNIST"""
    
    # Tworzenie katalogu na obrazy testowe
    test_dir = "mnist_style_images"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    # Tworzenie obrazów dla cyfr 0-9
    for digit in range(10):
        # Tworzenie czarnego obrazu 28x28 (jak w MNIST)
        img = Image.new('L', (28, 28), color=0)  # Czarne tło
        draw = ImageDraw.Draw(img)
        
        # Rysowanie białej cyfry na czarnym tle
        text = str(digit)
        
        # Używanie mniejszej czcionki i prostszego stylu
        try:
            # Próba użycia systemowej czcionki
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        except:
            # Domyślna czcionka
            font = ImageFont.load_default()
        
        # Obliczanie pozycji do wyśrodkowania tekstu
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (28 - text_width) // 2
        y = (28 - text_height) // 2
        
        # Rysowanie białej cyfry (255) na czarnym tle (0)
        draw.text((x, y), text, fill=255, font=font)
        
        # Lekkie rozmycie dla bardziej naturalnego wyglądu
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Zapisywanie obrazu
        filename = f"{test_dir}/digit_{digit}.png"
        img.save(filename)
        print(f"Utworzono: {filename}")
    
    print(f"\nUtworzono {10} obrazów testowych w stylu MNIST w katalogu '{test_dir}'")

def create_handwritten_style_images():
    """Tworzy obrazy cyfr w stylu odręcznego pisma"""
    
    test_dir = "handwritten_style_images"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    # Definicje prostych kształtów cyfr jako punkty
    digit_shapes = {
        0: [(10, 8), (18, 8), (20, 12), (20, 16), (18, 20), (10, 20), (8, 16), (8, 12)],
        1: [(14, 8), (14, 20), (12, 10)],
        2: [(8, 10), (10, 8), (18, 8), (20, 10), (20, 12), (8, 20), (20, 20)],
        3: [(8, 8), (18, 8), (20, 10), (16, 14), (20, 18), (18, 20), (8, 20)],
        4: [(8, 8), (8, 14), (20, 14), (16, 8), (16, 20)],
        5: [(20, 8), (8, 8), (8, 14), (18, 14), (20, 16), (20, 18), (18, 20), (8, 20)],
        6: [(18, 8), (10, 8), (8, 10), (8, 18), (10, 20), (18, 20), (20, 18), (20, 16), (18, 14), (10, 14)],
        7: [(8, 8), (20, 8), (12, 20)],
        8: [(10, 8), (18, 8), (20, 10), (20, 12), (18, 14), (10, 14), (8, 12), (8, 10), (10, 8), (18, 14), (20, 16), (20, 18), (18, 20), (10, 20), (8, 18), (8, 16)],
        9: [(18, 20), (10, 20), (8, 18), (8, 16), (10, 14), (18, 14), (20, 16), (20, 10), (18, 8), (10, 8)]
    }
    
    for digit in range(10):
        # Tworzenie czarnego obrazu 28x28
        img = Image.new('L', (28, 28), color=0)
        draw = ImageDraw.Draw(img)
        
        # Rysowanie cyfry na podstawie zdefiniowanych punktów
        if digit in digit_shapes:
            points = digit_shapes[digit]
            
            # Rysowanie linii między punktami
            for i in range(len(points) - 1):
                draw.line([points[i], points[i + 1]], fill=255, width=2)
            
            # Dla niektórych cyfr dodatkowe linie
            if digit == 8:  # Dodatkowa linia dla 8
                draw.line([(10, 8), (10, 14)], fill=255, width=2)
                draw.line([(18, 8), (18, 14)], fill=255, width=2)
                draw.line([(10, 14), (10, 20)], fill=255, width=2)
                draw.line([(18, 14), (18, 20)], fill=255, width=2)
        
        # Lekkie rozmycie
        img = img.filter(ImageFilter.GaussianBlur(radius=0.3))
        
        # Zapisywanie obrazu
        filename = f"{test_dir}/digit_{digit}.png"
        img.save(filename)
        print(f"Utworzono: {filename}")
    
    print(f"\nUtworzono {10} obrazów w stylu odręcznym w katalogu '{test_dir}'")

if __name__ == "__main__":
    create_mnist_style_images()
    create_handwritten_style_images()
