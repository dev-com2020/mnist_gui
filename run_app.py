#!/usr/bin/env python3
"""
Skrypt uruchamiający aplikację do rozpoznawania cyfr.
Automatycznie sprawdza wymagania i uruchamia aplikację.
"""

import os
import sys
import subprocess
import importlib.util

def check_module(module_name, package_name=None):
    """Sprawdza czy moduł jest zainstalowany"""
    if package_name is None:
        package_name = module_name
    
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        print(f"❌ Brak modułu {module_name}")
        print(f"   Zainstaluj: pip3 install {package_name}")
        return False
    else:
        print(f"✅ Moduł {module_name} dostępny")
        return True

def check_requirements():
    """Sprawdza wszystkie wymagania"""
    print("🔍 Sprawdzanie wymagań...\n")
    
    all_ok = True
    
    # Sprawdzenie modułów Python
    modules = [
        ("tensorflow", "tensorflow"),
        ("PIL", "pillow"),
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("tkinter", None)  # tkinter jest wbudowany, ale może wymagać python3-tk
    ]
    
    for module, package in modules:
        if not check_module(module, package):
            all_ok = False
    
    # Sprawdzenie czy model istnieje
    if os.path.exists('digit_recognition_model.h5'):
        print("✅ Model sieci neuronowej dostępny")
    else:
        print("❌ Brak modelu sieci neuronowej")
        print("   Uruchom: python3 train_model.py")
        all_ok = False
    
    return all_ok

def train_model_if_needed():
    """Trenuje model jeśli nie istnieje"""
    if not os.path.exists('digit_recognition_model.h5'):
        print("\n🤖 Trenowanie modelu sieci neuronowej...")
        print("To może potrwać kilka minut...\n")
        
        try:
            result = subprocess.run([sys.executable, 'train_model.py'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ Model wytrenowany pomyślnie!")
                return True
            else:
                print("❌ Błąd podczas trenowania modelu:")
                print(result.stderr)
                return False
        except Exception as e:
            print(f"❌ Błąd podczas trenowania modelu: {e}")
            return False
    return True

def run_application():
    """Uruchamia główną aplikację"""
    print("\n🚀 Uruchamianie aplikacji...\n")
    
    try:
        # Sprawdzenie czy można zaimportować tkinter
        import tkinter
        
        # Uruchomienie aplikacji
        subprocess.run([sys.executable, 'digit_recognizer.py'])
        
    except ImportError:
        print("❌ Błąd: Tkinter nie jest dostępny")
        print("   Ubuntu/Debian: sudo apt-get install python3-tk")
        print("   Fedora/CentOS: sudo dnf install tkinter")
        print("   Arch Linux: sudo pacman -S tk")
        return False
    except Exception as e:
        print(f"❌ Błąd podczas uruchamiania aplikacji: {e}")
        return False
    
    return True

def main():
    """Główna funkcja"""
    print("=" * 60)
    print("🔢 APLIKACJA DO ROZPOZNAWANIA CYFR")
    print("=" * 60)
    
    # Sprawdzenie wymagań
    if not check_requirements():
        print("\n❌ Nie wszystkie wymagania są spełnione!")
        print("Zainstaluj brakujące komponenty i uruchom ponownie.")
        return 1
    
    # Trenowanie modelu jeśli potrzeba
    if not train_model_if_needed():
        print("\n❌ Nie udało się przygotować modelu!")
        return 1
    
    # Uruchomienie aplikacji
    if not run_application():
        print("\n❌ Nie udało się uruchomić aplikacji!")
        return 1
    
    print("\n✅ Aplikacja zakończona pomyślnie!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
