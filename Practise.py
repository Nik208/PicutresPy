import cv2
import numpy as np
import os
import time
from multiprocessing import Pool, cpu_count

Start = os.path.dirname(os.path.abspath(__file__))

Source = os.path.join(Start, "source_images")
output = os.path.join(Start, "final")
NewSize = (800, 600)  

def Createjpg(count):
    if not os.path.exists(Source):
        os.makedirs(Source)
    
    print(f"Генерация {count} тестовых изображений...")
    for i in range(count):

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)

        cv2.circle(img, (960, 540), 300, (0, 0, 255), -1)
        cv2.putText(img, f"IMG_{i}", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 10)
        
        cv2.imwrite(os.path.join(Source, f"img_{i}.jpg"), img)
    print("Тестовые изображения готовы.\n")

def ChangeIMG(filename):
    try:

        src_path = os.path.join(Source, filename)
        img = cv2.imread(src_path)
        if img is None:
            return False


        img_rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

        img_resized = cv2.resize(img_rotated, NewSize, interpolation=cv2.INTER_CUBIC)

        img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

        dest_path = os.path.join(output, f"out_{filename}")
        cv2.imwrite(dest_path, img_gray)
        return True
    except Exception as e:
        print(f"Ошибка при обработке {filename}: {e}")
        return False

def run_sequential(file_list):
    start_time = time.time()
    for filename in file_list:
        ChangeIMG(filename)
    end_time = time.time()
    return end_time - start_time

def run_parallel(file_list):
    start_time = time.time()
    with Pool(processes=cpu_count()) as pool:
        pool.map(ChangeIMG, file_list)
    end_time = time.time()
    return end_time - start_time

if __name__ == "__main__":
    if not os.path.exists(output):
        os.makedirs(output)

    Createjpg(5)
    
    files = [f for f in os.listdir(Source) if f.lower().endswith(('.jpg', '.jpeg'))]

    if not files:
        print("Нет файлов для обработки.")
        exit()

    print(f"Найдено файлов для обработки: {len(files)}")
    print("-" * 40)

    print("Запуск последовательной обработки...")
    seq_time = run_sequential(files)
    print(f"Последовательная обработка завершена за: {seq_time:.4f} сек.")
    print("-" * 40)

    for f in os.listdir(output):
        os.remove(os.path.join(output, f))

    print("Запуск параллельной обработки (multiprocessing)...")
    para_time = run_parallel(files)
    print(f"Параллельная обработка завершена за: {para_time:.4f} сек.")
    print("-" * 40)
    
    if para_time < seq_time:
        efficiency = (seq_time / para_time)
        print(f"Параллельный режим быстрее последовательного в {efficiency:.2f} раз(а).")
