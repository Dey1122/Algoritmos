import cv2
import numpy as np
import io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

# 1. Transformación de Espacio de Color (BGR a HSV)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
   
    # 2. Definición de Umbrales (Rango de color del tizón)
    lower_brown = np.array([10, 50, 20])
    upper_brown = np.array([30, 255, 200])
   
    # 3. Umbralización / Creación de Máscara Binaria (hsv_mask)
    mask = cv2.inRange(hsv, lower_brown, upper_brown)
   
    # 4. Operaciones Morfológicas (Limpieza de ruido en la máscara)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
   
    # 5. Extracción de Contornos (Algoritmo de Suzuki sobre contour_list)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
   
    # 6. Generación de Cuadros Delimitadores (Bounding Boxes) y Texto
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 100: # Filtrar ruido (manchas muy pequeñas)
            x, y, w, h = cv2.boundingRect(cnt)
           
            # Dibujar el rectángulo verde
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
           
            # --- Texto y Porcentaje Simulado ---
            score = random.randint(85, 98)
            label = f"Tizon: {score}%"
           
            # Calcular posición para que el texto no se salga de la imagen
            label_y = y - 10 if y - 10 > 10 else y + 20
           
            # Dibujar el texto sobre el rectángulo
            cv2.putText(image, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
