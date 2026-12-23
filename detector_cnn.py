"""
detector_cnn.py
===============
Detecta letras ASL en tiempo real usando la cámara web.
Usa la CNN entrenada directamente sobre imágenes RGB (sin MediaPipe).

Ejecutar con venv_cnn:
    venv_cnn\Scripts\activate
    python detector_cnn.py
"""

import cv2
import numpy as np
import pathlib
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf

# ============================================================
#  RUTAS
# ============================================================
ruta_modelo = pathlib.Path('modelos/cnn.keras')
IMG_SIZE    = 128
# ============================================================

# Clases (26 letras A-Z)
CLASES = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

# Cargar modelo
print('Cargando modelo CNN...')
modelo = tf.keras.models.load_model(str(ruta_modelo))
print('Modelo cargado correctamente.')

# Abrir cámara
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Error: No se pudo abrir la cámara.')
    exit()

print('Cámara abierta. Presiona Q para salir.')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Voltear horizontalmente
    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    # Definir región de interés (ROI) — cuadrado centrado
    lado    = min(h, w) - 40
    x_start = (w - lado) // 2
    y_start = (h - lado) // 2
    roi     = frame[y_start:y_start+lado, x_start:x_start+lado]

    # Preprocesar para la CNN
    img_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_input   = np.expand_dims(img_rgb, axis=0).astype('float32')

    # Predecir
    prediccion = modelo.predict(img_input, verbose=0)[0]
    idx        = np.argmax(prediccion)
    letra      = CLASES[idx]
    confianza  = prediccion[idx] * 100

    # ── Dibujar ROI ──────────────────────────────────────────
    color_rect = (0, 255, 0) if confianza >= 80 else (0, 165, 255)
    cv2.rectangle(frame,
                  (x_start, y_start),
                  (x_start + lado, y_start + lado),
                  color_rect, 2)
    cv2.putText(frame, 'Coloca tu mano aqui',
                (x_start, y_start - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_rect, 1)

    # ── UI — panel izquierdo ─────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, 140), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # Letra detectada
    cv2.putText(frame, letra,
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 3.8,
                (0, 255, 100), 7, cv2.LINE_AA)

    # Confianza
    color_conf = (0, 255, 0) if confianza >= 80 else (0, 165, 255)
    cv2.putText(frame, f'{confianza:.1f}%',
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                color_conf, 2, cv2.LINE_AA)

    # Modelo usado
    cv2.putText(frame, 'Modelo: CNN',
                (w - 160, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)

    # Instrucción
    cv2.putText(frame, 'Presiona Q para salir',
                (w - 240, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow('Detector ASL — CNN', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print('Cámara cerrada.')
