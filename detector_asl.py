"""
detector_asl.py
===============
Detecta letras ASL en tiempo real usando la cámara web.
Usa MediaPipe para extraer landmarks y el modelo SVM para clasificar.

Ejecutar con venv_mp:
    venv_mp\Scripts\activate
    python detector_asl.py
"""

import cv2
import pickle
import pathlib
import numpy as np
import mediapipe as mp

# ============================================================
#  RUTAS
# ============================================================
ruta_modelos = pathlib.Path('modelos')
ruta_svm     = ruta_modelos / 'svm.pkl'
ruta_scaler  = ruta_modelos / 'scaler.pkl'
ruta_le      = ruta_modelos / 'label_encoder.pkl'
# ============================================================

# Cargar modelo, scaler y label encoder
print('Cargando modelo SVM...')
with open(ruta_svm,    'rb') as f: svm    = pickle.load(f)
with open(ruta_scaler, 'rb') as f: scaler = pickle.load(f)
with open(ruta_le,     'rb') as f: le     = pickle.load(f)
print('Modelo cargado correctamente.')

# Inicializar MediaPipe
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Abrir cámara
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Error: No se pudo abrir la cámara.')
    exit()

print('Cámara abierta. Presiona Q para salir.')

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Voltear horizontalmente (efecto espejo)
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # Convertir a RGB para MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(frame_rgb)

        letra      = '?'
        confianza  = 0.0

        if resultado.multi_hand_landmarks:
            hand_landmarks = resultado.multi_hand_landmarks[0]

            # Dibujar landmarks
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

            # Extraer vector de 63 landmarks
            vector = []
            for lm in hand_landmarks.landmark:
                vector.extend([lm.x, lm.y, lm.z])

            vector_np = np.array(vector).reshape(1, -1)
            vector_sc = scaler.transform(vector_np)

            # Predecir
            pred       = svm.predict(vector_sc)[0]
            proba      = svm.predict_proba(vector_sc)[0]
            confianza  = np.max(proba) * 100
            letra      = le.inverse_transform([pred])[0]

        # ── UI ──────────────────────────────────────────────
        # Fondo semitransparente para el texto
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (300, 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # Letra detectada (grande)
        cv2.putText(frame, letra,
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    3.5, (0, 255, 100), 6, cv2.LINE_AA)

        # Confianza
        color_conf = (0, 255, 0) if confianza >= 80 else (0, 165, 255)
        cv2.putText(frame, f'Confianza: {confianza:.1f}%',
                    (20, 125), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color_conf, 2, cv2.LINE_AA)

        # Instrucción
        cv2.putText(frame, 'Presiona Q para salir',
                    (w - 240, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow('Detector ASL — Lengua de Señas', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print('Cámara cerrada.')
