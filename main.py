"""
main.py — ASL Recognition System v2
=====================================
Aplicación de escritorio con 3 modos de reconocimiento del alfabeto ASL.
Mejoras v2: pantalla completa, historial persistente (JSON) con barra
lateral y opción de eliminar, imágenes de referencia reales del dataset
en el modo Guía, y diseño visual mejorado.

Requiere: PyQt5, opencv-python, mediapipe==0.10.14, scikit-learn, numpy

Ejecutar con venv_app:
    venv_app\\Scripts\\activate
    python main.py
"""

import sys
import json
import pickle
import pathlib
import numpy as np
import cv2
import mediapipe as mp

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QLineEdit, QFrame,
    QScrollArea, QSizePolicy, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QPainter, QBrush, QColor, QFont

# ============================================================
#  CONFIGURACIÓN
# ============================================================
RUTA_MODELOS = pathlib.Path('modelos')
RUTA_DATA_TRAIN = pathlib.Path('data/train')
RUTA_HISTORIAL = pathlib.Path('historial.json')

HOLD_TIME_MS = 1500       # tiempo para confirmar letra si la barra se llena
HOLD_TIME_MAX_MS = 5000   # tiempo máximo: si se mantiene la pose, se agrega aunque la confianza fluctúe
CONF_UMBRAL_GUIA = 85.0
CAM_W, CAM_H = 30, 30  # intervalo timer ms

# Paleta de colores — más vivos y contrastados entre sí
C_PRIMARY = "#6C5CE7"        # morado vivo
C_PRIMARY_DARK = "#5849C4"
C_PRIMARY_LIGHT = "#EFEAFF"
C_GREEN = "#00B894"          # verde menta vivo
C_GREEN_LIGHT = "#D7F7EE"
C_GREEN_DARK = "#00855E"
C_ORANGE = "#FF9F43"         # naranja cálido
C_ORANGE_LIGHT = "#FFF1E0"
C_RED = "#E84141"
C_RED_LIGHT = "#FCE7E7"
C_BLUE = "#0984E3"           # azul para acentos secundarios
C_BLUE_LIGHT = "#E3F2FD"
C_YELLOW = "#FDCB6E"         # acento cálido para botones especiales
C_BG = "#F4F3FA"
C_CARD = "#FFFFFF"
C_TEXT = "#1B1A2E"
C_TEXT_SEC = "#5C5A72"
C_TEXT_TER = "#9694A8"
C_BORDER = "#E2E0EF"

C_DARK_BTN = "#2D2A4A"   # fondo oscuro para botones de volver al inicio
C_DARK_BTN_HOVER = "#3D3960"

ESTILO_BOTON_OSCURO = f"""
    QPushButton {{
        background-color: {C_DARK_BTN};
        color: #FFFFFF;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 13px;
    }}
    QPushButton:hover {{
        background-color: {C_DARK_BTN_HOVER};
    }}
"""

DESCRIPCIONES_LETRAS = {
    'A': 'Cierra el puño y coloca el pulgar a un costado.',
    'B': 'Extiende los cuatro dedos juntos y dobla el pulgar sobre la palma.',
    'C': 'Curva la mano completa formando la silueta de una C.',
    'D': 'Levanta el dedo índice; el pulgar toca las puntas de los demás dedos.',
    'E': 'Dobla todos los dedos hacia la palma, con el pulgar al frente.',
    'F': 'Une la punta del índice con el pulgar; los demás dedos extendidos.',
    'G': 'Apunta el índice y el pulgar hacia adelante, en forma de pistola.',
    'H': 'Extiende el índice y el medio juntos hacia un costado.',
    'I': 'Levanta únicamente el dedo meñique, los demás cerrados.',
    'J': 'Como la I, pero trazando una J en el aire con el meñique.',
    'K': 'Levanta índice y medio en V, con el pulgar entre ambos.',
    'L': 'Forma una L con el índice hacia arriba y el pulgar al costado.',
    'M': 'Dobla los tres primeros dedos sobre el pulgar.',
    'N': 'Dobla el índice y el medio sobre el pulgar.',
    'O': 'Curva todos los dedos para formar un círculo, como una O.',
    'P': 'Como la K, pero apuntando el índice hacia abajo.',
    'Q': 'Como la G, pero apuntando índice y pulgar hacia abajo.',
    'R': 'Cruza el índice sobre el dedo medio.',
    'S': 'Cierra el puño con el pulgar cruzado al frente.',
    'T': 'Coloca el pulgar entre el índice y el medio cerrados.',
    'U': 'Junta el índice y el medio extendidos hacia arriba.',
    'V': 'Separa el índice y el medio formando una V.',
    'W': 'Extiende índice, medio y anular separados.',
    'X': 'Dobla el índice como un gancho, los demás cerrados.',
    'Y': 'Extiende el pulgar y el meñique, dobla los demás.',
    'Z': 'Traza una Z en el aire con la punta del índice.',
}


# ============================================================
#  HISTORIAL PERSISTENTE
# ============================================================
class GestorHistorial:
    def __init__(self):
        self.items = self._cargar()

    def _cargar(self):
        if RUTA_HISTORIAL.exists():
            try:
                with open(RUTA_HISTORIAL, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _guardar(self):
        with open(RUTA_HISTORIAL, 'w', encoding='utf-8') as f:
            json.dump(self.items, f, ensure_ascii=False, indent=2)

    def agregar(self, palabra):
        """Agrega una palabra si no existe ya en el historial (sin distinguir mayúsculas).
        Retorna True si se agregó, False si ya existía."""
        palabra_norm = palabra.strip()
        existe = any(p.strip().upper() == palabra_norm.upper() for p in self.items)
        if existe:
            return False
        self.items.append(palabra_norm)
        self._guardar()
        return True

    def eliminar(self, indice):
        if 0 <= indice < len(self.items):
            self.items.pop(indice)
            self._guardar()

    def limpiar(self):
        self.items = []
        self._guardar()


# ============================================================
#  IMÁGENES DE REFERENCIA DESDE EL DATASET
# ============================================================
class BancoImagenesReferencia:
    """Busca la primera imagen disponible de cada letra en data/train/<letra>/"""
    def __init__(self):
        self.cache = {}

    def obtener(self, letra):
        if letra in self.cache:
            return self.cache[letra]

        carpeta = RUTA_DATA_TRAIN / letra
        pixmap = None
        if carpeta.exists():
            archivos = sorted([
                f for f in carpeta.iterdir()
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png')
            ])
            if archivos:
                img = cv2.imread(str(archivos[0]))
                if img is not None:
                    pixmap = cv_a_qpixmap(img)

        self.cache[letra] = pixmap
        return pixmap


# ============================================================
#  MODELO ASL
# ============================================================
class ModeloASL:
    def __init__(self):
        with open(RUTA_MODELOS / 'svm.pkl', 'rb') as f:
            self.svm = pickle.load(f)
        with open(RUTA_MODELOS / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        with open(RUTA_MODELOS / 'label_encoder.pkl', 'rb') as f:
            self.le = pickle.load(f)

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def procesar_frame(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resultado = self.hands.process(frame_rgb)

        letra = None
        confianza = 0.0

        if resultado.multi_hand_landmarks:
            hand_landmarks = resultado.multi_hand_landmarks[0]
            self.mp_drawing.draw_landmarks(
                frame_bgr, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(116, 74, 211), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

            vector = []
            for lm in hand_landmarks.landmark:
                vector.extend([lm.x, lm.y, lm.z])

            vector_np = np.array(vector).reshape(1, -1)
            vector_sc = self.scaler.transform(vector_np)

            pred = self.svm.predict(vector_sc)[0]
            proba = self.svm.predict_proba(vector_sc)[0]
            confianza = float(np.max(proba) * 100)
            letra = self.le.inverse_transform([pred])[0]

        return frame_bgr, letra, confianza

    def __del__(self):
        try:
            self.hands.close()
        except Exception:
            pass


def cv_a_qpixmap(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = np.ascontiguousarray(frame_rgb)
    h, w, ch = frame_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ============================================================
#  WIDGET: Barra de progreso custom
# ============================================================
class BarraProgreso(QWidget):
    def __init__(self, parent=None, altura=8):
        super().__init__(parent)
        self.valor = 0.0
        self.setFixedHeight(altura)
        self.setMinimumWidth(60)

    def set_valor(self, valor):
        self.valor = max(0.0, min(100.0, valor))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        painter.setBrush(QBrush(QColor(C_BORDER)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(rect, rect.height()//2, rect.height()//2)
        color = C_GREEN if self.valor >= 80 else C_ORANGE
        ancho_fill = int(rect.width() * (self.valor / 100))
        if ancho_fill > 0:
            painter.setBrush(QBrush(QColor(color)))
            painter.drawRoundedRect(0, 0, ancho_fill, rect.height(), rect.height()//2, rect.height()//2)


# ============================================================
#  WIDGET: Tarjeta de opción (home)
# ============================================================
class TarjetaOpcion(QFrame):
    def __init__(self, emoji, titulo, desc, color_bg, modo, on_click, parent=None):
        super().__init__(parent)
        self.modo = modo
        self.on_click = on_click
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {C_CARD};
                border: 1.5px solid {C_BORDER};
                border-radius: 16px;
            }}
            QFrame:hover {{
                border: 1.5px solid {C_PRIMARY};
                background-color: {C_PRIMARY_LIGHT};
            }}
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        icono = QLabel(emoji)
        icono.setStyleSheet(f"font-size: 28px; background-color: {color_bg}; "
                             f"border-radius: 14px; padding: 10px;")
        icono.setFixedSize(56, 56)
        icono.setAlignment(Qt.AlignCenter)

        textos = QVBoxLayout()
        textos.setSpacing(3)
        t = QLabel(titulo)
        t.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {C_TEXT}; border: none;")
        d = QLabel(desc)
        d.setStyleSheet(f"font-size: 12px; color: {C_TEXT_SEC}; border: none;")
        d.setWordWrap(True)
        textos.addWidget(t)
        textos.addWidget(d)

        flecha = QLabel("›")
        flecha.setStyleSheet(f"font-size: 24px; color: {C_TEXT_TER}; border: none;")

        layout.addWidget(icono)
        layout.addLayout(textos, 1)
        layout.addWidget(flecha)

    def mousePressEvent(self, event):
        self.on_click(self.modo)


# ============================================================
#  PANTALLA: HOME
# ============================================================
class PantallaHome(QWidget):
    def __init__(self, on_select):
        super().__init__()
        self.init_ui(on_select)

    def init_ui(self, on_select):
        layout_principal = QVBoxLayout()
        layout_principal.setContentsMargins(50, 36, 50, 36)
        layout_principal.setSpacing(28)

        # Header
        header = QHBoxLayout()
        logo = QLabel("🤟")
        logo.setStyleSheet(f"font-size: 36px; background: {C_PRIMARY}; "
                            f"border-radius: 14px; padding: 10px;")
        logo.setFixedSize(64, 64)
        logo.setAlignment(Qt.AlignCenter)

        titulos = QVBoxLayout()
        titulos.setSpacing(2)
        t1 = QLabel("ASL Recognition System")
        t1.setStyleSheet(f"font-size: 24px; font-weight: 700; color: {C_TEXT};")
        t2 = QLabel("Reconocimiento del lenguaje de señas americano")
        t2.setStyleSheet(f"font-size: 14px; color: {C_TEXT_SEC};")
        titulos.addWidget(t1)
        titulos.addWidget(t2)

        header.addWidget(logo)
        header.addLayout(titulos)
        header.addStretch()
        layout_principal.addLayout(header)

        linea = QFrame()
        linea.setFixedHeight(1)
        linea.setStyleSheet(f"background-color: {C_BORDER};")
        layout_principal.addWidget(linea)

        # Body
        body = QHBoxLayout()
        body.setSpacing(36)

        # Izquierda
        izquierda = QVBoxLayout()
        izquierda.setSpacing(14)
        espera_label = QLabel("✋  Esperando su elección...")
        espera_label.setStyleSheet(f"font-size: 15px; color: {C_TEXT_SEC}; font-style: italic;")
        izquierda.addWidget(espera_label)

        img_frame = QFrame()
        img_frame.setStyleSheet(f"background-color: {C_PRIMARY_LIGHT}; border-radius: 20px;")
        img_layout = QVBoxLayout(img_frame)
        img_emoji = QLabel("🤟")
        img_emoji.setStyleSheet("font-size: 120px; border: none;")
        img_emoji.setAlignment(Qt.AlignCenter)
        img_caption = QLabel("ASL — American Sign Language")
        img_caption.setStyleSheet(f"font-size: 13px; color: {C_PRIMARY}; font-weight: 600; border: none;")
        img_caption.setAlignment(Qt.AlignCenter)
        img_layout.addStretch()
        img_layout.addWidget(img_emoji)
        img_layout.addWidget(img_caption)
        img_layout.addStretch()
        izquierda.addWidget(img_frame, 1)

        body.addLayout(izquierda, 1)

        # Derecha
        derecha = QVBoxLayout()
        derecha.setSpacing(16)
        derecha.addStretch()

        opciones = [
            ("📷", "Foto", "Captura una seña y detecta la letra al instante", C_GREEN_LIGHT, "foto"),
            ("⌨️", "Deletreo", "Forma palabras o frases letra a letra en vivo", C_PRIMARY_LIGHT, "deletreo"),
            ("📖", "Guía", "Aprende a deletrear una palabra paso a paso", C_BLUE_LIGHT, "guia"),
            ("📜", "Historial", "Revisa y administra las palabras guardadas", C_ORANGE_LIGHT, "historial"),
        ]
        for emoji, titulo, desc, color_bg, modo in opciones:
            derecha.addWidget(TarjetaOpcion(emoji, titulo, desc, color_bg, modo, on_select))

        derecha.addStretch()
        body.addLayout(derecha, 1)

        layout_principal.addLayout(body, 1)
        self.setLayout(layout_principal)
        self.setStyleSheet(f"background-color: {C_BG};")


# ============================================================
#  PANTALLA: FOTO
# ============================================================
class PantallaFoto(QWidget):
    def __init__(self, modelo, on_back):
        super().__init__()
        self.modelo = modelo
        self.on_back = on_back
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.actualizar_frame)
        self.frame_actual = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(50, 30, 50, 30)
        layout.setSpacing(20)

        back_btn = QPushButton("←  Volver al inicio")
        back_btn.setStyleSheet(ESTILO_BOTON_OSCURO)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.clicked.connect(self.volver)
        layout.addWidget(back_btn, alignment=Qt.AlignLeft)

        contenido = QHBoxLayout()
        contenido.setSpacing(28)

        izq = QVBoxLayout()
        izq.setSpacing(14)
        self.video_label = QLabel()
        self.video_label.setMinimumSize(480, 380)
        self.video_label.setStyleSheet("background-color: #2D2A4A; border-radius: 16px;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        izq.addWidget(self.video_label, 1)

        self.btn_capturar = QPushButton("📷   Capturar seña")
        self.btn_capturar.setStyleSheet(f"""
            QPushButton {{ background-color: {C_PRIMARY}; color: white; border: none;
                border-radius: 10px; padding: 16px; font-size: 15px; font-weight: 600; }}
            QPushButton:hover {{ background-color: {C_PRIMARY_DARK}; }}
        """)
        self.btn_capturar.setCursor(Qt.PointingHandCursor)
        self.btn_capturar.clicked.connect(self.capturar)
        izq.addWidget(self.btn_capturar)
        contenido.addLayout(izq, 3)

        der = QVBoxLayout()
        result_frame = QFrame()
        result_frame.setStyleSheet(f"background-color: {C_CARD}; border: 1.5px solid {C_BORDER}; "
                                    f"border-radius: 16px;")
        result_layout = QVBoxLayout(result_frame)
        result_layout.setAlignment(Qt.AlignCenter)
        result_layout.setSpacing(10)

        self.label_foto_titulo = QLabel("")
        self.label_foto_titulo.setStyleSheet(f"font-size: 11px; color: {C_TEXT_TER}; font-weight: 600; "
                                              f"letter-spacing: 1px; border: none;")
        self.label_foto_titulo.setAlignment(Qt.AlignCenter)

        self.label_foto_capturada = QLabel()
        self.label_foto_capturada.setFixedSize(140, 105)
        self.label_foto_capturada.setStyleSheet(f"background-color: {C_BG}; border-radius: 10px; "
                                                  f"border: 2px solid {C_BORDER};")
        self.label_foto_capturada.setAlignment(Qt.AlignCenter)
        self.label_foto_capturada.setScaledContents(False)

        self.label_letra = QLabel("?")
        self.label_letra.setStyleSheet(f"font-size: 110px; font-weight: 700; color: {C_PRIMARY}; border: none;")
        self.label_letra.setAlignment(Qt.AlignCenter)

        self.label_conf = QLabel("Esperando captura...")
        self.label_conf.setStyleSheet(f"font-size: 15px; color: {C_TEXT_SEC}; border: none;")
        self.label_conf.setAlignment(Qt.AlignCenter)

        barra_wrap = QHBoxLayout()
        barra_wrap.setContentsMargins(40, 0, 40, 0)
        self.barra_conf = BarraProgreso()
        barra_wrap.addWidget(self.barra_conf)

        self.label_desc = QLabel("")
        self.label_desc.setStyleSheet(f"font-size: 13px; color: {C_TEXT_SEC}; border: none; padding: 0 20px;")
        self.label_desc.setAlignment(Qt.AlignCenter)
        self.label_desc.setWordWrap(True)

        result_layout.addStretch()
        result_layout.addWidget(self.label_foto_titulo)
        result_layout.addWidget(self.label_foto_capturada, alignment=Qt.AlignCenter)
        result_layout.addSpacing(4)
        result_layout.addWidget(self.label_letra)
        result_layout.addWidget(self.label_conf)
        result_layout.addLayout(barra_wrap)
        result_layout.addSpacing(8)
        result_layout.addWidget(self.label_desc)
        result_layout.addStretch()

        der.addWidget(result_frame)
        contenido.addLayout(der, 2)

        layout.addLayout(contenido, 1)
        self.setLayout(layout)
        self.setStyleSheet(f"background-color: {C_BG};")

    def iniciar_camara(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(CAM_W)

    def detener_camara(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def actualizar_frame(self):
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        self.frame_actual = frame.copy()
        frame_mostrar, _, _ = self.modelo.procesar_frame(frame.copy())
        pixmap = cv_a_qpixmap(frame_mostrar).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def capturar(self):
        if self.frame_actual is None:
            return

        # Muestra la miniatura de la foto que se acaba de capturar
        pixmap_foto = cv_a_qpixmap(self.frame_actual.copy()).scaled(
            self.label_foto_capturada.width(), self.label_foto_capturada.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label_foto_capturada.setPixmap(pixmap_foto)
        self.label_foto_titulo.setText("FOTO CAPTURADA")

        _, letra, confianza = self.modelo.procesar_frame(self.frame_actual.copy())
        if letra:
            self.label_letra.setText(letra)
            self.label_conf.setText(f"Confianza: {confianza:.1f}%")
            self.barra_conf.set_valor(confianza)
            self.label_desc.setText(DESCRIPCIONES_LETRAS.get(letra, ""))
        else:
            self.label_letra.setText("?")
            self.label_conf.setText("No se detectó ninguna mano")
            self.barra_conf.set_valor(0)
            self.label_desc.setText("Intenta colocar tu mano frente a la cámara con buena iluminación.")

    def volver(self):
        self.detener_camara()
        self.on_back()


# ============================================================
#  WIDGET: item del historial
# ============================================================
class ItemHistorial(QFrame):
    def __init__(self, texto, indice, on_eliminar, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{ background-color: {C_PRIMARY_LIGHT}; border-radius: 8px; }}
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        label = QLabel(texto)
        label.setStyleSheet(f"font-size: 13px; color: {C_PRIMARY_DARK}; font-weight: 600; border: none;")
        label.setWordWrap(True)
        btn_del = QPushButton("✕")
        btn_del.setFixedSize(22, 22)
        btn_del.setStyleSheet(f"""
            QPushButton {{ background: transparent; color: {C_TEXT_TER}; border: none; font-size: 13px; }}
            QPushButton:hover {{ color: white; background-color: {C_RED}; border-radius: 11px; }}
        """)
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.clicked.connect(lambda: on_eliminar(indice))
        layout.addWidget(label, 1)
        layout.addWidget(btn_del)


# ============================================================
#  PANTALLA: DELETREO
# ============================================================
class PantallaDeletreo(QWidget):
    def __init__(self, modelo, historial, on_back):
        super().__init__()
        self.modelo = modelo
        self.historial = historial
        self.on_back = on_back
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.actualizar_frame)
        self.palabra_actual = ""
        self.letra_pendiente = None
        self.tiempo_hold = 0
        self.tiempo_sobre_umbral = 0
        self.init_ui()
        self.refrescar_historial()

    def init_ui(self):
        layout_ext = QHBoxLayout()
        layout_ext.setSpacing(0)

        # ---- Columna principal ----
        col_principal = QVBoxLayout()
        col_principal.setContentsMargins(50, 30, 24, 30)
        col_principal.setSpacing(18)

        back_btn = QPushButton("←  Volver al inicio")
        back_btn.setStyleSheet(ESTILO_BOTON_OSCURO)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.clicked.connect(self.volver)
        col_principal.addWidget(back_btn, alignment=Qt.AlignLeft)

        contenido = QHBoxLayout()
        contenido.setSpacing(24)

        self.video_label = QLabel()
        self.video_label.setMinimumSize(440, 360)
        self.video_label.setStyleSheet("background-color: #2D2A4A; border-radius: 16px;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        contenido.addWidget(self.video_label, 3)

        info_frame = QFrame()
        info_frame.setStyleSheet(f"background-color: {C_CARD}; border: 1.5px solid {C_BORDER}; border-radius: 16px;")
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(20, 20, 20, 20)
        info_layout.setSpacing(8)

        letra_row = QHBoxLayout()
        self.label_conf = QLabel("0%")
        self.label_conf.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {C_GREEN}; border: none;")
        self.label_letra = QLabel("-")
        self.label_letra.setStyleSheet(f"font-size: 56px; font-weight: 700; color: {C_PRIMARY}; border: none;")
        letra_row.addWidget(self.label_conf)
        letra_row.addWidget(self.label_letra)
        letra_row.addStretch()
        info_layout.addLayout(letra_row)

        self.barra_hold = BarraProgreso(altura=10)
        info_layout.addWidget(self.barra_hold)
        hint_hold = QLabel("Se agrega al llenar la barra o tras mantener la seña 5 segundos")
        hint_hold.setStyleSheet(f"font-size: 10px; color: {C_TEXT_TER}; border: none;")
        hint_hold.setWordWrap(True)
        info_layout.addWidget(hint_hold)
        info_layout.addSpacing(8)

        palabra_lbl = QLabel("PALABRA")
        palabra_lbl.setStyleSheet(f"font-size: 11px; color: {C_TEXT_TER}; font-weight: 600; "
                                   f"letter-spacing: 1px; border: none;")
        info_layout.addWidget(palabra_lbl)

        self.label_palabra = QLabel("_")
        self.label_palabra.setStyleSheet(f"font-size: 28px; font-weight: 600; "
                                          f"letter-spacing: 3px; color: {C_TEXT}; border: none;")
        self.label_palabra.setWordWrap(True)
        info_layout.addWidget(self.label_palabra)
        info_layout.addStretch()

        botones = QHBoxLayout()
        botones.setSpacing(8)
        btn_borrar = QPushButton("⌫  Borrar")
        btn_espacio = QPushButton("␣  Espacio")
        btn_confirmar = QPushButton("✓  Confirmar")
        for b in (btn_borrar, btn_espacio):
            b.setStyleSheet(f"""
                QPushButton {{ background: {C_BG}; border: 1px solid {C_BORDER};
                    border-radius: 8px; padding: 10px; font-size: 13px; color: {C_TEXT}; }}
                QPushButton:hover {{ background: {C_BORDER}; }}
            """)
            b.setCursor(Qt.PointingHandCursor)
        btn_confirmar.setStyleSheet(f"""
            QPushButton {{ background: {C_PRIMARY}; color: white; border: none;
                border-radius: 8px; padding: 10px; font-size: 13px; font-weight: 600; }}
            QPushButton:hover {{ background: {C_PRIMARY_DARK}; }}
        """)
        btn_confirmar.setCursor(Qt.PointingHandCursor)

        btn_borrar.clicked.connect(self.borrar_letra)
        btn_espacio.clicked.connect(self.agregar_espacio)
        btn_confirmar.clicked.connect(self.confirmar_palabra)

        botones.addWidget(btn_borrar)
        botones.addWidget(btn_espacio)
        botones.addWidget(btn_confirmar)
        info_layout.addLayout(botones)

        contenido.addWidget(info_frame, 2)
        col_principal.addLayout(contenido, 1)

        layout_ext.addLayout(col_principal, 3)

        # ---- Barra lateral: historial ----
        sidebar = QFrame()
        sidebar.setFixedWidth(280)
        sidebar.setStyleSheet(f"background-color: {C_CARD}; border-left: 1px solid {C_BORDER};")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(20, 30, 20, 20)
        sidebar_layout.setSpacing(12)

        hist_header = QHBoxLayout()
        hist_title = QLabel("📜  Historial")
        hist_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {C_TEXT}; border: none;")
        hist_header.addWidget(hist_title)
        hist_header.addStretch()
        btn_limpiar = QPushButton("Limpiar")
        btn_limpiar.setStyleSheet(f"font-size: 11px; color: {C_RED}; border: none; background: none;")
        btn_limpiar.setCursor(Qt.PointingHandCursor)
        btn_limpiar.clicked.connect(self.limpiar_historial)
        hist_header.addWidget(btn_limpiar)
        sidebar_layout.addLayout(hist_header)

        self.scroll_historial = QScrollArea()
        self.scroll_historial.setWidgetResizable(True)
        self.scroll_historial.setStyleSheet("border: none; background: transparent;")
        self.contenedor_historial = QWidget()
        self.layout_historial = QVBoxLayout(self.contenedor_historial)
        self.layout_historial.setSpacing(6)
        self.layout_historial.setAlignment(Qt.AlignTop)
        self.scroll_historial.setWidget(self.contenedor_historial)
        sidebar_layout.addWidget(self.scroll_historial, 1)

        layout_ext.addWidget(sidebar)

        self.setLayout(layout_ext)
        self.setStyleSheet(f"background-color: {C_BG};")

    def refrescar_historial(self):
        for i in reversed(range(self.layout_historial.count())):
            w = self.layout_historial.itemAt(i).widget()
            if w:
                w.setParent(None)

        if not self.historial.items:
            vacio = QLabel("(sin palabras aún)")
            vacio.setStyleSheet(f"font-size: 12px; color: {C_TEXT_TER}; border: none;")
            self.layout_historial.addWidget(vacio)
        else:
            for i, palabra in enumerate(self.historial.items):
                item = ItemHistorial(palabra, i, self.eliminar_item)
                self.layout_historial.addWidget(item)

    def eliminar_item(self, indice):
        self.historial.eliminar(indice)
        self.refrescar_historial()

    def limpiar_historial(self):
        self.historial.limpiar()
        self.refrescar_historial()

    def iniciar_camara(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(CAM_W)

    def detener_camara(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def actualizar_frame(self):
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        frame_mostrar, letra, confianza = self.modelo.procesar_frame(frame.copy())

        pixmap = cv_a_qpixmap(frame_mostrar).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

        if letra:
            self.label_letra.setText(letra)
            self.label_conf.setText(f"{confianza:.0f}%")
            self.label_conf.setStyleSheet(
                f"font-size: 22px; font-weight: 700; border: none; "
                f"color: {C_GREEN if confianza >= 80 else C_ORANGE};")

            letra_se_mantiene = (letra == self.letra_pendiente)

            if letra_se_mantiene:
                self.tiempo_hold += CAM_W
                # Acumula tiempo manteniendo la misma letra, sin importar
                # si la confianza sube y baja por momentos (parpadeos del modelo)
                if confianza >= 75:
                    self.tiempo_sobre_umbral += CAM_W
                progreso = min(100, (self.tiempo_sobre_umbral / HOLD_TIME_MS) * 100)
                self.barra_hold.set_valor(progreso)

                # Se agrega si: (a) la barra de confianza se llenó, o
                # (b) lleva más de HOLD_TIME_MAX_MS manteniendo la misma letra
                if self.tiempo_sobre_umbral >= HOLD_TIME_MS or self.tiempo_hold >= HOLD_TIME_MAX_MS:
                    self.palabra_actual += letra
                    self.label_palabra.setText(self.palabra_actual + "_")
                    self.tiempo_hold = 0
                    self.tiempo_sobre_umbral = 0
                    self.letra_pendiente = None
                    self.barra_hold.set_valor(0)
            else:
                self.letra_pendiente = letra
                self.tiempo_hold = 0
                self.tiempo_sobre_umbral = 0
                self.barra_hold.set_valor(0)
        else:
            self.label_letra.setText("-")
            self.label_conf.setText("0%")
            self.label_conf.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {C_GREEN}; border: none;")
            self.letra_pendiente = None
            self.tiempo_hold = 0
            self.tiempo_sobre_umbral = 0
            self.barra_hold.set_valor(0)

    def borrar_letra(self):
        self.palabra_actual = self.palabra_actual[:-1]
        self.label_palabra.setText((self.palabra_actual + "_") if self.palabra_actual else "_")

    def agregar_espacio(self):
        self.palabra_actual += " "
        self.label_palabra.setText(self.palabra_actual + "_")

    def confirmar_palabra(self):
        if self.palabra_actual.strip():
            agregada = self.historial.agregar(self.palabra_actual.strip())
            self.refrescar_historial()
            if not agregada:
                QMessageBox.information(self, "Palabra repetida",
                                         "Esa palabra ya está en el historial.")
            self.palabra_actual = ""
            self.label_palabra.setText("_")

    def volver(self):
        self.detener_camara()
        self.on_back()


# ============================================================
#  PANTALLA: GUÍA
# ============================================================
class PantallaGuia(QWidget):
    def __init__(self, modelo, banco_imagenes, historial, on_back):
        super().__init__()
        self.modelo = modelo
        self.banco_imagenes = banco_imagenes
        self.historial = historial
        self.on_back = on_back
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.actualizar_frame)
        self.palabra_objetivo = ""
        self.texto_para_historial = ""
        self.indice_actual = 0
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(50, 30, 50, 30)
        layout.setSpacing(16)

        back_btn = QPushButton("←  Volver al inicio")
        back_btn.setStyleSheet(ESTILO_BOTON_OSCURO)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.clicked.connect(self.volver)
        layout.addWidget(back_btn, alignment=Qt.AlignLeft)

        input_card = QFrame()
        input_card.setStyleSheet(f"background-color: {C_CARD}; border: 1.5px solid {C_BORDER}; border-radius: 14px;")
        input_row = QHBoxLayout(input_card)
        input_row.setContentsMargins(16, 12, 16, 12)
        input_lbl = QLabel("Palabra o frase:")
        input_lbl.setStyleSheet(f"font-size: 14px; color: {C_TEXT_SEC}; border: none;")
        self.input_palabra = QLineEdit()
        self.input_palabra.setPlaceholderText("Ej: HOLA, MI NOMBRE ES...")
        self.input_palabra.setStyleSheet(f"padding: 10px; border: 1px solid {C_BORDER}; "
                                          f"border-radius: 8px; font-size: 15px;")
        btn_iniciar = QPushButton("Iniciar")
        btn_iniciar.setStyleSheet(f"""
            QPushButton {{ background: {C_PRIMARY}; color: white; border: none;
                border-radius: 8px; padding: 10px 20px; font-size: 14px; font-weight: 600; }}
            QPushButton:hover {{ background: {C_PRIMARY_DARK}; }}
        """)
        btn_iniciar.setCursor(Qt.PointingHandCursor)
        btn_iniciar.clicked.connect(self.iniciar_palabra)
        input_row.addWidget(input_lbl)
        input_row.addWidget(self.input_palabra, 1)
        input_row.addWidget(btn_iniciar)
        layout.addWidget(input_card)

        self.scroll_prog = QScrollArea()
        self.scroll_prog.setWidgetResizable(True)
        self.scroll_prog.setFixedHeight(56)
        self.scroll_prog.setStyleSheet("border: none; background: transparent;")
        self.scroll_prog.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_prog.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        prog_contenedor = QWidget()
        self.prog_layout = QHBoxLayout(prog_contenedor)
        self.prog_layout.setSpacing(6)
        self.prog_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_prog.setWidget(prog_contenedor)
        layout.addWidget(self.scroll_prog)

        contenido = QHBoxLayout()
        contenido.setSpacing(20)

        # Cámara
        cam_card = QFrame()
        cam_card.setStyleSheet(f"background-color: {C_CARD}; border: 2px solid {C_BLUE}; border-radius: 16px;")
        cam_box = QVBoxLayout(cam_card)
        cam_box.setContentsMargins(16, 14, 16, 14)
        cam_title = QLabel("Tu cámara")
        cam_title.setStyleSheet(f"font-size: 12px; color: {C_TEXT_SEC}; border: none;")
        cam_box.addWidget(cam_title)
        self.video_label = QLabel()
        self.video_label.setMinimumSize(380, 280)
        self.video_label.setStyleSheet("background-color: #2D2A4A; border-radius: 12px;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        cam_box.addWidget(self.video_label, 1)

        conf_row = QHBoxLayout()
        self.barra_conf_guia = BarraProgreso(altura=10)
        self.label_pct_guia = QLabel("0%")
        self.label_pct_guia.setStyleSheet(f"font-size: 13px; color: {C_GREEN}; font-weight: 600; border: none;")
        conf_row.addWidget(self.barra_conf_guia, 1)
        conf_row.addWidget(self.label_pct_guia)
        cam_box.addLayout(conf_row)
        contenido.addWidget(cam_card, 1)

        # Referencia (imagen real + texto)
        ref_frame = QFrame()
        ref_frame.setStyleSheet(f"background-color: {C_CARD}; border: 2px solid {C_PRIMARY}; border-radius: 16px;")
        ref_layout = QVBoxLayout(ref_frame)
        ref_layout.setContentsMargins(16, 14, 16, 14)
        ref_layout.setSpacing(10)

        ref_title = QLabel("Haz esta seña")
        ref_title.setStyleSheet(f"font-size: 12px; color: {C_TEXT_SEC}; border: none;")
        ref_layout.addWidget(ref_title)

        ref_img_row = QHBoxLayout()
        self.label_imagen_ref = QLabel()
        self.label_imagen_ref.setFixedSize(180, 180)
        self.label_imagen_ref.setStyleSheet(f"background-color: {C_BG}; border-radius: 12px;")
        self.label_imagen_ref.setAlignment(Qt.AlignCenter)

        letra_box = QVBoxLayout()
        self.label_letra_ref = QLabel("H")
        self.label_letra_ref.setStyleSheet(f"font-size: 48px; font-weight: 700; color: {C_PRIMARY}; border: none;")
        self.label_letra_ref.setAlignment(Qt.AlignCenter)
        letra_box.addWidget(self.label_letra_ref)

        ref_img_row.addWidget(self.label_imagen_ref)
        ref_img_row.addLayout(letra_box)
        ref_layout.addLayout(ref_img_row)

        self.label_hint_ref = QLabel("")
        self.label_hint_ref.setStyleSheet(f"font-size: 13px; color: {C_TEXT}; border: none; "
                                           f"background: {C_PRIMARY_LIGHT}; border-radius: 8px; padding: 10px;")
        self.label_hint_ref.setWordWrap(True)
        ref_layout.addWidget(self.label_hint_ref)
        ref_layout.addStretch()

        contenido.addWidget(ref_frame, 1)
        layout.addLayout(contenido, 1)

        self.label_estado = QLabel("Escribe una palabra y presiona Iniciar")
        self.label_estado.setStyleSheet(f"font-size: 13px; color: {C_TEXT_SEC};")
        layout.addWidget(self.label_estado)

        # ---- Fila de acciones ----
        acciones = QHBoxLayout()
        acciones.setSpacing(12)

        self.btn_agregar_hist = QPushButton("⭐  Agregar al historial")
        self.btn_agregar_hist.setStyleSheet(f"""
            QPushButton {{ background: {C_YELLOW}; color: #4A3300; border: none;
                border-radius: 10px; padding: 12px 20px; font-size: 14px; font-weight: 700; }}
            QPushButton:hover {{ background: #FBB94C; }}
            QPushButton:disabled {{ background: {C_BORDER}; color: {C_TEXT_TER}; }}
        """)
        self.btn_agregar_hist.setCursor(Qt.PointingHandCursor)
        self.btn_agregar_hist.clicked.connect(self.agregar_al_historial)
        self.btn_agregar_hist.setEnabled(False)

        btn_reiniciar = QPushButton("↻  Reiniciar palabra")
        btn_reiniciar.setStyleSheet(f"""
            QPushButton {{ background: {C_BLUE_LIGHT}; color: {C_BLUE}; border: 1.5px solid {C_BLUE};
                border-radius: 10px; padding: 12px 20px; font-size: 14px; font-weight: 600; }}
            QPushButton:hover {{ background: {C_BLUE}; color: white; }}
        """)
        btn_reiniciar.setCursor(Qt.PointingHandCursor)
        btn_reiniciar.clicked.connect(self.iniciar_palabra)

        btn_volver_grande = QPushButton("🏠  Volver al inicio")
        btn_volver_grande.setStyleSheet(f"""
            QPushButton {{ background: {C_DARK_BTN}; color: #FFFFFF; border: none;
                border-radius: 10px; padding: 12px 20px; font-size: 14px; font-weight: 700; }}
            QPushButton:hover {{ background: {C_DARK_BTN_HOVER}; }}
        """)
        btn_volver_grande.setCursor(Qt.PointingHandCursor)
        btn_volver_grande.clicked.connect(self.volver)

        acciones.addWidget(self.btn_agregar_hist)
        acciones.addWidget(btn_reiniciar)
        acciones.addStretch()
        acciones.addWidget(btn_volver_grande)
        layout.addLayout(acciones)

        self.setLayout(layout)
        self.setStyleSheet(f"background-color: {C_BG};")

    def agregar_al_historial(self):
        texto = getattr(self, 'texto_para_historial', self.palabra_objetivo)
        if texto:
            agregada = self.historial.agregar(texto)
            if agregada:
                self.btn_agregar_hist.setText("✓  Agregada al historial")
            else:
                self.btn_agregar_hist.setText("Ya estaba en el historial")
            QTimer.singleShot(1800, lambda: self.btn_agregar_hist.setText("⭐  Agregar al historial"))

    def iniciar_camara(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(CAM_W)
        self._mostrar_estado_espera()

    def detener_camara(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    def _mostrar_estado_espera(self):
        """Estado inicial: nada que deletrear hasta que el usuario escriba y presione Iniciar."""
        self.palabra_objetivo = ""
        self.texto_para_historial = ""
        self.indice_actual = 0
        self.btn_agregar_hist.setEnabled(False)

        for i in reversed(range(self.prog_layout.count())):
            w = self.prog_layout.itemAt(i).widget()
            if w:
                w.setParent(None)

        self.label_letra_ref.setText("✍️")
        self.label_imagen_ref.clear()
        self.label_imagen_ref.setText("")
        self.label_imagen_ref.setStyleSheet(
            f"background-color: {C_BG}; border-radius: 12px;")
        self.label_hint_ref.setText("Escribe una palabra o frase arriba y presiona Iniciar para comenzar.")
        self.label_estado.setText("Esperando una palabra...")

    def iniciar_palabra(self):
        texto_original = self.input_palabra.text().strip().upper()
        # Filtra solo letras y espacios (descarta números y símbolos), conservando
        # la separación entre palabras para el historial
        texto_limpio = "".join(c for c in texto_original if c.isalpha() or c == " ")
        texto_limpio = " ".join(texto_limpio.split())  # normaliza espacios múltiples

        texto_sin_espacios = texto_limpio.replace(" ", "")
        if not texto_sin_espacios:
            self._mostrar_estado_espera()
            return

        self.palabra_objetivo = texto_sin_espacios
        # Conserva el texto con espacios (ya filtrado de números/símbolos) para el historial
        self.texto_para_historial = texto_limpio
        self.indice_actual = 0
        self.btn_agregar_hist.setEnabled(False)
        self._actualizar_progreso()
        self._actualizar_letra_objetivo()

    def _actualizar_progreso(self):
        for i in reversed(range(self.prog_layout.count())):
            w = self.prog_layout.itemAt(i).widget()
            if w:
                w.setParent(None)

        for i, letra in enumerate(self.palabra_objetivo):
            texto = letra + (" ✓" if i < self.indice_actual else "")
            lbl = QLabel(texto)
            if i < self.indice_actual:
                estilo = f"background: {C_GREEN_LIGHT}; color: {C_GREEN_DARK}; border: 1.5px solid {C_GREEN_DARK};"
            elif i == self.indice_actual:
                estilo = f"background: {C_PRIMARY_LIGHT}; color: {C_PRIMARY}; border: 1.5px solid {C_PRIMARY}; font-weight: 700;"
            else:
                estilo = f"background: {C_CARD}; color: {C_TEXT_SEC}; border: 1.5px solid {C_BORDER};"
            lbl.setStyleSheet(f"{estilo} border-radius: 8px; padding: 8px 14px; font-size: 14px;")
            lbl.setAlignment(Qt.AlignCenter)
            self.prog_layout.addWidget(lbl)
        self.prog_layout.addStretch()

    def _actualizar_letra_objetivo(self):
        if self.indice_actual < len(self.palabra_objetivo):
            letra = self.palabra_objetivo[self.indice_actual]
            self.label_letra_ref.setText(letra)
            self.label_hint_ref.setText(DESCRIPCIONES_LETRAS.get(letra, ""))
            pixmap = self.banco_imagenes.obtener(letra)
            if pixmap:
                self.label_imagen_ref.setPixmap(pixmap.scaled(
                    180, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                self.label_imagen_ref.setText("Sin imagen")
                self.label_imagen_ref.setStyleSheet(
                    f"background-color: {C_BG}; border-radius: 12px; color: {C_TEXT_TER}; font-size: 11px;")
            self.label_estado.setText(f"Progreso: {self.indice_actual}/{len(self.palabra_objetivo)} letras")
        else:
            self.label_letra_ref.setText("✓")
            self.label_imagen_ref.clear()
            self.label_imagen_ref.setText("🎉")
            self.label_imagen_ref.setStyleSheet(
                f"background-color: {C_GREEN_LIGHT}; border-radius: 12px; font-size: 48px;")
            self.label_hint_ref.setText("¡Felicidades! Completaste la palabra correctamente.")
            self.label_estado.setText("¡Palabra completada!")
            self.btn_agregar_hist.setEnabled(True)

    def actualizar_frame(self):
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        frame_mostrar, letra, confianza = self.modelo.procesar_frame(frame.copy())

        pixmap = cv_a_qpixmap(frame_mostrar).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

        if self.indice_actual >= len(self.palabra_objetivo):
            return

        letra_objetivo = self.palabra_objetivo[self.indice_actual]

        if letra == letra_objetivo:
            self.barra_conf_guia.set_valor(confianza)
            self.label_pct_guia.setText(f"{confianza:.0f}%")
            if confianza >= CONF_UMBRAL_GUIA:
                self.indice_actual += 1
                self._actualizar_progreso()
                self._actualizar_letra_objetivo()
                self.barra_conf_guia.set_valor(0)
                self.label_pct_guia.setText("0%")
        else:
            self.barra_conf_guia.set_valor(0)
            self.label_pct_guia.setText("0%")

    def volver(self):
        self.detener_camara()
        self.on_back()


# ============================================================
#  VENTANA PRINCIPAL
# ============================================================
# ============================================================
#  PANTALLA: HISTORIAL (vista completa desde el home)
# ============================================================
class PantallaHistorial(QWidget):
    def __init__(self, historial, on_back):
        super().__init__()
        self.historial = historial
        self.on_back = on_back
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(50, 30, 50, 30)
        layout.setSpacing(18)

        back_btn = QPushButton("←  Volver al inicio")
        back_btn.setStyleSheet(ESTILO_BOTON_OSCURO)
        back_btn.setCursor(Qt.PointingHandCursor)
        back_btn.clicked.connect(self.on_back)
        layout.addWidget(back_btn, alignment=Qt.AlignLeft)

        header = QHBoxLayout()
        titulo = QLabel("📜  Historial de palabras")
        titulo.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {C_TEXT};")
        header.addWidget(titulo)
        header.addStretch()
        btn_limpiar = QPushButton("Limpiar todo")
        btn_limpiar.setStyleSheet(f"""
            QPushButton {{ background: {C_RED_LIGHT}; color: {C_RED}; border: 1.5px solid {C_RED};
                border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 600; }}
            QPushButton:hover {{ background: {C_RED}; color: white; }}
        """)
        btn_limpiar.setCursor(Qt.PointingHandCursor)
        btn_limpiar.clicked.connect(self.limpiar_historial)
        header.addWidget(btn_limpiar)
        layout.addLayout(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("border: none; background: transparent;")
        self.contenedor = QWidget()
        self.layout_items = QVBoxLayout(self.contenedor)
        self.layout_items.setSpacing(8)
        self.layout_items.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.contenedor)
        layout.addWidget(self.scroll, 1)

        self.setLayout(layout)
        self.setStyleSheet(f"background-color: {C_BG};")

    def refrescar(self):
        for i in reversed(range(self.layout_items.count())):
            w = self.layout_items.itemAt(i).widget()
            if w:
                w.setParent(None)

        if not self.historial.items:
            vacio = QLabel("Aún no hay palabras guardadas en el historial.")
            vacio.setStyleSheet(f"font-size: 14px; color: {C_TEXT_TER}; padding: 20px;")
            self.layout_items.addWidget(vacio)
        else:
            for i, palabra in enumerate(self.historial.items):
                item = ItemHistorialGrande(palabra, i, self.eliminar_item)
                self.layout_items.addWidget(item)

    def eliminar_item(self, indice):
        self.historial.eliminar(indice)
        self.refrescar()

    def limpiar_historial(self):
        self.historial.limpiar()
        self.refrescar()


class ItemHistorialGrande(QFrame):
    """Item de historial para la vista completa (más grande que el de la barra lateral)."""
    def __init__(self, texto, indice, on_eliminar, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{ background-color: {C_CARD}; border: 1.5px solid {C_BORDER}; border-radius: 10px; }}
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        label = QLabel(texto)
        label.setStyleSheet(f"font-size: 15px; color: {C_PRIMARY_DARK}; font-weight: 600; border: none;")
        label.setWordWrap(True)
        btn_del = QPushButton("✕  Eliminar")
        btn_del.setStyleSheet(f"""
            QPushButton {{ background: transparent; color: {C_TEXT_TER}; border: none; font-size: 12px; }}
            QPushButton:hover {{ color: white; background-color: {C_RED}; border-radius: 6px; padding: 4px 8px; }}
        """)
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.clicked.connect(lambda: on_eliminar(indice))
        layout.addWidget(label, 1)
        layout.addWidget(btn_del)


class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASL Recognition System")

        print("Cargando modelo SVM...")
        self.modelo = ModeloASL()
        self.historial = GestorHistorial()
        self.banco_imagenes = BancoImagenesReferencia()
        print("Modelo cargado.")

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.pantalla_home = PantallaHome(self.ir_a)
        self.pantalla_foto = PantallaFoto(self.modelo, self.volver_home)
        self.pantalla_deletreo = PantallaDeletreo(self.modelo, self.historial, self.volver_home)
        self.pantalla_guia = PantallaGuia(self.modelo, self.banco_imagenes, self.historial, self.volver_home)
        self.pantalla_historial = PantallaHistorial(self.historial, self.volver_home)

        self.stack.addWidget(self.pantalla_home)
        self.stack.addWidget(self.pantalla_foto)
        self.stack.addWidget(self.pantalla_deletreo)
        self.stack.addWidget(self.pantalla_guia)
        self.stack.addWidget(self.pantalla_historial)

        self.stack.setCurrentWidget(self.pantalla_home)

    def ir_a(self, modo):
        if modo == "foto":
            self.stack.setCurrentWidget(self.pantalla_foto)
            self.pantalla_foto.iniciar_camara()
        elif modo == "deletreo":
            self.pantalla_deletreo.refrescar_historial()
            self.stack.setCurrentWidget(self.pantalla_deletreo)
            self.pantalla_deletreo.iniciar_camara()
        elif modo == "guia":
            self.stack.setCurrentWidget(self.pantalla_guia)
            self.pantalla_guia.iniciar_camara()
        elif modo == "historial":
            self.pantalla_historial.refrescar()
            self.stack.setCurrentWidget(self.pantalla_historial)

    def volver_home(self):
        self.stack.setCurrentWidget(self.pantalla_home)

    def closeEvent(self, event):
        self.pantalla_foto.detener_camara()
        self.pantalla_deletreo.detener_camara()
        self.pantalla_guia.detener_camara()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ventana = VentanaPrincipal()
    ventana.showMaximized()  # Pantalla completa (maximizada, con bordes de ventana)
    sys.exit(app.exec_())
