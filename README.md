# Reconocimiento del alfabeto en lenguaje de señas (ASL)

Aplicación de escritorio en **Python** que reconoce en tiempo real, con la cámara web, las 26 letras del alfabeto del lenguaje de señas americano (ASL). Usa **MediaPipe** para detectar los 21 puntos de la mano y un modelo **SVM** que clasifica la letra con **99,29 % de accuracy**. También incluye una **red neuronal convolucional (CNN)** entrenada directamente sobre las imágenes.

## Qué hace la aplicación

La app (`main.py`, hecha con PyQt5) tiene cuatro modos:

| Modo | Descripción |
|---|---|
| **Foto** | Captura una seña y muestra la letra detectada, su confianza y cómo se hace |
| **Deletreo** | Forma palabras en vivo: cada letra se agrega al mantener la seña |
| **Guía** | Escribes una palabra y la app te enseña a deletrearla letra por letra, con una imagen de referencia |
| **Historial** | Guarda las palabras formadas en un archivo JSON, con opción de eliminarlas |

## Cómo funciona

1. **Preprocesamiento** (`notebooks/paso1_preprocesamiento.ipynb`): análisis de las imágenes (canales RGB, histogramas, filtros y transformaciones), división 80 % entrenamiento / 20 % prueba y extracción de los **21 landmarks de la mano** con MediaPipe, es decir, 63 valores por imagen (x, y, z).
2. **Modelos con landmarks** (`notebooks/paso2_modelos.ipynb`): se entrenaron y compararon tres clasificadores.
3. **CNN** (`notebooks/paso3_cnn.ipynb`): una red convolucional que aprende directamente de las imágenes, sin MediaPipe.

### Resultados

| Modelo | Entrada | Accuracy | F1-score |
|---|---|---|---|
| **SVM (kernel RBF)** | 63 landmarks normalizados | **99,29 %** | **99,29 %** |
| Random Forest | 63 landmarks | 98,02 % | 98,01 % |
| PCA + SVM | Landmarks reducidos con PCA | 95,81 % | 95,80 % |
| CNN | Imágenes RGB de 128 × 128 | 99,34 % (mejor época de validación) | — |

El SVM fue el elegido para la aplicación por su precisión y porque, al trabajar con landmarks, funciona bien con distintos fondos e iluminación.

### Arquitectura de la CNN

Cuatro bloques convolucionales (32, 64, 128 y 128 filtros) con MaxPooling, una capa densa de 256 neuronas con Dropout de 0,5 y una salida softmax de 26 clases. Incluye aumento de datos (volteo, rotación y zoom).

![Arquitectura de la CNN](img/arquitectura_cnn.png)

## Dataset

Se usó el dataset **ASL Alphabet** de Kaggle: 3000 imágenes por letra, 78 000 en total para las 26 letras. No está incluido en el repositorio por su tamaño. Para volver a entrenar, descárgalo y colócalo en `alphabet/asl_alphabet_train/asl_alphabet_train/`.

## Cómo ejecutarlo

La aplicación ya trae los modelos entrenados en la carpeta `modelos/`, así que no hace falta el dataset para usarla.

```
python -m venv venv_app
venv_app\Scripts\activate
pip install -r requirements.txt
python main.py
```

Otros programas:

- `detector_asl.py`: detector simple en una ventana de OpenCV, con MediaPipe + SVM. Usa el mismo `requirements.txt`.
- `detector_cnn.py`: detector con la CNN. Necesita TensorFlow: `pip install -r requirements-cnn.txt`.

El modo Guía muestra imágenes de referencia tomadas de `data/train/`. Si no tienes el dataset, la app funciona igual, pero muestra "Sin imagen".

## Estructura

| Archivo o carpeta | Contenido |
|---|---|
| `main.py` | Aplicación de escritorio con los cuatro modos |
| `detector_asl.py`, `detector_cnn.py` | Detectores rápidos para probar cada modelo |
| `notebooks/` | Preprocesamiento, entrenamiento y evaluación de los modelos |
| `modelos/` | Modelos entrenados: SVM, PCA + SVM, scaler, label encoder y CNN |
| `img/` | Diagrama de la arquitectura de la CNN |

El modelo de Random Forest no se incluye por su tamaño; se puede regenerar con `paso2_modelos.ipynb`.

## Tecnologías

Python · MediaPipe · scikit-learn · TensorFlow / Keras · OpenCV · PyQt5 · NumPy · Pandas · Matplotlib

## Autora

Thalia Samame Celis · Ingeniería de Sistemas y Computación, USAT
