# Proyecto Final MLOps – Clasificador de SMS Spam

## Información del Estudiante
- **Nombre completo:** Renzo Abel Humpire Poma
- **Correo institucional:** renzo.humpire.p@uni.pe

---

## Descripción General
Este proyecto implementa un flujo completo de Machine Learning siguiendo los principios de **MLOps**, desde la preparación de datos hasta el despliegue de un modelo mediante una API REST.

El objetivo es construir un modelo de clasificación de texto que permita identificar mensajes SMS como **spam** o **ham** (no spam), realizando inferencias en tiempo real.

---

## Definición del Problema
Los mensajes SMS no deseados (spam) representan un problema frecuente en la comunicación digital.  
El propósito de este proyecto es desarrollar un modelo de aprendizaje automático que clasifique mensajes SMS de forma automática y confiable.

---

## Conjunto de Datos
- Dataset: **SMS Spam Collection**
- Archivo original: `data/raw/spam.csv`
- Variable objetivo:
  - `spam`: mensajes no deseados
  - `ham`: mensajes legítimos

---

## Estructura del Proyecto

mlops-final-project/
│
├── data/
│ ├── raw/
│ │ └── spam.csv
│ └── features/
│ ├── train.csv
│ └── test.csv
│
├── models/
│ └── spam_classifier.joblib
│
├── reports/
│ └── metrics.txt
│
├── src/
│ ├── data_preparation.py
│ ├── train.py
│ └── serving.py
│
├── requirements.txt
└── README.md
