# MLOps Introduction: Final Project
FInal work description in  the [final_project_description.md](final_project_description.md) file.

Student info:
- Full name: Andre Miranda Mendoza
- e-mail: andre.miranda.m@uni.pe
- Grupo: MAESTRIA CICLO III - MLOPS

## Project Name: [Steel Plates Faults Classifier API]


Proyecto avanzado para clasificación de fallas en placas de acero usando RandomForest y Flask.

Se utilizaron RandomForestClassifier para ejecutar el modelo que hemos analizado y para eso se han generado dataset de entrenamiento los cuales se encuentran en src los archivos de ejecución, por cada ejecución indicará un CHECK.

Nota: No ejecutaba Flask debido a que tenía puertos que apuntaban a otro servidor así que en caso no ejecutar hacer kill a los procesos o ejecutar en otro puerto, actualmente se ejecuta en puerto 5002.

## Requisitos
```bash
pip install -r requirements.txt
```

## Preparar datos
	python src/prepare_data.py
## Entrenar modelo
	python src/train_model.py
<!--Se guardará el modelo optimizado en models/fault_model.pkl.-->
## Ejecutar API
	python src/app.py
## Ejecutar PRUEBAS
	python tests/test_api.py
<!--Todas las ejecuciones se guardarán en la carpeta tests donde con la fecha del caso de ejecución. Se dejaron 5 casos .-->
