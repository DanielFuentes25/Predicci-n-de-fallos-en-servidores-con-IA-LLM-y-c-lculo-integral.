# Deteccion de fallos en servidores (Autoencoder)

Proyecto academico: deteccion de anomalias en servidores con un autoencoder no supervisado. El sistema monitorea 5 metricas del equipo, entrena un autoencoder 5->8->5 y usa el error de reconstruccion para detectar anomalias. Tambien calcula el area bajo la curva de perdida con la regla del trapecio para analizar la convergencia del entrenamiento.

## Requisitos

- Python 3.9+ (probado con Python 3.14 en Windows)
- Paquetes: numpy, matplotlib, psutil
- Opcional: GPUtil (para lectura de GPU), nvidia-smi (si hay GPU NVIDIA)

## Instalacion

```bash
pip install numpy matplotlib psutil
```

Opcional para GPU:

```bash
pip install gputil
```

## Uso

Ejecuta el script principal:

```bash
python deteccion_fallos_servidores.py
```

El flujo es automatico:

1. Recolecta 120 muestras reales (cada 2 segundos, ~4 minutos)
2. Entrena el autoencoder (150 epocas)
3. Calcula convergencia con el metodo del trapecio
4. Genera graficas y guarda un PNG con timestamp
5. Ejecuta la inferencia final con diagnostico

## Salidas

- Consola: progreso de muestreo, estadisticas y diagnostico final
- Imagen PNG: se guarda en la carpeta resultados_monitoreo/
  - nombre: reporte_monitoreo_YYYYMMDD_HHMMSS.png

## Parametros clave

Se pueden ajustar en el bloque de constantes:

- TOTAL_MUESTRAS: cantidad de muestras a recolectar
- INTERVALO_MUESTRAS: segundos entre muestras
- UMBRAL_SENSOR_CRITICO: umbral individual (normalizado)
- SENSORES_PARA_ALERTA: sensores criticos simultaneos para alerta inmediata

Tambien puedes cambiar hiperparametros en RedNeuronal:

- eta: tasa de aprendizaje
- epocas: numero de epocas de entrenamiento
- tam_batch: tamano de lote

## Estructura del codigo

- lectura de sensores reales (psutil)
- normalizacion de variables
- autoencoder 5->8->5 con descenso de gradiente
- analisis integral con regla del trapecio
- visualizacion con matplotlib
- inferencia final y diagnostico

## Notas

- En Windows, la temperatura se estima si no hay sensores expuestos por psutil.
- Si no hay GPU disponible, el uso de GPU se reporta como 0.
- Si psutil no esta instalado, el programa no puede recolectar muestras reales.
