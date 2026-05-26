"""
=============================================================================
  DETECCIÓN DE ANOMALÍAS EN SERVIDORES — AUTOENCODER NO SUPERVISADO
  Análisis de Error de Reconstrucción · Cálculo Integral
=============================================================================

  Proyecto académico — Cálculo Integral · Ingeniería de Sistemas

  ¿Qué hace este programa?
    Monitorea 5 métricas clave de un servidor en tiempo real (120 muestras)
    usando un autoencoder [5→8→5] para detectar anomalías. El error de
    reconstrucción indica comportamiento anómalo (posible fallo). Además,
    usa el cálculo integral (Método del Trapecio) para analizar la
    convergencia del entrenamiento.

  Variables monitoreadas:
    1. CPU          (%)     — Uso del procesador
    2. GPU          (%)     — Uso de tarjeta gráfica (0 si no hay)
    3. Memoria RAM  (%)     — Porcentaje de RAM ocupada
    4. Temperatura  (°C)    — Temperatura del procesador
    5. Lectura Disco(MB/s)  — Velocidad de lectura/escritura en disco

  Arquitectura de IA:
    Autoencoder [5 → 8 → 5] (no supervisado)
    Optimizador: Descenso de Gradiente Simple
    Función de costo: MSE (Error Cuadrático Medio)
    Detección: Error de reconstrucción > μ + 2σ = ANOMALÍA

  Flujo de ejecución:
    1. Recolectar 120 muestras reales cada 2 segundos (~4 minutos)
    2. Entrenar autoencoder con 150 épocas
    3. Calcular métricas integrales (convergencia)
    4. Generar reporte con 3 gráficas y PNG con timestamp
    5. Ejecutar inferencia final sobre las muestras recolectadas

  Dependencias:
    pip install numpy matplotlib psutil
=============================================================================
"""

# ─── Librerías estándar ────────────────────────────────────────────────────
import numpy as np                          # Operaciones matemáticas y matriciales
import matplotlib.pyplot as plt             # Generación de gráficas
import matplotlib.gridspec as gridspec      # Layout avanzado de gráficas
import platform                             # Detectar sistema operativo
import time                                 # Pausas para lectura de disco
import os                                   # Ruta de guardado de gráfica

np.random.seed(42)                          # Semilla para reproducibilidad


# =============================================================================
#  SECCIÓN 1: LECTURA DE SENSORES REALES DEL SISTEMA
# =============================================================================
#
#  Esta sección usa la librería psutil para leer las métricas reales
#  del equipo donde se ejecuta el programa. Es compatible con:
#    - Windows (temperatura estimada si no hay sensor WMI)
#    - Linux   (sensores coretemp, acpitz, k10temp)
#    - macOS   (sensores disponibles a través de psutil)
#
#  NOTA IMPORTANTE sobre los datos:
#    Los sensores reales leen el estado ACTUAL del equipo, pero no
#    tienen etiquetas históricas (fallo/no fallo). Por eso:
#      - Para ENTRENAR la red  → datos sintéticos (Sección 2)
#      - Para INFERENCIA final → sensores reales (esta sección)
# =============================================================================

def leer_sensores() -> dict:
    """
    Lee las 5 métricas del sistema en tiempo real.

    Retorna un diccionario con los valores reales del equipo:
        {
          "cpu"  : 45.3,    (porcentaje)
          "gpu"  : 12.0,    (porcentaje, 0.0 si no hay GPU)
          "ram"  : 68.7,    (porcentaje)
          "temp" : 62.4,    (grados Celsius)
          "disco": 124.5    (MB/s)
        }
    """
    try:
        import psutil
    except ImportError:
        # Si psutil no está instalado, retornar None y avisar al usuario
        print("\n  ⚠  psutil no está instalado.")
        print("     Instálalo con:  pip install psutil")
        return None

    SO = platform.system()   # 'Windows', 'Linux' o 'Darwin' (macOS)

    # ── 1. CPU: porcentaje de uso del procesador ──────────────────────
    cpu = psutil.cpu_percent(interval=0.5)   # Muestra media en 0.5 seg

    # ── 2. RAM: porcentaje de memoria ocupada ─────────────────────────
    ram = psutil.virtual_memory().percent

    # ── 3. Temperatura del procesador ────────────────────────────────
    temp = _leer_temperatura(SO, cpu)

    # ── 4. Velocidad de disco (MB/s) ──────────────────────────────────
    disco = _leer_disco()

    # ── 5. GPU: uso de tarjeta gráfica ────────────────────────────────
    gpu = _leer_gpu()

    return {
        "cpu"   : cpu,
        "gpu"   : gpu,
        "ram"   : ram,
        "temp"  : temp,
        "disco" : disco,
    }


def _leer_temperatura(SO: str, cpu_pct: float) -> float:
    """
    Lee la temperatura del CPU.

    Estrategia por sistema operativo:
      Linux   → psutil.sensors_temperatures()  busca coretemp, acpitz, etc.
      macOS   → psutil.sensors_temperatures()  (disponible en algunas versiones)
      Windows → No tiene sensor directo en psutil, estima por uso de CPU.

    Si ningún método funciona, retorna una estimación basada en CPU:
      Temperatura estimada = 35°C base + 0.5°C por cada 1% de CPU
    """
    try:
        import psutil
        sensores = psutil.sensors_temperatures()   # None en Windows
        if sensores:
            # Prioridad de claves conocidas para temperatura de CPU
            claves_cpu = ("coretemp", "acpitz", "k10temp", "cpu_thermal",
                          "cpu-thermal", "zenpower", "it8720")
            for clave in claves_cpu:
                if clave in sensores and sensores[clave]:
                    return sensores[clave][0].current

            # Si no encontró ninguna clave conocida, usa la primera disponible
            for entradas in sensores.values():
                if entradas:
                    return entradas[0].current
    except Exception:
        pass

    # Estimación de respaldo (Windows o sistemas sin sensores expuestos)
    return 35.0 + cpu_pct * 0.50


def _leer_disco() -> float:
    """
    Mide la velocidad de lectura+escritura del disco en MB/s.

    Toma dos lecturas con 0.3 segundos de diferencia y calcula
    la tasa de transferencia en ese intervalo.

    Retorna 100.0 MB/s como valor de respaldo si falla la lectura.
    """
    try:
        import psutil
        inicio  = psutil.disk_io_counters()   # Contadores en t=0
        time.sleep(0.3)                        # Esperar 0.3 segundos
        final   = psutil.disk_io_counters()   # Contadores en t=0.3s

        # Bytes transferidos en 0.3 segundos → convertir a MB/s
        bytes_delta = (
            (final.read_bytes + final.write_bytes) -
            (inicio.read_bytes + inicio.write_bytes)
        )
        return bytes_delta / (0.3 * 1_000_000)

    except Exception:
        return 100.0    # Valor de respaldo razonable


def _leer_gpu() -> float:
    """
    Intenta leer el porcentaje de uso de la GPU.

    Intento 1: GPUtil (librería opcional, pip install gputil)
    Intento 2: nvidia-smi (herramienta de NVIDIA en línea de comandos)
    Respaldo:  retorna 0.0 si no hay GPU o no está disponible

    Retorna 0.0 si no se detecta ninguna GPU, sin generar error.
    """
    # Intento 1: GPUtil (si está instalado)
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if gpus:
            return gpus[0].load * 100.0
    except Exception:
        pass

    # Intento 2: nvidia-smi desde línea de comandos
    try:
        import subprocess
        resultado = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2
        )
        if resultado.returncode == 0:
            return float(resultado.stdout.strip())
    except Exception:
        pass

    # Sin GPU disponible: retornar 0
    return 0.0


def normalizar_sensores(cpu: float, gpu: float, ram: float,
                        temp: float, disco: float) -> np.ndarray:
    """
    Convierte los valores reales de los sensores al rango [0.01, 0.99].

    La red neuronal necesita entradas normalizadas para funcionar bien.
    Se usan rangos de referencia fijos y realistas.

    Nota sobre el disco:
      Se invierte (1 - disco/500) porque un disco LENTO es PELIGROSO.
      Disco a 500 MB/s → 0.01 (bien)
      Disco a 0 MB/s   → 0.99 (crítico)

    Rangos:
      CPU:   0 – 100 %
      GPU:   0 – 100 %
      RAM:   0 – 100 %
      Temp:  20 – 100 °C
      Disco: 0 – 500 MB/s  (invertido)
    """
    cpu_n   = np.clip(cpu   / 100,          0.01, 0.99)
    gpu_n   = np.clip(gpu   / 100,          0.01, 0.99)
    ram_n   = np.clip(ram   / 100,          0.01, 0.99)
    temp_n  = np.clip((temp - 20) / 80,     0.01, 0.99)
    disco_n = np.clip(1.0 - (disco / 500),  0.01, 0.99)   # Invertido

    return np.array([cpu_n, gpu_n, ram_n, temp_n, disco_n])




# =============================================================================
#  SECCIÓN 3: AUTOENCODER [5 → 8 → 5] PARA DETECCIÓN DE ANOMALÍAS
# =============================================================================
#
#  Arquitectura del autoencoder:
#
#    Entrada (5):      [CPU, GPU, RAM, Temp, Disco]
#         ↓
#    Capa oculta (8):  8 neuronas, activación sigmoide (compresión)
#         ↓
#    Salida (5):       Reconstrucción de la entrada, activación sigmoide
#
#  Parámetros totales:
#    W1: 5×8 = 40 pesos   b1: 8 sesgos
#    W2: 8×5 = 40 pesos   b2: 5 sesgos
#    Total: 93 parámetros aprendibles
#
#  Función de costo:
#    MSE = (1/m) · Σ(ŷ - X)²
#    El error de reconstrucción indica anomalías.
#
#  Optimizador:
#    Descenso de Gradiente Simple: W := W - η · ∂L/∂W
# =============================================================================

class RedNeuronal:
    """
    Autoencoder para detección de anomalías en lecturas de sensores.

    Atributos públicos tras el entrenamiento:
        historial_perdida    — lista con el error MSE de cada época
    """

    def __init__(self, eta: float = 0.1, semilla: int = 42):
        """
        Inicializa los pesos con el método de Xavier/Glorot.
        """
        np.random.seed(semilla)
        self.eta = eta

        self.W1 = np.random.randn(5, 8) * np.sqrt(2.0 / (5 + 8))
        self.b1 = np.zeros((1, 8))

        self.W2 = np.random.randn(8, 5) * np.sqrt(2.0 / (8 + 5))
        self.b2 = np.zeros((1, 5))

        self.historial_perdida = []

    def _sigmoide(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def _derivada_sigmoide(self, a: np.ndarray) -> np.ndarray:
        return a * (1.0 - a)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Comprime X en la capa oculta y lo reconstruye en la salida.
        Retorna X_reconstruido shape (m, 5).
        """
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self._sigmoide(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self._sigmoide(self.z2)

        return self.a2

    def _calcular_mse(self, y_pred: np.ndarray, y_real: np.ndarray) -> float:
        return float(np.mean((y_pred - y_real) ** 2))

    def backward(self, X: np.ndarray):
        """
        Retropropagación para autoencoder. El objetivo es X (reconstruir entrada).
        """
        m = X.shape[0]

        dL_dypred = (2.0 / m) * (self.a2 - X)
        dL_dz2 = dL_dypred * self._derivada_sigmoide(self.a2)

        dL_dW2 = self.a1.T @ dL_dz2
        dL_db2 = np.sum(dL_dz2, axis=0, keepdims=True)

        dL_da1 = dL_dz2 @ self.W2.T
        dL_dz1 = dL_da1 * self._derivada_sigmoide(self.a1)

        dL_dW1 = X.T @ dL_dz1
        dL_db1 = np.sum(dL_dz1, axis=0, keepdims=True)

        self.W2 -= self.eta * dL_dW2
        self.b2 -= self.eta * dL_db2
        self.W1 -= self.eta * dL_dW1
        self.b1 -= self.eta * dL_db1

    def entrenar(self, X: np.ndarray, epocas: int = 150, tam_batch: int = 32):
        """
        Entrena el autoencoder con las muestras reales.
        """
        m = X.shape[0]

        for epoca in range(1, epocas + 1):
            indices    = np.random.permutation(m)
            X_mezclado = X[indices]

            for inicio in range(0, m, tam_batch):
                Xb = X_mezclado[inicio : inicio + tam_batch]
                self.forward(Xb)
                self.backward(Xb)

            pred_epoca = self.forward(X)
            perdida_epoca = self._calcular_mse(pred_epoca, X)
            self.historial_perdida.append(perdida_epoca)

    def reconstruir(self, X: np.ndarray) -> np.ndarray:
        """Retorna la reconstrucción de X."""
        return self.forward(X)

    def calcular_error_reconstruccion(self, X: np.ndarray) -> np.ndarray:
        """Retorna el error de reconstrucción por muestra (MSE por fila)."""
        X_recon = self.forward(X)
        return np.mean((X_recon - X) ** 2, axis=1)


# =============================================================================
#  SECCIÓN 4: CÁLCULO INTEGRAL — MÉTODO DEL TRAPECIO
# =============================================================================
#
#  Aplicación del cálculo integral al proyecto:
#
#  Durante el entrenamiento, en cada época se registra el error L(t).
#  Esto genera una curva discreta: L(1), L(2), ..., L(150).
#
#  La integral definida de esta curva:
#
#    W_total = ∫₀¹⁵⁰ L(t) dt
#
#  Representa el "trabajo total acumulado" del optimizador para aprender.
#
#  Interpretación práctica:
#    Área grande → el modelo tardó mucho con error alto → ineficiente
#    Área pequeña → el modelo convergió rápido          → eficiente
#
#  Método del Trapecio:
#    Para una función discreta, dividimos el área en pequeños trapecios.
#    Cada trapecio tiene base = 1 época y altura = promedio de los dos
#    errores consecutivos.
#
#    ∫ L(t) dt ≈ Σᵢ (tᵢ₊₁ - tᵢ) · [L(tᵢ) + L(tᵢ₊₁)] / 2
#
#  Error del método: O(h²)
#    Con h = 1 época, el error de aproximación es muy pequeño.
# =============================================================================

def trapecio(y_valores: np.ndarray, x_valores: np.ndarray) -> float:
    """
    Calcula el área bajo la curva usando la Regla del Trapecio Compuesta.

    Fórmula implementada:
      A = Σᵢ₌₀ⁿ⁻² (xᵢ₊₁ - xᵢ) · [y(xᵢ) + y(xᵢ₊₁)] / 2

    Parámetros:
      y_valores — valores de la función (eje Y)
      x_valores — puntos donde se evalúa (eje X, épocas en nuestro caso)

    Retorna:
      El área total (escalar flotante)

    Ejemplo de un trapecio:
      Si L(5) = 0.3 y L(6) = 0.25, el área de ese trapecio es:
        A = (6 - 5) · (0.3 + 0.25) / 2 = 0.275
    """
    n    = len(y_valores)
    area = 0.0

    for i in range(n - 1):
        # Ancho del trapecio = distancia entre épocas consecutivas
        ancho = x_valores[i + 1] - x_valores[i]

        # Altura media = promedio de los dos valores de error
        altura_media = (y_valores[i] + y_valores[i + 1]) / 2.0

        # Área del trapecio i-ésimo
        area += ancho * altura_media

    return area


def analizar_convergencia(historial_perdida: list) -> dict:
    """
    Calcula métricas de convergencia usando integrales del Trapecio.

    División del entrenamiento en dos mitades:
      Primera mitad (épocas 0–74):   fase de aprendizaje intenso
      Segunda mitad (épocas 75–149): fase de refinamiento

    Tasa de convergencia τ:
      τ = área_segunda / área_total
      τ < 0.30 → excelente: convergencia rápida
    """
    L      = np.array(historial_perdida)
    n      = len(L)
    epocas = np.arange(n, dtype=float)
    mitad  = n // 2

    area_total = trapecio(L, epocas)
    area_primera = trapecio(L[:mitad + 1], epocas[:mitad + 1])
    area_segunda = trapecio(L[mitad:], epocas[mitad:])

    tau = area_segunda / area_total if area_total > 0 else 0.0
    reduccion_pct = ((L[0] - L[-1]) / L[0]) * 100.0 if L[0] > 0 else 0.0

    return {
        "area_total"      : area_total,
        "area_primera"    : area_primera,
        "area_segunda"    : area_segunda,
        "tau"             : tau,
        "reduccion_pct"   : reduccion_pct,
        "perdida_inicial" : float(L[0]),
        "perdida_final"   : float(L[-1]),
    }

# =============================================================================
#  SECCIÓN 5: VISUALIZACIONES
# =============================================================================
#
#  Se generan 3 gráficas académicas en un panel horizontal:
#
#  Panel 1 — Curva de Error + Integral del Trapecio:
#    Muestra cómo el error MSE desciende durante el entrenamiento.
#    El área sombreada es la integral ∫L(t)dt calculada con el trapecio.
#
#  Panel 2 — Error de Reconstrucción por Muestra:
#    Muestra el error de reconstrucción de cada muestra individual,
#    con línea horizontal indicando el umbral de anomalía.
#    Puntos rojos destacan las muestras clasificadas como anómalas.
#
#  Panel 3 — Promedios de Sensores:
#    Gráfico de barras con los promedios de cada sensor (en unidades reales),
#    con línea horizontal al 85% como referencia de zona de alerta.
# =============================================================================

def visualizar(red: RedNeuronal, X: np.ndarray, met_int: dict,
               timestamp: str = None):
    """
    Genera 3 gráficas del proyecto y las guarda como PNG con timestamp.
    """
    import datetime

    if timestamp is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    plt.style.use("dark_background")

    fig = plt.figure(figsize=(18, 6), facecolor="#0d1117")
    fig.suptitle(
        "DETECCIÓN DE ANOMALÍAS EN SERVIDORES — AUTOENCODER [5→8→5]\n"
        "Análisis de Error de Reconstrucción · Cálculo Integral — Método del Trapecio",
        fontsize=13, fontweight="bold", color="#58a6ff", y=1.03
    )

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.40)

    BG    = "#161b22"
    AZUL  = "#58a6ff"
    VERDE = "#3fb950"
    NRNJ  = "#f0883e"
    ROSA  = "#ff7b72"
    AMAR  = "#e3b341"
    GRIS  = "#30363d"

    epocas = np.arange(len(red.historial_perdida), dtype=float)
    L_arr  = np.array(red.historial_perdida)
    mitad  = len(epocas) // 2

    ax1 = fig.add_subplot(gs[0], facecolor=BG)
    ax1.fill_between(epocas, L_arr, alpha=0.15, color=VERDE,
                     label=f"Área total = {met_int['area_total']:.4f}")
    ax1.fill_between(epocas[:mitad + 1], L_arr[:mitad + 1],
                     alpha=0.30, color=NRNJ,
                     label=f"Área 1ª mitad = {met_int['area_primera']:.4f}")
    ax1.plot(epocas, L_arr, color=VERDE, lw=2.5, label="Error MSE")
    ax1.axvline(mitad, color=AMAR, ls="--", lw=1.5, alpha=0.7,
                label="Mitad del entrenamiento")
    ax1.text(
        0.97, 0.96,
        f"∫ L(t) dt = {met_int['area_total']:.4f}\n"
        f"Área 2ª mitad = {met_int['area_segunda']:.4f}\n"
        f"τ = {met_int['tau']*100:.1f}%  (conv.)\n"
        f"Reducción: {met_int['reduccion_pct']:.1f}%",
        transform=ax1.transAxes, color=AMAR, fontsize=8.5,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#21262d",
                  edgecolor=AMAR, alpha=0.9)
    )
    ax1.set_title("Curva de Error  +  Integral del Trapecio\n" + r"$W_{total} = \int_0^{150} L(t)\,dt$",
                  color="white", fontsize=10)
    ax1.set_xlabel("Época de entrenamiento", color="gray")
    ax1.set_ylabel("Error MSE", color="gray")
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.tick_params(colors="gray")
    for sp in ax1.spines.values():
        sp.set_edgecolor(GRIS)

    errores_recon = red.calcular_error_reconstruccion(X)
    umbral = errores_recon.mean() + 2 * errores_recon.std()
    anomalas = errores_recon > umbral
    n_anomalas = int(anomalas.sum())
    pct_anomalas = (n_anomalas / len(X)) * 100

    ax2 = fig.add_subplot(gs[1], facecolor=BG)
    muestras_idx = np.arange(len(X))
    ax2.scatter(muestras_idx[~anomalas], errores_recon[~anomalas],
               s=30, alpha=0.6, color=AZUL, label="Normal")
    ax2.scatter(muestras_idx[anomalas], errores_recon[anomalas],
               s=50, alpha=0.8, color=ROSA, marker='x', linewidth=2,
               label="Anomalía detectada")
    ax2.axhline(umbral, color=AMAR, ls="--", lw=2.0,
                label=f"Umbral = {umbral:.4f}")
    ax2.axhline(errores_recon.mean(), color=VERDE, ls=":", lw=1.5, alpha=0.7,
                label=f"Media = {errores_recon.mean():.4f}")
    ax2.text(
        0.97, 0.96,
        f"Muestras totales: {len(X)}\n"
        f"Anómalas: {n_anomalas} ({pct_anomalas:.1f}%)\n"
        f"Error medio: {errores_recon.mean():.4f}\n"
        f"Desv.Std: {errores_recon.std():.4f}",
        transform=ax2.transAxes, color=VERDE, fontsize=8.5,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#21262d",
                  edgecolor=VERDE, alpha=0.9)
    )
    ax2.set_title("Error de Reconstrucción por Muestra\n" + r"$\mathrm{MSE}_i = \frac{1}{5}\sum(X_i - \hat{X}_i)^2$",
                  color="white", fontsize=10)
    ax2.set_xlabel("Índice de muestra", color="gray")
    ax2.set_ylabel("Error de reconstrucción", color="gray")
    ax2.legend(fontsize=7.5)
    ax2.tick_params(colors="gray")
    for sp in ax2.spines.values():
        sp.set_edgecolor(GRIS)

    ax3 = fig.add_subplot(gs[2], facecolor=BG)

    promedios_norm = X.mean(axis=0)
    nombres_sensor = ["CPU (%)", "GPU (%)", "RAM (%)", "Temp (°C)", "Disco (MB/s)"]
    promedios_real = np.array([
        promedios_norm[0] * 100,
        promedios_norm[1] * 100,
        promedios_norm[2] * 100,
        promedios_norm[3] * 80 + 20,
        (1.0 - promedios_norm[4]) * 500
    ])

    colores = [AZUL, AZUL, AZUL, NRNJ, ROSA]
    barras = ax3.bar(range(len(nombres_sensor)), promedios_real, color=colores, alpha=0.8, width=0.6)

    for i, (bar, val) in enumerate(zip(barras, promedios_real)):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 3, f'{val:.0f}',
                ha='center', va='bottom', fontsize=8, color='white')

    ax3.set_xticks(range(len(nombres_sensor)))
    ax3.set_xticklabels(nombres_sensor, rotation=15, ha='right', fontsize=9)
    ax3.set_ylabel("Valor en unidades reales", color="gray")
    ax3.set_title("Promedios de Sensores\ndurante monitoreo (120 muestras)",
                 color="white", fontsize=10)
    ax3.legend(fontsize=8)
    ax3.tick_params(colors="gray")
    for sp in ax3.spines.values():
        sp.set_edgecolor(GRIS)

    plt.tight_layout()
    ruta_carpeta = crear_carpeta_resultados()
    ruta_absoluta = os.path.join(ruta_carpeta, f"reporte_monitoreo_{timestamp}.png")
    plt.savefig(ruta_absoluta, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"  📊  Gráfica guardada: {ruta_absoluta}")
    plt.show()


# =============================================================================
#  SECCIÓN 6: MONITOREO MULTI-MUESTRA + INFERENCIA FINAL
# =============================================================================
#
#  Nueva lógica de inferencia (no supervisada):
#
#  Fase A — Recolección de 120 muestras (cada 2 segundos = ~4 minutos):
#    En cada muestra se muestran los valores en tiempo real por consola.
#    Si en una sola muestra 4 o más sensores superan el 98% de uso,
#    se emite una ALERTA INMEDIATA de recursos críticos.
#
#  Fase B — Análisis del error de reconstrucción:
#    Se calcula el vector promedio de las 120 lecturas normalizadas.
#    Se pasa al autoencoder para obtener el error de reconstrucción.
#    Si el error > umbral (media + 2*std de entrenamiento),
#    se clasifica como ANOMALÍA (posible fallo).
# =============================================================================

# Umbral a partir del cual un sensor individual se considera en zona crítica
UMBRAL_SENSOR_CRITICO = 0.98

# Número de sensores simultáneos en zona crítica para disparar alerta
SENSORES_PARA_ALERTA  = 4

# Número total de muestras a recolectar
TOTAL_MUESTRAS        = 120

# Intervalo entre muestras en segundos
INTERVALO_MUESTRAS    = 2.0

# Carpeta para almacenar resultados
CARPETA_RESULTADOS    = "resultados_monitoreo"


def crear_carpeta_resultados() -> str:
    """
    Crea la carpeta de resultados si no existe.
    Retorna la ruta absoluta de la carpeta.
    """
    ruta_script = os.path.dirname(os.path.abspath(__file__))
    ruta_carpeta = os.path.join(ruta_script, CARPETA_RESULTADOS)

    if not os.path.exists(ruta_carpeta):
        os.makedirs(ruta_carpeta)
        print(f"  📁  Carpeta creada: {ruta_carpeta}")

    return ruta_carpeta


def _barra_progreso(actual: int, total: int, ancho: int = 30) -> str:
    """
    Genera una barra de progreso ASCII.

    Ejemplo: [████████████░░░░░░░░░░░░░░░░░░]  40/120
    """
    relleno  = int(ancho * actual / total)
    vacio    = ancho - relleno
    barra    = "█" * relleno + "░" * vacio
    return f"[{barra}] {actual:>3}/{total}"


def _verificar_alerta_inmediata(sensores_raw: dict, muestra_num: int) -> bool:
    """
    Verifica si una muestra individual supera el umbral crítico en 4+ sensores.

    Lógica de evaluación por sensor:
      CPU   ≥ 98%       → crítico
      GPU   ≥ 98%       → crítico
      RAM   ≥ 98%       → crítico
      Temp  ≥ 98.4°C    → crítico  (98% del rango 20–100°C = 20 + 0.98×80)
      Disco ≤ 10 MB/s   → crítico  (disco casi detenido = peligroso)

    Retorna True si se disparó la alerta, False en caso contrario.
    """
    conteo   = 0
    detalles = []

    if sensores_raw["cpu"]   >= 98.0:
        conteo += 1
        detalles.append(f"CPU={sensores_raw['cpu']:.1f}%")

    if sensores_raw["gpu"]   >= 98.0:
        conteo += 1
        detalles.append(f"GPU={sensores_raw['gpu']:.1f}%")

    if sensores_raw["ram"]   >= 98.0:
        conteo += 1
        detalles.append(f"RAM={sensores_raw['ram']:.1f}%")

    # Temperatura: 98% del rango [20, 100] = 98.4 °C
    if sensores_raw["temp"]  >= 98.4:
        conteo += 1
        detalles.append(f"Temp={sensores_raw['temp']:.1f}°C")

    # Disco: valor bajo (≤ 10 MB/s) equivale a normalizado alto (~0.98+)
    if sensores_raw["disco"] <= 10.0:
        conteo += 1
        detalles.append(f"Disco={sensores_raw['disco']:.1f}MB/s")

    if conteo >= SENSORES_PARA_ALERTA:
        print(f"\n  {'!'*68}")
        print(f"  ⚠️  ALERTA INMEDIATA — Muestra #{muestra_num}")
        print(f"  {'!'*68}")
        print(f"  {conteo} sensores en zona crítica (≥98%): {', '.join(detalles)}")
        print(f"  USO EXCESIVO DE RECURSOS DETECTADO EN ESTE SISTEMA")
        print(f"  {'!'*68}\n")
        return True

    return False


def recolectar_muestras(n_muestras: int = TOTAL_MUESTRAS,
                        intervalo:  float = INTERVALO_MUESTRAS) -> list:
    """
    Recolecta n_muestras lecturas reales de los sensores con progreso en consola.

    Por cada muestra:
      1. Lee los 5 sensores del sistema
      2. Normaliza los valores al rango [0.01, 0.99]
      3. Muestra la lectura en tiempo real en consola
      4. Verifica si hay alerta inmediata de uso excesivo
      5. Espera `intervalo` segundos antes de la siguiente lectura

    Retorna una lista de arrays normalizados shape=(5,).
    Si los sensores no están disponibles, retorna lista vacía.
    """
    print("\n" + "=" * 68)
    print("  FASE A — RECOLECCIÓN DE MUESTRAS EN TIEMPO REAL")
    print(f"  {n_muestras} muestras · cada {intervalo:.0f}s · duración ≈"
          f" {n_muestras * intervalo / 60:.1f} min")
    print("=" * 68)

    # Verificar disponibilidad de sensores antes de empezar
    muestra_prueba = leer_sensores()
    if muestra_prueba is None:
        print("  ⚠  psutil no disponible. No se puede recolectar muestras reales.")
        return []

    print(f"\n  {'#':>4}  {'CPU':>6}  {'GPU':>6}  {'RAM':>6}"
          f"  {'Temp':>7}  {'Disco':>9}  Progreso")
    print("  " + "─" * 68)

    muestras_norm = []   # Lista de arrays normalizados acumulados
    alertas_emitidas = 0

    for i in range(1, n_muestras + 1):

        # ── Leer sensores reales ───────────────────────────────────────
        s = leer_sensores()

        if s is None:
            print(f"  {i:>4}  ⚠ Error de lectura — omitiendo muestra")
            time.sleep(intervalo)
            continue

        # ── Verificar alerta inmediata (uso excesivo) ──────────────────
        alerto = _verificar_alerta_inmediata(s, i)
        if alerto:
            alertas_emitidas += 1

        # ── Normalizar y acumular ──────────────────────────────────────
        fila_norm = normalizar_sensores(
            s["cpu"], s["gpu"], s["ram"], s["temp"], s["disco"]
        )
        muestras_norm.append(fila_norm)

        # ── Mostrar progreso en consola ────────────────────────────────
        # Indicador visual si la muestra es crítica (alerta disparada)
        indicador = "⚠" if alerto else " "

        barra = _barra_progreso(i, n_muestras)

        print(f"  {i:>4}{indicador} "
              f"  {s['cpu']:>5.1f}%"
              f"  {s['gpu']:>5.1f}%"
              f"  {s['ram']:>5.1f}%"
              f"  {s['temp']:>6.1f}°C"
              f"  {s['disco']:>7.1f}MB/s"
              f"  {barra}")

        # ── Esperar intervalo (excepto en la última muestra) ───────────
        if i < n_muestras:
            time.sleep(intervalo)

    print("  " + "─" * 68)
    print(f"  ✅ Recolección completada: {len(muestras_norm)} muestras válidas"
          f"  |  Alertas emitidas: {alertas_emitidas}")

    return muestras_norm


def inferencia_tiempo_real(muestras: list, red: RedNeuronal, timestamp: str):
    """
    Analiza el error de reconstrucción de las muestras ya recolectadas.
    """

    print("\n" + "=" * 68)
    print("  FASE B — ANÁLISIS DE ANOMALÍAS")
    print("=" * 68)

    if len(muestras) < 30:
        print("  ⚠  Muestras insuficientes (< 30). Abortando inferencia.")
        return

    matriz_muestras = np.array(muestras)
    promedio = matriz_muestras.mean(axis=0)

    error_promedio = red.calcular_error_reconstruccion(matriz_muestras)
    umbral_anomalia_entrenamiento = error_promedio.mean() + 2 * error_promedio.std()

    error_equipo = red.calcular_error_reconstruccion(promedio.reshape(1, -1))[0]

    print(f"\n  Muestras procesadas : {len(muestras)}")
    print(f"\n  {'Sensor':<10}  {'Mín':>8}  {'Máx':>8}  {'Promedio':>10}  {'Desv.Std':>10}")
    print("  " + "─" * 54)

    nombres_sensor = ["CPU (%)", "GPU (%)", "RAM (%)", "Temp (°C)", "Disco(MB/s)"]
    factores_desn  = [
        (100,   0),
        (100,   0),
        (100,   0),
        (80,   20),
        (-500, 500),
    ]

    for j, nombre in enumerate(nombres_sensor):
        col = matriz_muestras[:, j]
        if j == 4:
            col_real = (1.0 - col) * 500
        else:
            col_real = col * factores_desn[j][0] + factores_desn[j][1]

        print(f"  {nombre:<10}  "
              f"  {col_real.min():>7.1f}"
              f"  {col_real.max():>7.1f}"
              f"  {col_real.mean():>9.1f}"
              f"  {col_real.std():>9.1f}")

    print(f"\n  {'Métrica':<30} {'Valor':>20}")
    print("  " + "─" * 54)
    print(f"  Error de reconstrucción prom.: {error_promedio.mean():>20.6f}")
    print(f"  Desv.Std del error:             {error_promedio.std():>20.6f}")
    print(f"  Umbral de anomalía (μ+2σ):     {umbral_anomalia_entrenamiento:>20.6f}")
    print(f"  Error del equipo (promedio):    {error_equipo:>20.6f}")

    n_anomalas_entrenamiento = (error_promedio > umbral_anomalia_entrenamiento).sum()
    pct_anomalas = (n_anomalas_entrenamiento / len(error_promedio)) * 100

    print(f"  Muestras anómalas detectadas:   {n_anomalas_entrenamiento:>20}  ({pct_anomalas:.1f}%)")

    print("\n" + "═" * 68)
    print("  DIAGNÓSTICO FINAL DEL SISTEMA")
    print("═" * 68)

    if error_equipo > umbral_anomalia_entrenamiento:
        estado = "🔴 ANOMALÍA DETECTADA"
        accion = "Intervenir de inmediato — el equipo muestra comportamiento anómalo"
    elif error_equipo > error_promedio.mean() + 1 * error_promedio.std():
        estado = "🟡 ADVERTENCIA"
        accion = "Monitoreo adicional recomendado — aumentando error de reconstrucción"
    else:
        estado = "🟢 NORMAL"
        accion = "Operación estable — error de reconstrucción dentro de lo esperado"

    print(f"  Muestras analizadas  : {len(muestras)} lecturas en ~{len(muestras) * INTERVALO_MUESTRAS / 60:.1f} min")
    print(f"  Error de equipo      : {error_equipo:.6f}")
    print(f"  Diagnóstico          : {estado}")
    print(f"  Acción recomendada   : {accion}")
    print("═" * 68)

    print()



# =============================================================================
#  PUNTO DE ENTRADA PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    import datetime

    print("\n" + "=" * 68)
    print("  DETECCIÓN DE ANOMALÍAS EN SERVIDORES — AUTOENCODER [5→8→5]")
    print("=" * 68)

    print("\n  PASO 1: Recolectando 120 muestras reales del sistema...")
    muestras = recolectar_muestras()

    if len(muestras) < 30:
        print("  ⚠  Muestras insuficientes (< 30). Abortando.")
        print()
        exit(1)

    X = np.array(muestras)
    print(f"  ✅ {len(X)} muestras reales recolectadas")

    print("\n  PASO 2: Entrenando autoencoder [5→8→5] con 150 épocas...")
    red = RedNeuronal(eta=0.1)
    red.entrenar(X, epocas=150, tam_batch=32)
    print("  ✅ Entrenamiento completado")

    print("\n  PASO 3: Calculando métricas de convergencia (Trapecio)...")
    met_int = analizar_convergencia(red.historial_perdida)
    print("  ✅ Análisis integral completado")

    print("\n  PASO 4: Calculando métricas de anomalía...")
    errores_recon = red.calcular_error_reconstruccion(X)
    error_mean = float(errores_recon.mean())
    error_std = float(errores_recon.std())
    umbral_anomalia = error_mean + 2 * error_std
    n_anomalas = int((errores_recon > umbral_anomalia).sum())
    pct_anomalas = (n_anomalas / len(X)) * 100

    print(f"  Error promedio: {error_mean:.6f}")
    print(f"  Desv. Std:      {error_std:.6f}")
    print(f"  Umbral (μ+2σ):  {umbral_anomalia:.6f}")
    print(f"  Anómalas:       {n_anomalas} ({pct_anomalas:.1f}%)")

    print("\n  PASO 5: Mostrando resultados en consola...")

    print(f"""
  ┌─ RECOLECCIÓN DE DATOS ────────────────────────────────────┐
  │  Total de muestras     : {len(X):>6}                          │
  └───────────────────────────────────────────────────────────┘

  ┌─ MÉTRICAS DE ANOMALÍA ────────────────────────────────────┐
  │  Error de reconstrucción prom. : {error_mean:>10.6f}            │
  │  Desv.Std del error            : {error_std:>10.6f}            │
  │  Umbral de anomalía (μ+2σ)     : {umbral_anomalia:>10.6f}            │
  │  Muestras anómalas detectadas  : {n_anomalas:>6}  ({pct_anomalas:.1f}%)         │
  └───────────────────────────────────────────────────────────┘

  ┌─ ANÁLISIS DE CÁLCULO INTEGRAL (TRAPECIO) ─────────────────┐
  │  ∫ Error total         : {met_int['area_total']:>10.5f}                  │
  │  ∫ Primera mitad       : {met_int['area_primera']:>10.5f}                  │
  │  ∫ Segunda mitad       : {met_int['area_segunda']:>10.5f}                  │
  │  Tasa convergencia τ   : {met_int['tau']*100:>6.2f}%                        │
  │  Reducción del error   : {met_int['reduccion_pct']:>6.2f}%                        │
  │  Error: {met_int['perdida_inicial']:.5f}  →  {met_int['perdida_final']:.5f}                  │
  └───────────────────────────────────────────────────────────┘
""")

    print("  PASO 6: Generando visualización PNG...")
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    visualizar(red, X, met_int, timestamp)

    print("  PASO 7: Ejecutando inferencia final...")
    inferencia_tiempo_real(muestras, red, timestamp)

    print("  ✅  Ejecución completada exitosamente.\n")
