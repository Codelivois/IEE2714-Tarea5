# IEE2714 — Tarea 5: Detección de Artefactos de Streaking en QSM mediante Transformada de Hough 3D

**Autor:** Constantin Baudelet de Livois  
**Curso:** IEE2714 — Fundamentos de Procesamiento de Imágenes (2° Semestre 2026, Pontificia Universidad Católica de Chile)

## Descripción
Implementación desde cero de una Transformada de Hough tridimensional acelerada mediante FFT (`scipy.signal.fftconvolve`) para detectar automáticamente los vértices de cinco artefactos cónicos de *streaking* en imágenes de mapeo cuantitativo de susceptibilidad magnética (QSM), modelados por:

$$(x - x_0)^2 + (y - y_0)^2 = \frac{1}{2}(z - z_0)^2$$

## Estructura del repositorio
- `main.py`: Script principal que ejecuta todo el flujo de procesamiento y reproduce las cinco coordenadas detectadas.
- `src/preprocessing.py`: Filtrado pasa-altos 3D, cálculo de magnitud del gradiente Sobel 3D y normalización robusta (MAD).
- `src/hough3d.py`: Construcción del kernel 3D de doble cono, votación por convolución FFT y extracción de los 5 máximos locales mediante NMS 3D.
- `src/visualization.py`: Generación de las figuras diagnósticas y de validación geométrica.
- `data.mat`: Volumen de entrada tridimensional (`example`, dimensiones `160x160x160`).
- `requirements.txt`: Dependencias de Python requeridas.

## Instrucciones de ejecución
1. Clonar el repositorio e ingresar al directorio:

   ```bash
   git clone https://github.com/Codelivois/IEE2714-Tarea5.git
   cd IEE2714-Tarea5```

2. Instalar las dependencias:
```bash
pip install -r requirements.txt
```
3. Ejecutar el script principal:

```bash
python main.py
```
4. El programa imprime en consola las cinco posiciones detectadas (en convenciones *0-based* y *1-based*), guarda los resultados en `results/vertices.json` y genera las tres figuras de validación en `results/`.

## Resultados obtenidos
Convención de ejes: `(x, y, z) = (dim 0, dim 1, dim 2)` del arreglo `example` (`160x160x160`).

| Vértice | Índices 0-based `(x0, y0, z0)` | Índices 1-based `(x0, y0, z0)` | Refinamiento sub-vóxel (0-based) |
| :--- | :---: | :---: | :---: |
| **#1** | `(51, 101, 93)` | `(52, 102, 94)` | `(51.03, 101.01, 93.04)` |
| **#2** | `(112, 117, 78)` | `(113, 118, 79)` | `(111.95, 116.97, 78.00)` |
| **#3** | `(101, 43, 72)` | `(102, 44, 73)` | `(101.01, 43.06, 72.01)` |
| **#4** | `(62, 69, 87)` | `(63, 70, 88)` | `(62.03, 69.04, 87.06)` |
| **#5** | `(95, 41, 91)` | `(96, 42, 92)` | `(94.90, 41.02, 90.75)` |
