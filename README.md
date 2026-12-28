# FeltDiffusion — v0.1.5

Proyecto independiente de Nil Masalles. Objetivo: transformar fotografías en pequeñas ilustraciones de rotulador de colores, sin fondo, con inferencia local en iPhone. Primero el motor; después la aplicación familiar de pago único.

**Estado:** E01b validó una generación local MPS/FP32. La calidad todavía es fotográfica, no Felt-tip. E02 completado (5 de 6 salidas válidas); LCM FP32 tarda 5,3–10,4 s en este Mac, pero ningún resultado cumple la estética. E02FG completado: extracción/reencuadre mejora identidad y fondo, pero no logra el rotulador. E04a preparado para dataset y LoRA propio. El repositorio no incluye pesos, fotografías personales ni un modelo entrenado.

## Arranque rápido (Apple Silicon)

Requisitos: Mac con Apple Silicon, Python 3.11 o 3.12 nativo arm64, conexión para instalar paquetes/modelos y espacio libre (recomendamos reservar 15 GB). Para Intel o un Mac sin memoria suficiente, consultar antes de instalar; usaremos una máquina con GPU NVIDIA para la prueba si procede.

1. Descomprime este ZIP y abre Terminal en la carpeta FeltDiffusion.
2. Comprueba el equipo:

```bash
python3 -m feltdiffusion.doctor
```

3. Si Python es 3.11/3.12 y el equipo es compatible:

```bash
bash bootstrap.sh
source .venv/bin/activate
```

Si tienes otro Python, indica su ruta: `PYTHON=python3.11 bash bootstrap.sh`. No usa ni modifica Conda, ni instala paquetes en el Python global. Si no tienes esa versión o la terminal es Intel/Rosetta, pásame la salida de doctor y adaptaremos los comandos.

4. Copia una foto propia, preferiblemente sin menores identificables para esta primera prueba, a `inputs/photo.jpg` (también se admiten PNG o WEBP; ajusta la ruta).
5. Ejecuta las cuatro configuraciones:

```bash
python -m feltdiffusion.benchmark --input inputs/photo.jpg
```

Primera descarga: varios GB. La duración real depende de hardware y conexión. En cada transformación la fotografía se procesa localmente; no se envía al Hub. El Hub solo sirve los pesos. No se solicitan claves de API. Si aparece un error, no cambies versiones a ciegas: envíame el mensaje completo.

6. Abre `runs/E01_<fecha>/comparison.png`. En macOS puedes usar Finder para localizar los resultados. Pásame la cuadrícula, `metrics.csv`, `manifest.json` y la salida de doctor. No compartas fotos sensibles; puedes usar fotos de prueba no identificables.
7. Tras la primera ejecución, puedes repetir sin descargar pesos con `--offline`.

## E01b — diagnóstico numérico (v0.1.1)

Si E01 devolvió imágenes negras, valores no finitos o avisos del filtro, **no desactives el filtro**. Usa una fotografía de control no sensible (p. ej., una taza o un juguete sin personas identificables) copiada a `inputs/control.jpg`. Ejecuta solo un caso:

```bash
./.venv/bin/python -m feltdiffusion.benchmark --input inputs/control.jpg --mode standard --strength 0.65 --precision fp32 --diagnostics --offline
```

MPS ahora usa FP32 por defecto; conserva el checkpoint FP16 cacheado para no volver a descargar los pesos. Los cálculos de diagnóstico inspeccionan tensores y pueden añadir latencia. Un error numérico o un resultado rechazado se registra sin exportar la imagen. Si el primer caso funciona, repetiremos DDIM y LCM y, después, mediremos con diagnósticos desactivados. Si hay un error de memoria, detén la prueba y comparte el mensaje: no fuerces recursos.

## E02 — Prompt y strength (v0.1.2)

Mantén la misma foto de control de E01b. Si es la taza blanca de café, ejecuta:

```bash
./.venv/bin/python -m feltdiffusion.benchmark --experiment E02 --input inputs/control.jpg \
  --subject "white ceramic coffee cup with a curved handle, filled with coffee" --precision fp32 --offline
```

Se generan seis casos (tres DDIM y tres LCM): prompt base y prompt que nombra el contenido a strength 0,85, y prompt de contenido a 0,95. La semilla, resolución, imagen, negative prompt DDIM y parámetros de cada método se mantienen. El aumento de strength puede afectar la fidelidad; es una prueba de calidad, no una optimización definitiva. Sin diagnósticos por defecto para no añadir sincronizaciones. Se registra el perfil en el CSV y el prompt exacto en el manifest.

Comparar los seis resultados; valorar técnica de rotulador, reconocimiento del objeto (incluida su asa), aislamiento, miniatura y tiempo. LCM FP32 todavía no se ha verificado. No evaluar latencias de producción con una sola repetición. Si el prompt no es suficiente, avanzar a segmentación y LoRA de estilo en lugar de iterar indefinidamente sobre prompts.

### Recuperación E02 si DDIM ya se ejecutó (v0.1.3)

Diffusers requiere el nombre exacto de los pesos LoRA en modo offline. Se especifica `pytorch_lora_weights.safetensors`; si ya está en caché no hay que descargarlo de nuevo. No repitas DDIM. Continúa con:

```bash
./.venv/bin/python -m feltdiffusion.benchmark --experiment E02 --input inputs/control.jpg \
  --subject "white ceramic coffee cup with a curved handle, filled with coffee" \
  --precision fp32 --mode lcm --offline
```

Conserva ambas carpetas de resultados (la anterior DDIM y la nueva LCM); la comparación de calidad utiliza la misma foto, texto, intensidad y semilla. Las latencias de runs separados requieren cautela. Los casos guardados sobreviven a errores posteriores y las métricas parciales se recogen en el manifest.

## E02FG — Aislar el sujeto antes de difundir (v0.1.4)

En macOS 14+ con Swift disponible, extrae el primer plano con Apple Vision. No requiere instalar paquetes ni descargar modelos para segmentación:

```bash
swift scripts/foreground.swift inputs/control.jpg inputs/control_foreground.png
```

Abre el PNG y comprueba que conserva el objeto entero (por ejemplo, taza y asa). Si detecta más de una instancia, imprime los índices y permite elegir un subconjunto con un tercer argumento, p. ej. `1`. No sobrescribe archivos existentes. Si el script no compila o la máscara no es útil, reporta el error; puedes usar la acción nativa de Finder «Eliminar fondo» como alternativa y guardar el PNG transparente con el mismo nombre.

```bash
./.venv/bin/python -m feltdiffusion.benchmark --experiment E02FG \
  --input inputs/control_foreground.png --foreground \
  --subject "white ceramic coffee cup with a curved handle, filled with coffee" \
  --precision fp32 --mode lcm --offline
```

El preprocesador verifica un canal alfa no trivial, recorta el área visible y centra el sujeto sobre blanco ocupando aproximadamente el 72% del lado mayor. Ejecuta dos intensidades (0,65 y 0,85), respecto al 0,85 de E02 se mantiene igual el modelo, semilla, prompt y parámetros LCM. El recorte/reencuadre también cambia, por lo que estamos evaluando el preprocesado completo, no solo el efecto de eliminar fondo. Vision se ejecuta aparte: su tiempo no está incluido en la latencia de difusión. La capa de seguridad sigue activa.

El script Swift está escrito contra la API oficial de Vision y no ha sido compilado en el entorno Linux. Las pruebas Python de recorte/validación sí han pasado.

## E04a — preparar el primer LoRA artístico (v0.1.5)

```bash
./.venv/bin/python -m feltdiffusion.dataset init
```

Crea un plan privado de 48 ilustraciones (40 train, 8 validation) con captions y prompts. **No son imágenes ya generadas.** Antes de entrenar hay que adquirir/crear y revisar ilustraciones con derechos adecuados. Véase [guía de dataset y entrenamiento](docs/TRAINING.md) para instrucciones, licencia, validación, smoke test y entrenamiento.

## Opciones
- `--dry-run`: verifica imagen y plan sin PyTorch ni descarga (requiere Pillow).
- `--mode lcm`: solo las dos configuraciones rápidas.
- `--strength 0.65` o `--strength 0.85`: limita el benchmark a una fuerza de transformación.
- `--precision auto|fp32|fp16`: precisión de cálculo; MPS/CPU auto usa FP32 y CUDA usa FP16.
- `--diagnostics`: comprueba valores no finitos en el encoder y decoder VAE y cada paso del denoising.
- `--repeat 3`: medir repetibilidad con misma semilla; descartar primera medida por calentamiento al calcular latencia.
- `--device mps`: Apple Silicon. `--device cuda`: NVIDIA. CPU requiere `--allow-cpu` explícito, puede ser muy lento.
- `--seed 123`: explorar variabilidad. La misma semilla no implica igualdad entre hardware/schedulers.
- `--offline`: solo caché ya descargada; no confundir con una primera instalación offline.

## Estructura
- `docs/ROADMAP.md`: fases, condiciones de avance y responsabilidades.
- `docs/TECHNICAL.md`: arquitectura, decisiones, criterios y referencias.
- `docs/DIARY.md`: diario de desarrollo (instantánea incluida en este ZIP; el diario separado es el registro vivo).
- `docs/DATA_POLICY.md`: procedencia de datos y licencias.
- `feltdiffusion/`: preprocesado, prompt, hardware y benchmark.
- `tests/`: pruebas unitarias sin modelos.
- `inputs/`, `runs/`: privados, ignorados por Git. No publicar por defecto.

Validación en el entorno de desarrollo: las 22 pruebas unitarias pasan. Nil ha confirmado la instalación y una inferencia DDIM/MPS FP32 real en su Mac. E02 y E02FG se ejecutaron en el Mac; el entrenamiento LoRA todavía no se ha ejecutado. El resultado segmentado demuestra el preprocesado, no mide por separado latencia de Vision. Este entorno de desarrollo no tiene PyTorch ni GPU.

No se necesita pagar por entrenamiento, contratar servidor, abrir una cuenta de desarrollador de Apple ni programar la interfaz iOS para E01.
