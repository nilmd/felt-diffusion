# Felt-tip Style LoRA — E04a

## Alcance

E02FG demostró que separar el sujeto preserva el entorno blanco y mejora la fidelidad, pero la estética sigue siendo sombreado digital. Entrenaremos **un adaptador de estilo** para Stable Diffusion 1.5. No es un modelo de edición condicionado: aprende a dibujar determinados contenidos en nuestro estilo, pero no aprende por sí mismo la correspondencia exacta foto → dibujo. Conservaremos el condicionamiento image-to-image y Vision durante la evaluación, y si falla la identidad, añadiremos condicionamiento estructural/pares.

## Dataset piloto (40 train, 8 validation)

`configs/dataset_plan.csv` define 48 sujetos distintos repartidos entre objetos, comida, animales, vida cotidiana y lugares. No contiene ilustraciones; son un plan y prompts originales. El conjunto de validación se excluye del entrenamiento; la foto de la taza es un caso externo de image-to-image. Este piloto evita fotografías identificables de menores. Tras validar el concepto, ampliar a grupos familiares y escenas complejas con procedencia y derechos adecuados.

Un estilo consistente es más importante que la cantidad. Criterios de aprobación manual:
1. Rotulador auténtico: trazos visibles, superpuestos, irregularidades de tinta y colores vivos; no textura de ceras.
2. Una viñeta simple aislada sobre blanco, sin escenas completas ni palabras inventadas.
3. Contenido reconocible, proporciones razonables y sin artefactos graves.
4. Motivos variados, no múltiples versiones del mismo ejemplo cruzando splits.
5. Autorización explícita de entrenamiento y explotación del arte o del modelo docente, documentada por imagen. No inferir del mero hecho de poder usar comercialmente una imagen que se permite entrenar otro modelo.

**Fuentes:** dibujos originales propios o encargados con permiso de entrenamiento; alternativamente generación local con modelo docente cuya licencia y condiciones permitan expresamente nuestro uso. No usar activos de DOOD ni outputs de OpenAI como dataset por defecto. BFL indica que entrenar con outputs de FLUX requiere licencia de datos sintéticos: https://help.bfl.ai/articles/9272590838 . Qwen-Image-Edit tiene pesos Apache 2.0 (https://huggingface.co/Qwen/Qwen-Image-Edit), pero antes de usarlo como docente hay que comprobar condiciones específicas de los resultados, componentes y servicio de ejecución; no se ha seleccionado todavía una fuente. No se ha incurrido en costes.

## Inicializar

Desde el repo:

```bash
./.venv/bin/python -m feltdiffusion.dataset init
```

Crea `datasets/felt_v1/manifest.csv` y `raw/` (ignorados por Git). Cada fila tiene ID, split, grupo, nombre de archivo, caption con el trigger `feltdoodle`, prompt para generar/dirigir la ilustración, fuente, derechos y estado pendiente. El trigger es una secuencia BPE normal que el LoRA asociará al estilo: no añadimos token ni entrenamos el text encoder.

Guarda la ilustración autorizada en `raw/<filename>`. Solo tras inspeccionarla y confirmar derechos completa `source_type` (`own_original`, `licensed_original` o `authorized_model_output`), `source_uri` (procedencia concreta, modelo y revisión si procede), `rights_evidence` (enlace/registro de autorización) y `review_status=approved`. La validación no es una verificación jurídica ni semántica automatizada.

```bash
./.venv/bin/python -m feltdiffusion.dataset validate
./.venv/bin/python -m feltdiffusion.dataset build
```

Por defecto exige ≥32 train y ≥8 validation. Para un smoke test temprano: pasar `--min-train 12 --min-validation 4` a ambos comandos. No sobrescribe manifests ni datasets preparados. Comprueba nombres de archivo, procedencia declarada, canal de split, duplicados exactos (original y normalizado), resolución mínima 256 y grupos sin fugas. No detecta automáticamente duplicados visualmente aproximados: se revisan manualmente. Exporta PNG 512×512 sin EXIF, captions JSONL para ImageFolder y audit manifest con hashes. No publicar los datos ni hashes privados.

## Entrenamiento piloto (cuando el dataset esté listo)

El entrenador experimental utiliza Python/PyTorch/Diffusers/PEFT actuales del proyecto; congela VAE, CLIP y pesos originales de UNet, precalcula latentes (media posterior) y embeddings en caché RAM, entrena adaptadores de atención con rank 8, batch 1, LR 1e-4, ruido aleatorio DDPM y MSE. Guardia de finitud y gradient clipping. Guarda `loss.csv`, manifest y pesos Diffusers safetensors, con checkpoints periódicos.

Primero revisamos configuración sin GPU:
```bash
./.venv/bin/python -m feltdiffusion.train_lora --dry-run
```

Smoke test de una actualización a 256×256 en Mac (FP32):
```bash
./.venv/bin/python -m feltdiffusion.train_lora --device mps --steps 1 --max-train 4 --resolution 256 --out models/smoke_001
```

Esto descarga los pesos FP32 de entrenamiento — distintos del checkpoint FP16 cacheado de inferencia. No usar todavía `--offline` salvo que los pesos FP32 ya estén cacheados. No reutiliza el adaptador LCM como entrenamiento: el LoRA de estilo se aprende sobre el modelo base. MPS es experimental y FP32 puede superar la memoria del Mac de 16 GB; no asumir que por funcionar inferencia también funciona entrenamiento. Si falla, no fuerces recursos; recomendamos una GPU CUDA de 24 GB como punto de partida para el entrenamiento 512, pendiente de benchmark.

Con datos suficientes y entorno GPU validado:
```bash
./.venv/bin/python -m feltdiffusion.train_lora --device cuda --steps 400 --rank 8 --resolution 512 --out models/felt_style_v1
```

No exige usar 400 pasos como definitivo. 40 muestras y 400 actualizaciones equivalen aproximadamente a 10 pasadas completas (batch 1); checkpoints cada 100 para comparar condición artística y sobreajuste. No comparar loss entre configuraciones sin control ni interpretarlo como calidad visual. La validación de imágenes con el LoRA será siguiente experimento, incorporando el adapter de estilo en el pipeline junto a LCM, score humano y holdout de fotografías. No se ha probado la inferencia combinada ni el entrenamiento en ML real. Los checkpoints actuales guardan pesos del adaptador, no estado del optimizador para reanudación exacta.

## Derechos y despliegue

No subir data/modelos a GitHub público. Mantener el modelo base y LoRA con las licencias y avisos que correspondan; revisar soporte de conversión a Core ML y licencia comercial antes de distribuir. El objetivo móvil sigue pendiente. En R&D se valida el LoRA primero y se hace prueba temprana de Core ML antes de escalar.
