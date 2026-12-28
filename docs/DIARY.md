# FeltDiffusion — Diario de desarrollo

**Autor del proyecto:** Nil Masalles Domènech  
**Objetivo:** construir un motor generativo de fotografía a ilustración Felt-tip Marker especializado, optimizado para iPhone, con una aplicación familiar local y de pago único. En paralelo, aprender difusión, fine-tuning, evaluación, compresión y deployment móvil con evidencia objetiva.

El registro separa ideas, hipótesis, código y resultados medidos. Puede compartirse una vez revisado; no incluye fotografías personales ni credenciales.

## 2026-12-28 · Entrada 001 — De la idea al primer experimento

**Pregunta:** ¿puede un modelo local reinterpretar fotos de forma atractiva sin pagar por cada imagen?

**Decisión:** comenzar con un modelo preentrenado SD1.5 y comparar img2img convencional (DDIM) frente a una versión acelerada mediante LCM-LoRA. No entrenamos todavía. En una segunda iteración comprobaremos si la estética y conservación del contenido justifican LoRA de estilo, condicionamiento adicional o una arquitectura más moderna.

**Aprendizaje:** en la difusión latente se codifica una foto al espacio latente mediante el VAE, se añade ruido y el denoiser lo elimina con un condicionamiento de texto. Strength controla cuánto se altera; LCM-LoRA permite inferir con menos pasos. La especialización de estilo y la aceleración son dos problemas distintos.

**Qué hemos construido:** repositorio v0.1.0, comprobador de hardware, entorno Python aislado, benchmark de cuatro configuraciones sobre una foto con semilla fija, preprocesado sin deformación, CSV de métricas, manifest y cuadrícula visual, plantilla de evaluación, documentación y cinco pruebas unitarias.

**Resultado verificado en el entorno de trabajo:** 5/5 pruebas unitarias superadas con Python 3.12.16 y Pillow 13.0.0 (plan, dry-run, padding, transparencia, contact sheet). No se dispone de acelerador ni PyTorch instalado en este entorno. No se han descargado pesos, instalado el conjunto ML, ejecutado difusión ni medido latencia real. No hay un modelo propio ni una aplicación iOS todavía.

**Riesgos detectados:** el prompt no es garantía de retirar fondos; los modelos generales pueden modificar sujetos. El tamaño total y la latencia móvil siguen siendo objetivos. El soporte de LCM en el pipeline Swift de Apple no está demostrado; se probará Core ML temprano. Es necesario verificar licencias de pesos/datos antes de entrenar o distribuir.

**Siguiente paso:** confirmar chip, RAM y modelo de iPhone. Ejecutar E01 con una fotografía autorizada. Comparar imagen de entrada, cuatro ilustraciones y métricas. Si la estética es pobre, probar preprocesado/condicionamiento antes de invertir en entrenamiento. No gastar dinero hasta obtener una prueba base de inferencia.

**Coste directo hasta ahora:** 0 € en GPU, APIs y servicios adicionales.

Referencias: [SD1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5), [Diffusers](https://huggingface.co/docs/diffusers/main/using-diffusers/inference_with_lcm_lora), [Apple Core ML](https://github.com/apple-aiml-research/ml-stable-diffusion).

---

## 2026-12-28 · Entrada 002 — Entorno local y migración a GitHub

**Hardware confirmado por Nil:** Mac con Apple Silicon (ARM64), 16 GB de RAM y macOS 15.7.3. GPU disponible vía Metal/MPS. Aún no se ha confirmado el modelo de iPhone de pruebas.

**Resultado de instalación (reportado por Nil):** Python 3.11.18, PyTorch 2.7.1, Diffusers 0.35.2, Transformers 4.55.4, PEFT 0.17.1, sin conflictos de dependencias y 5/5 tests unitarios superados. El comprobador devolvió `mps: true`, `cuda: false`, `recommended_device: mps`.

**Incidencia:** al activar el entorno desde la shell, el comando `python` resolvía a un intérprete 3.9.6 sin PyTorch. El entorno creado correctamente no necesitaba reinstalarse; se recomendó invocar directamente `./.venv/bin/python`. La causa exacta de la resolución del intérprete no se ha diagnosticado.

**E01:** Nil confirma haber ejecutado el primer benchmark. Métricas e imágenes todavía pendientes de recepción y revisión; no se afirma ningún resultado de calidad ni latencia.

**Control de versiones:** GitHub será la fuente de referencia de código y documentación (nilmd/felt-diffusion). La copia local se sincroniza mediante Git. Seguiremos un flujo híbrido: commits ordinarios y revisión de cambios mayores según acordemos. La versión inicial no incluye las fotografías ni las salidas locales.

**Siguiente paso:** revisar los outputs reales y decidir E02 a partir de evidencia.

---

## 2026-12-28 · Entrada 003 — E01 ejecutado: inferencia local, problema numérico pendiente

**Evidencia:** métricas CSV y manifest entregados por Nil; ejecución en MPS, FP16, 512×512, seed 42. CPU no utilizada como dispositivo de inferencia principal. Descarga/carga inicial: 341,55 s; descarga/carga de LCM: 30,733 s (no son latencia por imagen). Prompt: 48 tokens de un máximo de 77, sin truncación. La cuadrícula contenía solo la entrada; las cuatro salidas fueron rechazadas y no se guardaron.

| Método | Strength | Pasos efectivos | Tiempo total (s) | Resultado |
|---|---:|---:|---:|---|
| DDIM | 0,65 | 15 | 26,526 | Rechazado |
| DDIM | 0,85 | 20 | 16,212 | Rechazado |
| LCM | 0,65 | 5 | 10,074 | Rechazado |
| LCM | 0,85 | 6 | 3,809 | Rechazado |

**Conclusión:** hemos validado que el pipeline y los adaptadores se ejecutan localmente con MPS. No hay ninguna imagen válida que permita juzgar calidad, ni una comparación robusta de latencia: primera ejecución de cada método, calentamiento y resultados rechazados. El indicador de seguridad no prueba que una entrada legítima fuera inapropiada; la advertencia de conversión de valores inválidos es compatible con NaN/Inf en algún tensor, pero no identifica el origen. Solo el primer caso emitió visiblemente el warning de cast; no sabemos si los demás compartieron el mismo fallo.

**Decisión:** v0.1.1 incorpora precisión FP32 de cálculo por defecto para MPS, reutilizando el checkpoint FP16 de almacenamiento, y un modo diagnóstico para encoder/decoder VAE y pasos de denoising. El filtro sigue activo; cualquier fallo numérico, rechazo de seguridad o ausencia de decisión se registra sin guardar la imagen. Añadimos pruebas unitarias de clasificación, diagnóstico y selección de precisión. El cambio no se ha probado aún con PyTorch/MPS en el equipo de Nil.

**Validación de código en el entorno de trabajo:** 9/9 tests unitarios superados (sin PyTorch). No se publica fotografía de entrada, su hash, ni las salidas.

**Siguiente paso:** E01b — ejecutar solo DDIM, strength 0,65, FP32 y diagnósticos, con una fotografía de control inocua sin personas identificables y pesos cacheados. Si funciona, volver a comparar DDIM y LCM en la misma foto. Las medidas instrumentadas no se tomarán como latencia de producción. Si no funciona, localizar primera etapa numérica no finita o distinguir un rechazo de seguridad, y planificar el siguiente diagnóstico. No variar semillas para eludir un rechazo de seguridad.

**Coste adicional directo:** 0 € en API/GPU cloud.

---

## 2026-12-28 · Entrada 004 — Primera generación válida; E02 preparado

**Resultado E01b:** SD1.5, DDIM, MPS/FP32 con checkpoint FP16 cacheado; foto neutral de un objeto, seed 42, 512×512; 24 pasos solicitados, 15 efectivos, strength 0,65, guidance 7, diagnóstico activo. Manifest y CSV confirman 1 éxito, 0 errores numéricos, 0 rechazos de seguridad. Latencia 24,734 s; carga desde caché 9,917 s. Prompt 48/77 tokens. No se descargaron pesos nuevos.

**Lectura técnica:** se ha validado una inferencia real con éxito en Mac Apple Silicon. Como hemos cambiado a la vez la foto y la precisión, no podemos atribuir causalmente el fallo anterior solo a FP16. FP32 queda como baseline estable para este equipo; LCM FP32 aún no está verificado.

**Lectura visual:** el resultado conserva la taza y el café, pero pierde el asa y mantiene mesa, pared, luz y perspectiva casi fotográficas. No cumple la dirección artística Felt-tip ni el aislamiento del sujeto. Evaluación provisional del asistente: estilo 1/5, fidelidad 3/5, aislamiento 1/5, miniatura 3/5; son puntuaciones cualitativas sobre un caso, no métricas de rendimiento general.

**Decisión:** E02 compara, en la misma foto y seed, el prompt genérico frente a uno anclado al sujeto, e incrementa strength para comprobar el compromiso entre estilización y fidelidad. 3 casos por scheduler (DDIM/LCM): base 0,85; subject 0,85; subject 0,95. No cambia la guidance de cada método ni el negative prompt DDIM. Se mantiene la comprobación de seguridad. Esta prueba es exploratoria; si no demuestra mejora artística suficiente, probar segmentación y orientar el siguiente esfuerzo a LoRA propio, sin perder tiempo refinando prompts a ciegas.

**Desarrollo v0.1.2:** nuevas opciones `--experiment E02` y `--subject`, perfiles de prompt y control de longitud del texto. 12/12 tests unitarios superados sin PyTorch. No se ha ejecutado E02 en GPU en el entorno de desarrollo. No se publica fotografía, hash ni resultados gráficos.

**Siguiente paso:** ejecutar E02 en el Mac con la misma foto de control, revisar los seis resultados, y seleccionar el siguiente camino (LoRA o segmentación + LoRA; considerar otro modelo si la pérdida de contenido es grave). Coste adicional de GPU/API: 0 €.

---

## 2026-12-28 · Entrada 005 — E02 parcial y corrección de carga LCM offline

**Evidencia:** output del terminal reportado por Nil. MPS/FP32, misma foto de control, seed 42, diagnósticos desactivados.

| Método | Perfil | Strength | Pasos efectivos | Tiempo (s) | Estado |
|---|---|---:|---:|---:|---|
| DDIM | base | 0,85 | 20 | 21,468 | Rechazo de seguridad |
| DDIM | subject | 0,85 | 20 | 25,901 | Éxito |
| DDIM | subject | 0,95 | 22 | 24,362 | Éxito |

Las tres configuraciones LCM no llegaron a ejecutarse. Las imágenes DDIM exitosas aún no se han revisado; no inferimos mejora artística solo por un resultado válido.

**Incidencia:** Diffusers 0.35.2 requiere especificar `weight_name` en la llamada a `load_lora_weights` con `local_files_only=True`. E01 previamente descargó `pytorch_lora_weights.safetensors`; v0.1.3 indica ese nombre explícitamente. También guarda conteos y revisión de resultados parciales en el manifest si una etapa posterior falla. No se modifica la comprobación de seguridad ni se vuelve a intentar el caso rechazado.

**Validación:** 14/14 tests unitarios superados en el entorno de desarrollo, incluyendo comprobación mock de parámetros offline y persistencia de casos parciales. La carga efectiva del adaptador con el cambio necesita ejecutarse en el Mac.

**Siguiente paso:** conservar el run DDIM; ejecutar solo `--mode lcm` con foto, semilla, prompt y precisión iguales. Revisar ambas cuadrículas, con cautela al comparar tiempos de runs separados. Coste adicional de GPU/API: 0 €.

---

## 2026-12-28 · Entrada 006 — E02 completo: velocidad validada, identidad no

**Evidencia:** ambos manifests confirman la misma entrada, misma semilla, prompts, resolución 512×512, FP32 en MPS y diagnósticos desactivados; DDIM y LCM ejecutados en runs separados. LCM se cargó desde caché (0,811 s) tras corregir el nombre de pesos.

| Método | Perfil | Strength | Pasos | Tiempo (s) | Observación visual |
|---|---|---:|---:|---:|---|
| DDIM | base | 0,85 | 20 | 21,468 | Rechazo; sin imagen |
| DDIM | subject | 0,85 | 20 | 25,901 | Foto, taza sin asa, mano y platillo inventados |
| DDIM | subject | 0,95 | 22 | 24,362 | Taza plana con asa, mano y platillo inventados |
| LCM | base | 0,85 | 6 | 10,400 | Sustituye taza por figura gráfica y mano |
| LCM | subject | 0,85 | 6 | 6,796 | Taza reconocible y asa, añade platillo, fondo oscuro |
| LCM | subject | 0,95 | 7 | 5,325 | Pictograma blanco, vapor y lápices inventados, fondo oscuro |

**Conclusiones:** 5/6 salidas técnicamente válidas; 0/6 cumplen la dirección artística y la fidelidad exigidas. Para el prompt de sujeto, LCM fue aproximadamente 3,81× más rápido a 0,85 y 4,57× a 0,95 frente a DDIM en estos runs, sin comparación robusta de latencia por falta de repeticiones/calentamiento equivalente. Esto no es una medición de iPhone. El prompt genérico con strength alto puede perder completamente el sujeto; el específico ayuda con su categoría pero no garantiza su identidad, contexto ni estilo. A 0,95 mayor simplificación cuesta fidelidad y aparecen elementos nuevos. LCM subject 0,85 es el compromiso más reconocible de E02, no un candidato comercial.

**Decisión:** parar la búsqueda de prompts. Frente a la tarea de eliminación de fondo y fidelidad, en E02FG probaremos un preprocesado controlable y nativo (Vision), antes de entrenar. Dos casos LCM con el mismo prompt de sujeto, strength 0,65/0,85, sobre un PNG transparente centrado al 72% del canvas. El caso 0,85 puede compararse con E02 raw, teniendo en cuenta que cambia el recorte además del fondo. La etapa de segmentación es medible por separado y no implica que el modelo genere un fondo blanco garantizado. Más adelante contemplar máscara y condicionamiento estructural; un LoRA de estilo por sí solo no garantiza conservar el sujeto.

**Desarrollo v0.1.4:** herramienta Swift con `VNGenerateForegroundInstanceMaskRequest`, selección opcional de instancias, PNG transparente, preprocesado Python y benchmark E02FG. 17/17 tests unitarios Python superados. El entorno Linux no tiene Swift/Apple Vision; el script no se ha compilado ni ejecutado aún y E02FG necesita probarse en el Mac. No se publica ninguna imagen ni el hash de la foto.

**Fuentes:** [Apple Vision foreground request](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest), [generateMaskedImage](https://developer.apple.com/documentation/vision/vninstancemaskobservation/generatemaskedimage(ofinstances:from:croppedtoinstancesextent:)).

**Siguiente paso:** validar extracción de taza y asa y dos resultados. Después, iniciar la preparación del dataset de estilo autorizado; decidir si entrenamiento de estilo debe acompañarse de condicionamiento de imagen. No usar imágenes generadas por OpenAI como dataset sin revisar condiciones y derechos.

**Coste adicional directo:** 0 € en GPU/API.

---

## 2026-12-28 · Entrada 007 — E02FG: aislamiento funcional; comienza el dataset

**Evidencia:** input normalizado y dos outputs entregados por Nil con manifest/CSV. LCM/MPS FP32, 512×512, seed 42, prompt específico, foreground=true, fill 72%. 2/2 salidas válidas sin errores numéricos ni rechazos. Carga desde caché: 9,635 s; adaptador: 0,754 s. La latencia de extracción Vision no se ha aportado por separado; no afirmamos que el script nativo se haya ejecutado hasta recibir su output, aunque se confirma que el PNG preprocesado y el benchmark han funcionado.

| Método | Strength | Pasos efectivos | Tiempo (s) | Observación visual |
|---|---:|---:|---:|---|
| LCM | 0,65 | 5 | 7,893 | Taza reconocible y aislada; sombreado digital, asa abierta/reinterpretada |
| LCM | 0,85 | 6 | 6,053 | Taza reconocible, asa cerrada y fondo blanco; líneas/gradientes ajenos al estilo |

Frente a E02 raw, ya no aparecen mesa, pared, platillo, mano o lápices en estos dos outputs. El preprocesado modifica conjuntamente fondo, tamaño y encuadre; no aísla el efecto exclusivo de segmentación. El resultado 0,65 conserva más del contorno original, 0,85 simplifica y reconstruye ciertos elementos. Ninguno tiene la textura y color de rotuladores requerida.

**Decisión:** mantenemos Vision/cutout como candidato de preprocesado, y LCM 0,65/0,85 como configuraciones de evaluación. Pasamos a E04a antes de escalar la prueba móvil E03: el primer LoRA artístico permitirá decidir qué modelo vale la pena convertir a Core ML. No afirmar que un LoRA de estilo resuelva la edición semántica; evaluar luego sobre fotografías separadas.

**Dataset:** 48 ilustraciones planificadas, 40 train/8 validation, captions con trigger feltdoodle, categorías variadas y grupos separados. Son prompts y estructura, no imágenes; se requiere origen/autoría, autorización de entrenamiento y revisión manual. No empleamos outputs de OpenAI ni DOOD. BFL requiere licencia de datos sintéticos para entrenar con outputs FLUX; no lo asumimos como fuente autorizada. Candidato docente Qwen (pesos Apache 2.0) pendiente de condiciones específicas y decisión de infraestructura; alternativa arte original/encargado con derechos.

**Código v0.1.5:** dataset init/validate/build; auditoría de nombres, hashes, split, grupos y procedencia declarada. Entrenador experimental SD1.5/PEFT rank 8 con cache de latentes/CLIP, entrenamiento UNet congelado salvo LoRA, FP32 y batch 1, loss, manifest y checkpoints. 22/22 tests unitarios pasan sin PyTorch. No hay dataset de imágenes ni inferencia/entrenamiento LoRA real en esta versión; hardware MPS training de 16 GB pendiente.

**Siguiente paso:** inicializar manifest y decidir fuente de las 48 imágenes antes de contratar GPU. Smoke test con material autorizado, luego entrenamiento piloto 400 pasos y comparación LoRA con/sin LCM. No se publica foto/hash/imagenes ni se paga servicio alguno.

**Coste adicional directo:** 0 € en GPU/API.

---

## Próxima entrada (pendiente de evidencia) — E04a dataset y training

- Equipo y entorno:
- Fecha, commit y modelos:
- Entrada autorizada:
- Resultados visuales:
- Latencias:
- Evaluación humana:
- Qué ha fallado:
- Qué hemos aprendido:
- Decisión y siguiente prueba:
- Coste:
