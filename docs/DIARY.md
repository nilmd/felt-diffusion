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

## Próxima entrada (pendiente de evidencia) — E01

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
