# Diseño técnico — v0.1

## Tarea
Imagen RGB → vignette de rotulador de punta de fieltro. Colores vivos, trazos de tinta superpuestos, contornos casi ausentes, rostros mínimos, sin escena rectangular. Preservar sujetos, postura, ropa, accesorios y contexto esencial. La eliminación de fondo **no está implementada** en E01: se pide por prompt y se evaluará; si falla, segmentación guiada o edición condicionada.

## Decisión E00
Baseline Stable Diffusion 1.5, por madurez y soporte de img2img/Core ML. No es una selección de producción. LCM-LoRA acelera el denoising; un LoRA de estilo posterior personaliza el resultado. No son equivalentes, pueden combinarse, pero hay que medir la interacción. No entrenaremos un modelo fundacional. La prioridad es conseguir una prueba de calidad y portabilidad antes de preparar un gran dataset.

## E01: experimento comparativo
Fotografía normalizada a 512×512 sin deformarla; el padding blanco conserva la relación de aspecto. Semilla 42. El prompt se abrevia para el encoder CLIP de SD1.5, sin inyectar una referencia visual ni usar un prompt de miles de tokens. Se mide el número real de tokens. Control de seguridad del pipeline permanece activo.
 
| Método | Pasos solicitados | Strength | Guidance |
|---|---:|---:|---:|
| DDIM | 24 | 0.65 | 7 |
| DDIM | 24 | 0.85 | 7 |
| LCM | 8 | 0.65 | 1 |
| LCM | 8 | 0.85 | 1 |

Strength indica cuánto se modifica la imagen: alto puede simplificar bien pero perder identidad. En img2img el pipeline suele ejecutar menos pasos que los solicitados según strength; registramos los callbacks reales. DDIM usa negative prompt; LCM guidance=1 no emplea CFG del mismo modo. Se comparan configuraciones prácticas, no un aislamiento puro de la variable scheduler.

**Latencia**: incluye encode, denoising, decode y safety check con pesos cargados; sincroniza el acelerador. Se registra por separado la carga de pesos/adaptador. E01 con repeat=1 no distingue bien warm/cold; repetir con 3 tras obtener resultados funcionales. No extrapolar tiempos Mac a iPhone.

**Salida**: input normalizado, imágenes PNG, contact sheet, métricas CSV, manifest con versions/device/prompt/seed y review.csv para la valoración humana. El modelo usa revisión main; para la siguiente fase se fijarán commits exactos de los modelos y un lockfile real obtenido de una instalación exitosa. Resultados no garantizados iguales entre dispositivos. No se distribuyen pesos.

## Evaluación humana (1 a 5)
- Estilo (40%): ¿parece rotulador, con trazos visibles y colores vivos?
- Fidelidad (30%): ¿se conservan sujetos, número, gestos y accesorios?
- Aislamiento (20%): ¿desaparece el fondo irrelevante sin borrar el motivo?
- Miniatura (10%): ¿se reconoce con un icono de unos 64 px?

1 = falla, 3 = parcialmente, 5 = excelente. Una imagen con personas extra o elementos esenciales perdidos no pasa por mucho que su media sea alta. La latencia, memoria y tamaño se comparan por separado. Un resultado pobre de E01 no prueba que difusión no sea viable.

## Riesgos: Core ML pronto
El proyecto Apple ofrece conversión de VAE encoder para image-to-image. No damos por hecho que la integración Swift soporte el scheduler LCM usado en Python: el repositorio oficial consultado no lo documenta explícitamente. En E03 probaremos export/conversion y scheduler; si no está disponible, tocará portar LCMScheduler y verificar resultados con un ensayo de paridad o usar otro método compatible. Cuantizar solo después de comprobar modelo sin comprimir. Se considerará precalcular condicionamiento fijo si las pruebas demuestran que podemos omitir text encoder sin pérdida de contenido.

## Fuentes primarias consultadas 2026-12-28
- Stable Diffusion 1.5 model card: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- LCM-LoRA SD1.5: https://huggingface.co/latent-consistency/lcm-lora-sdv1-5
- Hugging Face Diffusers LCM-LoRA (img2img y combinación de adaptadores): https://huggingface.co/docs/diffusers/main/using-diffusers/inference_with_lcm_lora
- Apple Core ML Stable Diffusion: https://github.com/apple-aiml-research/ml-stable-diffusion
- Apple Core ML Tools: https://github.com/apple/coremltools

## E01b: diagnóstico numérico

La primera ejecución MPS/FP16 devolvió 4 rechazos y un aviso de cast inválido. Esto no prueba un fallo de precisión ni permite inferir la naturaleza del contenido generado. Para aislar la causa, FP32 de cálculo reutiliza pesos FP16; la modalidad diagnóstica comprueba finitud de salida del encoder/decoder del VAE y de los latentes en cada paso. Los hooks y callbacks sincronizan GPU, por lo que esa latencia no debe compararse con ejecuciones ordinarias. El filtro se mantiene activo y únicamente guardamos resultados validados. E01b debe realizarse con una foto propia neutral sin personas identificables.

## E02: capacidad inicial de estilización

E01b obtuvo una imagen válida a 24,734 s con DDIM, MPS FP32, 15 pasos efectivos y diagnóstico activo. La estética no cumple el objetivo: mantuvo fondo y fotorrealismo y perdió un detalle esencial. E02 compara seis casos: por cada scheduler, prompt base 0,85, prompt de sujeto 0,85 y prompt de sujeto 0,95. El encoder no admite textos largos: validamos longitud real y guardamos perfiles en el manifest. La comparación a 0,85 aísla el cambio de prompt dentro de cada método; la comparación del mismo perfil a 0,85/0,95 explora el efecto de strength. La guía y el negative prompt DDIM no cambian; LCM mantiene guidance 1.0. No se puede atribuir a un único factor la diferencia E01/E01b (foto y precisión cambiaron juntas). Medimos latencia provisional sin diagnóstico; no extrapolar a iPhone.

### E02 parcial: carga LCM offline

DDIM terminó tres casos (2 éxitos, 1 rechazo), pero LCM no se ejecutó: Diffusers requiere `weight_name` para resolver el adaptador offline. v0.1.3 emplea `pytorch_lora_weights.safetensors` y registra los casos efectivamente completados. La continuación usa `--mode lcm` y produce una carpeta separada; no se repiten los resultados DDIM. El filtro sigue activo.

### E02FG: separación previa del sujeto

E02 confirma LCM FP32 funcional, con 5,325–10,4 s en el Mac, pero falla la identidad y/o estilo. La segmentación nativa usa Vision (macOS 14+) y produce RGBA conservando selección; Python valida alfa, recorta el sujeto y compone sobre blanco centrado al 72%. Los dos casos LCM mantienen prompt específico y prueban strength 0,65/0,85. La generación puede añadir fondo u objetos a pesar del recorte; la extracción no sustituye al fine-tuning. Comparar E02 subject 0,85 vs E02FG subject 0,85 sobre la misma foto, teniendo en cuenta que cambia el encuadre. Cronometrar Vision separadamente; no confundir latencia de modelo con total de la app. La implementación Vision debe validarse en Mac y adaptarse al target iOS antes de usarla en producción.
