# Changelog

## 0.1.5 — 2026-12-28

- Registra E02FG completo: dos resultados válidos, mejora de fondo e identidad; no alcanza estilo.
- Plan de 48 ilustraciones (40 train / 8 validation), captions y prompts originales.
- Inicializador, validación de procedencia declarada/duplicados/splits y preparación de dataset privado.
- Entrenador experimental de LoRA SD1.5 con latentes/embeddings cacheados, loss, guardias numéricas y checkpoints.
- 22 tests unitarios superados; todavía no hay imágenes de entrenamiento ni pesos entrenados.

## 0.1.4 — 2026-12-28

- Cierra E02: cinco salidas válidas; LCM FP32 funciona, estética/fidelidad insuficientes.
- Herramienta Swift para extracción local de instancias de primer plano con Apple Vision.
- Preprocesado de PNG transparente, centrado y composición blanca.
- E02FG: dos casos LCM con intensidad 0,65 y 0,85 sobre sujeto aislado.
- 17 tests unitarios superados; compilación Swift e inferencia E02FG pendientes de validar en macOS.

## 0.1.3 — 2026-12-28

- Corrige carga LCM-LoRA offline especificando el nombre exacto de los pesos.
- Conserva conteo, manifest de error y plantilla de revisión incluso si el benchmark falla tras casos previos.
- Registra E02 parcial: dos resultados DDIM válidos, un rechazo y LCM no ejecutado.
- 14 tests unitarios superados; continuación LCM pendiente de confirmar en el Mac.

## 0.1.2 — 2026-12-28

- Registra E01b: una generación válida en DDIM/MPS FP32 (24,734 s), estética todavía fotográfica.
- Añade E02: seis casos de comparación entre prompt base y prompt anclado al sujeto con strength alto.
- Registra perfil y texto exacto de prompt por experimento y comprueba su longitud.
- Mantiene la compatibilidad con el benchmark E01 y los controles de seguridad.
- Doce tests unitarios superados; E02 pendiente de ejecutar en el Mac.

## 0.1.1 — 2026-12-28

- Registra E01: inferencia MPS ejecutada, cero salidas válidas.
- Precisión FP32 por defecto en MPS; reutiliza la variante FP16 de pesos.
- Diagnósticos numéricos opcionales del VAE y denoising.
- Estado detallado por caso, rechazo seguro y cuadrícula con marcadores de fallo.
- Permite seleccionar una sola fuerza de transformación.
- Nueve pruebas unitarias; ejecución real de E01b pendiente.

## 0.1.0 — 2026-12-28

- Primer benchmark reproducible de SD1.5 img2img con DDIM y LCM-LoRA.
- Preprocesado RGB a 512 × 512 con conservación de proporciones.
- Medición de pasos reales, latencia, configuración y comparación visual.
- Comprobador de hardware, entorno Python aislado y cinco tests unitarios.
- Diario, roadmap, especificación técnica y política de datos.
- Instalación y tests verificados en Mac Apple Silicon de 16 GB por Nil.
- Primer benchmark ejecutado por Nil; resultados pendientes de analizar.
