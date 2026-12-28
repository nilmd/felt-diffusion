# Changelog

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
