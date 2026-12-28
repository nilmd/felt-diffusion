# Plan de ejecución por hitos

Sin calendario artificial. Se trabaja en ciclos cortos: una decisión, una prueba, evidencia y siguiente paso. No avanzar una fase por haber escrito código si no se ha cumplido su criterio.

| Fase | Entregable | Condición de avance | Nil |
|---|---|---|---|
| E00 | Repositorio y diario | Pruebas básicas correctas | Identificar Mac/iPhone |
| E01 | SD1.5 img2img DDIM vs LCM | Una generación real por configuración y métricas | Ejecutar/compartir resultados; valorar |
| E02 | Benchmark de calidad | 6–10 imágenes autorizadas de categorías distintas; comparar fidelidad/fondo/estética; elegir candidato | Seleccionar casos y validar estilo |
| E03 | Prueba de viabilidad móvil temprana | Convertir un candidato a Core ML y correr en iPhone físico (incluyendo encoder VAE); medir cold/warm, RAM, calor, tamaño | Xcode, conectar iPhone, ejecutar |
| E04 | Dataset inicial y entrenamiento | Licencias documentadas, split sin fugas, LoRA de estilo y validación; imagen condicionada si el prompt/LoRA no conserva contenido | Aprobar ejemplos y presupuesto si procede |
| E05 | Optimización móvil | LCM o alternativa few-step, fusión LoRA si viable, cuantización comparada; medir impacto y equivalencia | Test físico |
| E06 | Motor final local | Calidad aceptada, compatibilidad definida, inferencia sin red, presupuesto real | Compartir feedback |
| E07 | MVP SwiftUI | Importar foto, generar, guardar recuerdo/calendario, exportar recap local | TestFlight y diseño |
| E08 | Producto y publicación | StoreKit compra única, política de privacidad, pruebas, requisitos App Store, publicación autorizada | Cuenta Apple, acuerdos comerciales, revisión definitiva |

Si E02 demuestra que SD1.5 no interpreta bien las fotografías, evaluar condicionamiento estructural/segmentación, una arquitectura de edición más moderna y un baseline ligero Pix2Pix. Si E03 falla por hardware o tamaño, reducir el candidato, cambiar arquitectura o acotar dispositivos antes de invertir en la app.

## Objetivos provisionales y medibles
- Calidad de estilo y fidelidad: ≥4/5 en ambas según evaluación humana sobre un test separado, sin errores graves de sujetos.
- Latencia objetivo de una imagen: 5–15 s en iPhone objetivo con motor cargado (medir cold start aparte); no se promete ese resultado.
- Resolución nativa: 512 × 512, ampliación local solo si beneficia exportación.
- Tamaño total deseado 250–750 MB, no límite garantizado. Medir tamaño descargado y descomprimido, memoria pico, batería y temperatura.
- Inferencia offline, sin coste marginal de API.
- Compatibilidad inicial a decidir cuando sepamos qué iPhone se puede probar.

## Ritmo y responsabilidades
Cada iteración dejará un commit o snapshot versionado, diario, comando reproducible, resultados, cambios de decisión y siguiente acción. Nil realiza los pasos con dispositivo/cuentas/credenciales y autoriza costes; el asistente diseña, implementa, prueba lo posible y pide solo la información indispensable. No se publicará código ni fotos, ni se contratará infraestructura sin autorización.

**Ajuste tras E02FG:** E04a (dataset inicial y primer LoRA) se adelanta a E03, sin escalar todavía a un dataset grande. La segmentación y LCM en Mac funcionaron, pero primero necesitamos un candidato de estilo con calidad mínima para la prueba Core ML. E02 no ha evaluado aún 6–10 fotos distintas: el benchmark sobre un único control es diagnóstico, no generalización.
