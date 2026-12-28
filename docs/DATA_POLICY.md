# Datos y derechos

1. E01 usa fotos autorizadas para inferencia local; preferir objetos, mascotas, adultos con permiso o fotografías de prueba sin personas identificables.
2. No utilizar capturas, composiciones o recursos de DOOD como dataset. El estilo artístico general se puede definir con términos como felt-tip marker; las ilustraciones de entrenamiento deben ser propias o con licencia explícita.
3. No incorporar por defecto las ilustraciones generadas en ChatGPT/OpenAI al dataset de entrenamiento. Las condiciones europeas de ChatGPT restringen usar outputs para desarrollar modelos competidores; si se contemplara generar pares mediante API, revisar también condiciones de negocio vigentes y obtener autorización aplicable. Alternativa: ilustraciones humanas propias/encargadas, o generación con un modelo con licencia que permita entrenamiento y explotación comercial. Registrar procedencia y licencia por ejemplo.
4. SD1.5 declara CreativeML OpenRAIL-M y LCM-LoRA SD1.5 declara OpenRAIL++; revisar textos completos, derechos de redistribución, restricciones, requisitos de avisos y licencias de todos componentes antes de comercializar. No se ha hecho revisión jurídica completa.
5. Datos personales y especialmente de menores: no recopilar ni entrenar con ellos sin fundamento y autorización adecuados. Mantener inputs, targets y resultados sensibles fuera de Git y del diario público. Descartar metadata EXIF al generar el PNG de trabajo.
6. Antes de E04: manifest de dataset con source, consent/licence, category, hash input/target, split, transform y review. Splits agrupados por sujeto/familia/origen, no random por foto de un mismo evento; train, validation y test separados. Evitar duplicados y publicar solo ejemplos autorizados.

Fuentes:
https://openai.com/policies/terms-of-use/
https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
https://huggingface.co/latent-consistency/lcm-lora-sdv1-5

## E04a — dataset de estilo sin pares

La primera fase aprende estilo con ilustraciones sin emparejar. `configs/dataset_plan.csv` y `docs/TRAINING.md` documentan el piloto. La validación de licencia se basa en revisión humana documentada antes de aprobar cada fila; el software solo verifica campos y consistencia, no la legalidad. La página de Black Forest Labs indica licencia específica para entrenamiento en salidas FLUX (https://help.bfl.ai/articles/9272590838). Qwen-Image-Edit es candidato de pesos Apache 2.0, pero no se usarán sus outputs sin comprobar condiciones aplicables y derechos de fuente.
