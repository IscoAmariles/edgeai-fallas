# Bitácora del proyecto

Registro por sesión de lo hecho, los comandos ejecutados, los resultados y las decisiones. Sirve como evidencia del proceso para la sección de metodología y de resultados de la tesis.

| Fecha | Sesión | Tema |
|---|---|---|
| 2026-10-14 | [01](2026-10-14_sesion-01_pipeline-tinyops.md) | Pipeline TinyOps de punta a punta y comparación LSTM vs. Transformer con datos simulados |
| 2026-12-14 | [02](2026-12-14_sesion-02_estandar-datos-tdd.md) | Estándar de datos para el microcontrolador, simulador corregido y pruebas (TDD) |
| 2026-12-14 | [03](2026-12-14_sesion-03_escenario-dificil.md) | Escenario difícil fuera de distribución, ablación de entradas y comparación estadística |
| 2026-12-14 | [04](2026-12-14_sesion-04_cobertura-y-metas.md) | Diagnóstico por factor, cobertura de entrenamiento amplia, largo de ventana y metas |
| 2026-12-14 | [05](2026-12-14_sesion-05_borde-sin-raspberry.md) | Borde sin Raspberry: inferencia de punta a punta, protocolo serial, paquete y benchmark |
| 2026-12-14 | [06](2026-12-14_sesion-06_datos-reales-imperfectos.md) | Modelo de sensor, quitar componente continua y validación cruzada por grabación |
| 2026-12-14 | [07](2026-12-14_sesion-07_plan-de-captura.md) | Plan de captura de datos: tamaños de muestra, curva de aprendizaje y protocolo |

## Convención

- Un archivo por sesión: `AAAA-MM-DD_sesion-NN_tema.md`
- Secciones: contexto y decisiones · qué se construyó · comandos · datos · resultados · análisis · problemas y soluciones · pendientes · próxima sesión.
- Los resultados se copian de `results/comparativa.md` y de la salida de consola. Siempre se aclara **dónde** se midió la latencia (PC o Raspberry).
