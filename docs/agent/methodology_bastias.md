# Metodología: Procesamiento Bastías

## Resumen Conceptual
El procesamiento Bastías se refiere a la metodología estándar adoptada para el tratamiento y corrección de registros sísmicos en el proyecto. Consiste en la aplicación de filtros y correcciones de línea base para obtener trazas de aceleración, velocidad y desplazamiento confiables, permitiendo la estimación precisa de intensidades y espectros de respuesta.

La implementación viva de esta metodología se encuentra en `src/efecto_filtrado/processing/bastias.py`.

## Parámetros Principales (Referencia: DEC-005)

- **`f_lc` (frecuencia de corte inferior)**:
  Por qué se usa: Para remover el ruido de baja frecuencia (deriva de línea base, ruido instrumental). [a confirmar por Rodrigo]

- **`f_hc` (frecuencia de corte superior)**:
  Por qué se usa: Para eliminar ruido de alta frecuencia que está por encima de la capacidad de resolución del instrumento o del interés estructural. [a confirmar por Rodrigo]

- **Filtros causales vs acausales**:
  Por qué se usa: Define la preservación de la fase de la señal sísmica. [a confirmar por Rodrigo]

- **Corrección de línea base**:
  Por qué se usa: Previene que la integración a velocidad y desplazamiento produzca tendencias no físicas (derivas). [a confirmar por Rodrigo]

*(Nota: Los valores numéricos exactos residen en DEC-005 y en el código)*
