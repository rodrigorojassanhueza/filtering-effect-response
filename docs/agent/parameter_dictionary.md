# Diccionario de Parámetros

- **`f_lc`**: Frecuencia de corte inferior (Hz). Se utiliza para el filtrado pasa-altos del registro sísmico.
- **`f_hc`**: Frecuencia de corte superior (Hz). Se utiliza para el filtrado pasa-bajos del registro sísmico.
- **`trace_scope`**: Alcance de la señal a procesar (`full_record`, `NoiseStart-CodaEnd`, o `auto`). Ver DEC-002.
- **`filter_source`**: Fuente de donde se obtienen las frecuencias de corte para la validación (`h5_reported` o `snr_recomputed`). Ver DEC-001.
- **`RotD50`**: Espectro de respuesta medio (mediana) a lo largo de todos los ángulos horizontales posibles.
- **`RotD100`**: Espectro de respuesta máximo a lo largo de todos los ángulos horizontales posibles.
- **`Nigam-Jennings`**: Algoritmo utilizado para la integración precisa de la ecuación de movimiento de osciladores de un grado de libertad para obtener espectros de respuesta.
- **`T_usable`**: Período estructural máximo utilizable (s), que depende inversamente de `f_lc`.
