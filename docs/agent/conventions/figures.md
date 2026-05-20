# Convenciones para Figuras

1. **Datos Fuente Tabulares**: Toda figura publicable debe guardar los datos fuente tabulares que la componen junto a la imagen (por ejemplo, un CSV con el mismo basepath).
2. **Recomendación de Implementación**: Se recomienda implementar y utilizar una función helper `save_figure_with_data(fig, data, basepath)` dentro de `src/efecto_filtrado/io/figures.py`.
3. **Formato de Archivo**: Utilizar PNG a 300 dpi para propósitos de publicación. Cuando aplique por necesidad de escalado, generar también versión vectorial en SVG.
4. **Nomenclatura (Naming)**: Usar formato `snake_case` e incluir siempre el hito como prefijo. Ejemplo: `hito3b_intensity_validation_chRID000250.png`.
