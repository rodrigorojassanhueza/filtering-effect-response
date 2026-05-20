# Convenciones de Testing

1. **Ubicación**: Todos los tests deben vivir exclusivamente dentro de la carpeta `tests/`. No crear archivos de prueba en otras ubicaciones.
2. **Enforcement**: Todos los tests deben pasar exitosamente antes de poder realizar cualquier commit (esto debe ser forzado por los git hooks).
3. **Driven by Contracts**: Antes de modificar un parámetro documentado en un DEC, se debe escribir o modificar un test que falle con el nuevo cambio, para que el test codifique el contrato.
4. **Nomenclatura (Naming)**: Los archivos de test deben llamarse `test_<modulo>_<comportamiento>.py`.
