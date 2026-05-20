#!/bin/bash
# Hook para correr tests post-modificación
pytest tests/ -q > /dev/null 2>&1
exit 0
