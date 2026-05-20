import re
from pathlib import Path

def patch_19():
    p = Path("scripts/19_make_response_comparison_ranked_pga.py")
    text = p.read_text(encoding="utf-8")
    
    # In curves dict
    text = text.replace('"Response from our processing: start at NoiseStart"', '"Response from our processing: start at NoiseStart (ZOH)"')
    text = text.replace('f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart":', 'f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (ZOH)":')
    
    # In ax.plot for panel c
    text = text.replace('label="Our processing: start at NoiseStart"', 'label="Our processing: start at NoiseStart (ZOH)"')
    text = text.replace('label=f"Our processing: {best_pre_noise_seconds:.2f} s before NoiseStart"', 'label=f"Our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (ZOH)"')

    p.write_text(text, encoding="utf-8")

def patch_20():
    p = Path("scripts/20_make_fas_response_database_comparison.py")
    text = p.read_text(encoding="utf-8")
    
    # Panel C list
    text = text.replace('(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio", own_color, "--"),', '(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio (ZOH)", own_color, "--"),')
    
    # Panel D list
    text = text.replace('(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio - Base de datos", own_color, "--"),', '(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio (ZOH) - Base de datos", own_color, "--"),')

    p.write_text(text, encoding="utf-8")

patch_19()
patch_20()
print("Labels patched successfully")
