import re
from pathlib import Path

def get_nj_func():
    return '''def compute_response_spectrum_nigam_jennings(
    acc: np.ndarray,
    dt: float,
    periods: np.ndarray,
    damping: float = 0.05,
    output: str = "psa_g",
) -> np.ndarray:
    """Exact SDOF response spectrum using Nigam-Jennings (1969) method."""
    acc = np.asarray(acc, dtype=float)
    periods = np.asarray(periods, dtype=float)
    
    if acc.size < 3 or dt <= 0:
        return np.full(periods.shape, math.nan)
        
    pga_mps2 = float(np.nanmax(np.abs(acc)))
    shortest_resolved_period = 2.0 * dt
    out = []
    
    for period in periods:
        if not np.isfinite(period) or period < 0:
            out.append(math.nan)
            continue
        if period == 0.0 or period <= shortest_resolved_period:
            out.append(pga_mps2)
            continue
            
        omega = 2.0 * np.pi / float(period)
        omega_d = omega * np.sqrt(1.0 - damping**2)
        
        E = math.exp(-damping * omega * dt)
        S = math.sin(omega_d * dt)
        C = math.cos(omega_d * dt)
        
        # Matrix A (Transition)
        A11 = E * (damping / math.sqrt(1.0 - damping**2) * S + C)
        A12 = E / omega_d * S
        A21 = -omega * E / math.sqrt(1.0 - damping**2) * S
        A22 = E * (C - damping / math.sqrt(1.0 - damping**2) * S)
        
        # Matrix B (Load)
        B11 = E * (((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega) * S / omega_d + (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2) * C) - 2.0 * damping / (omega**3 * dt)
        B12 = -E * ((2.0 * damping**2 - 1.0) / (omega**2 * dt) * S / omega_d + 2.0 * damping / (omega**3 * dt) * C) - 1.0 / omega**2 + 2.0 * damping / (omega**3 * dt)
        
        B21 = E * (((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega) * (C - damping / math.sqrt(1.0 - damping**2) * S) - (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2) * (omega_d * S + damping * omega * C)) + 1.0 / (omega**2 * dt)
        B22 = -E * ((2.0 * damping**2 - 1.0) / (omega**2 * dt) * (C - damping / math.sqrt(1.0 - damping**2) * S) - 2.0 * damping / (omega**3 * dt) * (omega_d * S + damping * omega * C)) - 1.0 / (omega**2 * dt)
        
        u, v = 0.0, 0.0
        max_u = 0.0
        
        for i in range(len(acc) - 1):
            a_i = acc[i]
            a_i1 = acc[i+1]
            u_next = A11 * u + A12 * v + B11 * a_i + B12 * a_i1
            v_next = A21 * u + A22 * v + B21 * a_i + B22 * a_i1
            u, v = u_next, v_next
            if abs(u) > max_u:
                max_u = abs(u)
                
        psa_mps2 = omega**2 * max_u
        out.append(psa_mps2)
        
    out = np.asarray(out, dtype=float)
    if output == "psa_g":
        return out / GRAVITY_MPS2
    return out
'''

def patch_file19():
    p = Path("scripts/19_make_response_comparison_ranked_pga.py")
    text = p.read_text(encoding="utf-8")
    
    # Inject the new function before pseudo_acceleration_response_spectrum
    pattern_func = r"(def pseudo_acceleration_response_spectrum\()"
    if "def compute_response_spectrum_nigam_jennings" not in text:
        text = re.sub(pattern_func, get_nj_func() + "\n" + r"\1", text, count=1)
    
    target_dict = r'''        f"Response from our processing: \{best_pre_noise_seconds:\.2f\} s before NoiseStart \(Newmark\)": pseudo_acceleration_response_spectrum\(
            our_best\["time"\],
            our_best\["acc"\],
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        \),'''
    
    dt_logic = r'''        f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (Nigam-Jennings 5%)": compute_response_spectrum_nigam_jennings(
            our_best["acc"],
            float(np.nanmedian(np.diff(our_best["time"]))) if our_best["time"].size > 1 else 0.005,
            periods_with_pga,
            damping=damping_ratio,
            output="psa_g",
        ),'''
        
    replacement_dict = target_dict.replace(r'\{', '{').replace(r'\}', '}').replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\.', '.') + "\n" + dt_logic
    
    if "Nigam-Jennings 5%" not in text:
        text = re.sub(target_dict, replacement_dict, text)
        
        # update palette and styles
        text = text.replace('colors = ["#111111", "#7f0000", "#1f77b4", "#009e73", "#d95f02", "#9467bd"]', 'colors = ["#111111", "#7f0000", "#1f77b4", "#009e73", "#d95f02", "#9467bd", "#e377c2"]')
        text = text.replace('styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]', 'styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (3, 1, 1, 1))]')

    p.write_text(text, encoding="utf-8")

def patch_file20():
    p = Path("scripts/20_make_fas_response_database_comparison.py")
    text = p.read_text(encoding="utf-8")
    
    pattern_func = r"(def pseudo_acceleration_response_spectrum\()"
    if "def compute_response_spectrum_nigam_jennings" not in text:
        text = re.sub(pattern_func, get_nj_func() + "\n" + r"\1", text, count=1)
    
    target_dict = r'''        f"\{OUR_CORRECTED_DATABASE_TIME\} \(Newmark\)": pseudo_acceleration_response_spectrum\(
            our_time,
            our_acc,
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        \),'''
    
    dt_logic = r'''        f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)": compute_response_spectrum_nigam_jennings(
            our_acc,
            float(np.nanmedian(np.diff(our_time))) if our_time.size > 1 else 0.005,
            periods_with_pga,
            damping=damping_ratio,
            output="psa_g",
        ),'''
        
    replacement_dict = target_dict.replace(r'\{', '{').replace(r'\}', '}').replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\.', '.') + "\n" + dt_logic
    
    if "Nigam-Jennings 5%" not in text:
        text = re.sub(target_dict, replacement_dict, text)
        
        loop1 = r'''        \(f"\{OUR_CORRECTED_DATABASE_TIME\} \(Newmark\)", "Procesamiento propio \(Newmark\)", "#1f77b4", ":"\),
    \]:'''
        loop1_rep = loop1.replace(r'\{', '{').replace(r'\}', '}').replace(r'\(', '(').replace(r'\)', ')').replace(r'\[', '[').replace(r'\]', ']').replace(r'\"', '"')
        loop1_rep = loop1_rep.replace('    ]:', '        (f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)", "Procesamiento propio (Nigam-Jennings 5%)", "#e377c2", "-."), \n    ]:')
        text = re.sub(loop1, loop1_rep, text)

        loop2 = r'''        \(f"\{OUR_CORRECTED_DATABASE_TIME\} \(Newmark\)", "Procesamiento propio \(Newmark\) - Base de datos", "#1f77b4", ":"\),
    \]:'''
        loop2_rep = loop2.replace(r'\{', '{').replace(r'\}', '}').replace(r'\(', '(').replace(r'\)', ')').replace(r'\[', '[').replace(r'\]', ']').replace(r'\"', '"').replace(r'\-', '-')
        loop2_rep = loop2_rep.replace('    ]:', '        (f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)", "Procesamiento propio (Nigam-Jennings 5%) - Base de datos", "#e377c2", "-."), \n    ]:')
        text = re.sub(loop2, loop2_rep, text)

    p.write_text(text, encoding="utf-8")

patch_file19()
patch_file20()
print("NJ Patched successfully")
