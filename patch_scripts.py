import re
from pathlib import Path

def get_newmark_func():
    return '''def pseudo_acceleration_response_spectrum(
    time: np.ndarray,
    acc_mps2: np.ndarray,
    periods: np.ndarray,
    *,
    damping: float,
    method: str = "zoh",
) -> np.ndarray:
    time = np.asarray(time, dtype=float)
    acc = np.asarray(acc_mps2, dtype=float)
    periods = np.asarray(periods, dtype=float)
    finite = np.isfinite(time) & np.isfinite(acc)
    time = time[finite]
    acc = acc[finite]
    if time.size < 3:
        return np.full(periods.shape, math.nan)
    dt = float(np.nanmedian(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        return np.full(periods.shape, math.nan)
    out = []
    pga = float(np.nanmax(np.abs(acc))) / GRAVITY_MPS2
    shortest_resolved_period = 2.0 * dt
    for period in periods:
        if not np.isfinite(period) or period < 0:
            out.append(math.nan)
            continue
        if period == 0.0 or period <= shortest_resolved_period:
            out.append(pga)
            continue
        omega = 2.0 * np.pi / float(period)
        
        if method == "newmark":
            gamma = 0.5
            beta = 0.25
            c = 2.0 * damping * omega
            k = omega ** 2
            m = 1.0
            
            k_hat = k + (gamma / (beta * dt)) * c + (1.0 / (beta * dt ** 2)) * m
            a = (1.0 / (beta * dt)) * m + (gamma / beta) * c
            b = (1.0 / (2.0 * beta)) * m + dt * (gamma / (2.0 * beta) - 1.0) * c
            
            u = 0.0
            v = 0.0
            a_acc = -acc[0]
            max_u = 0.0
            
            for i in range(len(acc) - 1):
                dp = -(acc[i+1] - acc[i])
                dp_hat = dp + a * v + b * a_acc
                du = dp_hat / k_hat
                dv = (gamma / (beta * dt)) * du - (gamma / beta) * v + dt * (1.0 - gamma / (2.0 * beta)) * a_acc
                da = (1.0 / (beta * dt ** 2)) * du - (1.0 / (beta * dt)) * v - (1.0 / (2.0 * beta)) * a_acc
                u += du
                v += dv
                a_acc += da
                if abs(u) > max_u:
                    max_u = abs(u)
        else:
            a_mat = np.array([[0.0, 1.0], [-omega * omega, -2.0 * damping * omega]], dtype=float)
            b_mat = np.array([[0.0], [-1.0]], dtype=float)
            ad, bd, _, _, _ = cont2discrete((a_mat, b_mat, np.eye(2), np.zeros((2, 1))), dt, method=method)
            x = np.zeros(2, dtype=float)
            max_u = 0.0
            for ag in acc:
                x = ad @ x + bd[:, 0] * float(ag)
                max_u = max(max_u, abs(float(x[0])))
        out.append((omega * omega * max_u) / GRAVITY_MPS2)
    return np.asarray(out, dtype=float)
'''

def patch_file19():
    p = Path("scripts/19_make_response_comparison_ranked_pga.py")
    text = p.read_text(encoding="utf-8")
    
    pattern_func = r"def pseudo_acceleration_response_spectrum\(.*?(?=def _build_our_candidate)"
    text = re.sub(pattern_func, get_newmark_func() + "\n\n", text, flags=re.DOTALL)
    
    target_dict = r'''        f"Response from our processing: \{best_pre_noise_seconds:\.2f\} s before NoiseStart": pseudo_acceleration_response_spectrum\(
            our_best\["time"\],
            our_best\["acc"\],
            periods_with_pga,
            damping=damping_ratio,
        \),'''
    
    replacement_dict = target_dict.replace(r'\{', '{').replace(r'\}', '}').replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\.', '.') + '''
        f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (Newmark)": pseudo_acceleration_response_spectrum(
            our_best["time"],
            our_best["acc"],
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        ),'''
    
    text = re.sub(target_dict, replacement_dict, text)
    
    text = text.replace('colors = ["#111111", "#7f0000", "#1f77b4", "#009e73", "#d95f02"]', 'colors = ["#111111", "#7f0000", "#1f77b4", "#009e73", "#d95f02", "#9467bd"]')
    text = text.replace('styles = ["-", "--", ":", "-.", (0, (5, 1))]', 'styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]')

    p.write_text(text, encoding="utf-8")

def patch_file20():
    p = Path("scripts/20_make_fas_response_database_comparison.py")
    text = p.read_text(encoding="utf-8")
    
    pattern_func = r"def pseudo_acceleration_response_spectrum\(.*?(?=def _plot_component_comparison)"
    text = re.sub(pattern_func, get_newmark_func() + "\n\n", text, flags=re.DOTALL)
    
    target_dict = r'''        OUR_CORRECTED_DATABASE_TIME: pseudo_acceleration_response_spectrum\(
            our_time,
            our_acc,
            periods_with_pga,
            damping=damping_ratio,
        \),'''
    
    replacement_dict = target_dict.replace(r'\{', '{').replace(r'\}', '}').replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\.', '.') + '''
        f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)": pseudo_acceleration_response_spectrum(
            our_time,
            our_acc,
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        ),'''
    
    text = re.sub(target_dict, replacement_dict, text)
    
    loop1 = r'''    for curve_name, label, color, linestyle in \[
        \(flat_name, "Base de datos", database_color, "-"\),
        \(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio", own_color, "--"\),
    \]:'''
    loop1_rep = loop1.replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\"', '"').replace(r'\-', '-')
    loop1_rep = loop1_rep.replace('    ]:', '        (f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)", "Procesamiento propio (Newmark)", "#1f77b4", ":"),\n    ]:')
    text = re.sub(loop1, loop1_rep, text)

    loop2 = r'''    for curve_name, label, color, linestyle in \[
        \(OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio \- Base de datos", own_color, "--"\),
    \]:'''
    loop2_rep = loop2.replace(r'\[', '[').replace(r'\]', ']').replace(r'\(', '(').replace(r'\)', ')').replace(r'\"', '"').replace(r'\-', '-')
    loop2_rep = loop2_rep.replace('    ]:', '        (f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)", "Procesamiento propio (Newmark) - Base de datos", "#1f77b4", ":"),\n    ]:')
    text = re.sub(loop2, loop2_rep, text)
    
    p.write_text(text, encoding="utf-8")

patch_file19()
patch_file20()
print("Patched successfully")
