"""
Error del punto de agarre que publica el YOLO (con el modo autónomo en marcha).

Pon una herramienta en un sitio MEDIDO (con un metro desde la base del robot, o tocando el centro del mango con la
palma del FR5 y leyendo su posición) y compara: durante unos segundos se leen las herramientas que publica la cámara
(canal del modo autónomo) y se saca la media y lo que tiembla de su agarre (en el eje del mango), del radio del mango,
del eje y de si la ve de pie. Con --real (y --radio-real) da el error; todo se apunta en
diagnosticos/medidas_herramientas.jsonl para comparar modelos, calibraciones y cámaras.

    python herramientas_diagnostico/medir_herramienta.py                              # qué ve (todas las herramientas)
    python herramientas_diagnostico/medir_herramienta.py --clase martillo --real 0.45 -0.10 0.03 --radio-real 0.014
    python herramientas_diagnostico/medir_herramienta.py --id 503 --segundos 10 --camara a

El agarre «real» es el punto del EJE del mango donde se quiere coger (en el mundo, m): tumbada, a un radio de la mesa.
Las fotos para evaluar el modelo (no para entrenar) están en yolo_herramientas/LEEME.md §6b.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)


def resumen(muestras, real=None, radio_real=None):
    """De las lecturas de UNA herramienta ([dict de la lista]): media, temblor y, con real, el error. Puro (pruebas)."""
    P = np.array([np.asarray(m["T_mundo"], float)[:3, 3] for m in muestras if m.get("T_mundo") is not None])
    if not len(P):
        return None
    r = [m["radio_mango_m"] for m in muestras if m.get("radio_mango_m")]
    ejes = np.array([m["eje_mango"] for m in muestras if m.get("eje_mango")])
    out = dict(n=len(P), agarre_m=P.mean(0).round(4).tolist(), temblor_mm=round(float(np.linalg.norm(P.std(0))) * 1000, 1),
               radio_m=round(float(np.mean(r)), 4) if r else None,
               de_pie=round(float(np.mean([bool(m.get("de_pie")) for m in muestras])), 2),
               con_mango=round(float(np.mean([bool(m.get("con_mango")) for m in muestras])), 2),
               clase=max({m.get("clase") for m in muestras}, key=lambda c: sum(m.get("clase") == c for m in muestras)))
    if len(ejes):
        e = ejes.mean(0)
        out["eje_mango"] = (e / max(np.linalg.norm(e), 1e-9)).round(3).tolist()
    if real is not None:
        d = P.mean(0) - np.asarray(real, float)
        out.update(error_cm=(100 * d).round(1).tolist(), error_total_cm=round(float(100 * np.linalg.norm(d)), 1))
    if radio_real is not None and out["radio_m"] is not None:
        out["error_radio_mm"] = round(1000 * (out["radio_m"] - float(radio_real)), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clase", help="solo las de esta clase (p. ej. martillo)")
    ap.add_argument("--id", type=int, help="solo la herramienta con este id de la lista")
    ap.add_argument("--real", type=float, nargs=3, metavar=("X", "Y", "Z"), help="agarre de verdad (mundo, m)")
    ap.add_argument("--radio-real", type=float, help="radio de verdad del mango (m), con un calibre")
    ap.add_argument("--segundos", type=float, default=5.0)
    ap.add_argument("--camara", choices=("cabeza", "a"), default="cabeza")
    ap.add_argument("--nota", default="", help="texto para el registro (modelo, luz, sitio…)")
    a = ap.parse_args()
    from skill_shield.autonomo.canal import Canal
    from skill_shield.autonomo.modo import CANAL_HERR_A, CANAL_HERRAMIENTAS
    try:
        canal = Canal.esperar(CANAL_HERR_A if a.camara == "a" else CANAL_HERRAMIENTAS, timeout=5.0)
    except Exception as e:
        raise SystemExit(f"No encuentro las herramientas del modo autónomo ({e}): ¿está en marcha con el YOLO?") from e
    por_id, t0, t_ult = {}, time.monotonic(), None
    while time.monotonic() - t0 < a.segundos:
        b, t = canal.leer()
        if b and t and t != t_ult:
            t_ult = t
            for h in json.loads(b).get("lista", []):
                if h.get("fuente") != "yolo" or (a.clase and h.get("clase") != a.clase) or (a.id and h.get("id") != a.id):
                    continue
                por_id.setdefault(h["id"], []).append(h)
        time.sleep(0.05)
    if not por_id:
        raise SystemExit("No ha salido ninguna herramienta (¿clase o id? ¿calibración cámara→robot?).")
    if a.real is not None and len(por_id) > 1:
        raise SystemExit(f"Con --real tiene que verse UNA (salen {len(por_id)}: usa --id o --clase).")
    ruta = os.path.join(RAIZ, "diagnosticos", "medidas_herramientas.jsonl")
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    for id_, ms in por_id.items():
        r = resumen(ms, a.real, a.radio_real)
        if r is None:
            print(f"{id_}: sin calibración cámara→robot (no hay agarre en el mundo)")
            continue
        print(f"\n{ms[-1].get('nombre')} (id {id_}, {r['n']} lecturas): agarre {r['agarre_m']} m · tiembla "
              f"{r['temblor_mm']} mm · radio del mango {r['radio_m']} m · de pie {r['de_pie']:.0%} · con mango "
              f"{r['con_mango']:.0%}")
        if "error_cm" in r:
            print(f"   ERROR del agarre: {r['error_total_cm']} cm (x, y, z: {r['error_cm']} cm)"
                  + (f" · del radio: {r['error_radio_mm']} mm" if "error_radio_mm" in r else ""))
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(r, id=id_, camara=a.camara, real=a.real, radio_real=a.radio_real, nota=a.nota,
                                    fecha=time.strftime("%Y-%m-%dT%H:%M:%S")), ensure_ascii=False) + "\n")
    print(f"\n→ {os.path.relpath(ruta, RAIZ)}")


if __name__ == "__main__":
    main()
