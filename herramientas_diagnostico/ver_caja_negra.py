"""
Ver la caja negra de un intento fallido (skill_shield/autonomo/caja_negra.py): los últimos ~10 s de la cámara (con lo
que dibujaba y lo que detectaba) junto con lo que hacía el robot en cada momento (fase, estado, pose real y mandada).

    python herramientas_diagnostico/ver_caja_negra.py                                       # la última
    python herramientas_diagnostico/ver_caja_negra.py diagnosticos/caja_negra/20261204_101500_01
    python herramientas_diagnostico/ver_caja_negra.py --video fallo.mp4                     # a un vídeo, sin ventana

En la ventana: ESPACIO pausa · N / P imagen siguiente / anterior · Q salir.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def leer_jsonl(ruta):
    try:
        with open(ruta, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except OSError:
        return []


def mas_cercano(regs, t):
    """El registro con t más cercano (o None)."""
    return min(regs, key=lambda r: abs(r["t"] - t), default=None)


def texto_robot(r, t_fin):
    if r is None:
        return ["(sin datos del robot)"]
    q = r.get("q_real")
    qc = r.get("q_cmd")
    lineas = [f"t {r['t'] - t_fin:+.1f} s · {r.get('estado')} · {r.get('fase') or '-'}"
              + (" · pedal" if r.get("pedal") else "") + (" · ServoJ" if r.get("enviando") else "")]
    if q is not None:
        lineas.append("q real: " + " ".join(f"{np.degrees(v):6.1f}" for v in q))
    if qc is not None:
        lineas.append("q mand: " + " ".join(f"{np.degrees(v):6.1f}" for v in qc))
    return lineas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", nargs="?", help="por defecto, la última de diagnosticos/caja_negra")
    ap.add_argument("--camara", default=None, help="cabeza, a… (por defecto, la primera que haya)")
    ap.add_argument("--video", help="guardar en este .mp4 en vez de enseñarlo")
    a = ap.parse_args()
    import cv2
    carpeta = a.carpeta or max(glob.glob(os.path.join(RAIZ, "diagnosticos", "caja_negra", "*")), default=None,
                               key=os.path.getmtime)
    if not carpeta or not os.path.isdir(carpeta):
        raise SystemExit("No hay ninguna caja negra.")
    motivo = open(os.path.join(carpeta, "motivo.txt"), encoding="utf-8").read().strip() \
        if os.path.exists(os.path.join(carpeta, "motivo.txt")) else "?"
    plan = json.load(open(os.path.join(carpeta, "plan.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(carpeta, "plan.json")) else {}
    robot = leer_jsonl(os.path.join(carpeta, "robot.jsonl"))
    cams = sorted(d for d in glob.glob(os.path.join(carpeta, "cam_*")) if os.path.isdir(d))
    print(f"📼 {carpeta}\n   motivo: {motivo}\n   plan: {plan.get('nombre')} · "
          + " → ".join(f["nombre"] for f in plan.get("fases") or []))
    if not cams:
        raise SystemExit("   (sin imágenes: la cámara no tenía caja negra o no llegó a guardarla)")
    cam = next((d for d in cams if a.camara and d.endswith("cam_" + a.camara)), cams[0])
    dets = leer_jsonl(os.path.join(cam, "detecciones.jsonl"))
    t_fin = max([r["t"] for r in robot] + [d["t"] for d in dets] or [0.0])
    print(f"   {len(dets)} imágenes de {os.path.basename(cam)} · {len(robot)} lecturas del robot")
    sal = None
    i, pausa = 0, False
    while 0 <= i < len(dets):
        d = dets[i]
        img = cv2.imread(os.path.join(cam, f"{d['i']:04d}_color.jpg"))
        if img is None:
            i += 1
            continue
        lineas = texto_robot(mas_cercano(robot, d["t"]), t_fin)
        for h in d.get("lista") or []:
            lineas.append(f"{h.get('nombre')}: {h.get('distancia_m')} m" + (" · estable" if h.get("estable") else "")
                          + (f" · mango Ø{200 * h['radio_mango_m']:.1f} cm" if h.get("radio_mango_m") else ""))
        cv2.rectangle(img, (0, img.shape[0] - 18 * len(lineas) - 8), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        for k, txt in enumerate(lineas):
            cv2.putText(img, txt, (6, img.shape[0] - 18 * (len(lineas) - k) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        if a.video:
            if sal is None:
                sal = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 5.0, img.shape[1::-1])
            sal.write(img)
            i += 1
            continue
        cv2.imshow("caja negra", img)
        k = cv2.waitKey(0 if pausa else 200) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            pausa = not pausa
        elif k == ord("p"):
            i = max(i - 1, 0)
        else:
            i += 1
    if sal is not None:
        sal.release()
        print(f"   → {a.video}")
    cv2.destroyAllWindows() if not a.video else None


if __name__ == "__main__":
    sys.exit(main())
