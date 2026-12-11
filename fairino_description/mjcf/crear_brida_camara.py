#!/usr/bin/env python3
"""
Brida intermedia + soporte de la cámara de la muñeca (OAK-D Pro, la cámara A) para el gemelo de MuJoCo.
GENERA brida_camara.xml, que fairino_mjcf.xml incluye DENTRO de mano_mount (10-dic-2026).

Montaje real (fotos y STL del 10-dic, confirmado por Andrés):
    brida del FR5 → brida intermedia (8 mm, 4 × M6 en PCD 50) → OrcaHand
    soporte de la cámara atornillado ENCIMA de la lengüeta de la brida (lado de la mano, 2 × M4)
    OAK-D Pro atornillada a las dos torretas del soporte (VESA 75 mm, M4) con la cara mirando hacia donde
    apuntan los dedos, en el lado del pulgar de la mano.

Por qué cuelga de mano_mount (y no de wrist3_Link): todo lo que necesita «la mano» la busca en el subárbol de
mano_mount (choques con el propio brazo y el entorno en choque_mano.py, el límite del J4, las piezas que se quitan
del mapa, lo que tapa a la cámara de cabeza, el URDF y las esferas de cuRobo). Así la brida y la cámara entran en
todo eso solas. Se coloca con su pose respecto a la BRIDA DEL FR5 (es lo que se monta), pasada al marco de
mano_mount con la pose de mano_mount que haya en fairino_mjcf.xml.

Mallas (en metros, fairino_description/meshes/): brida_intermedia.stl y soporte_camara_muneca.stl (los STL de
OpenSCAD del 10-dic pasados de mm a m) y oakd_pro.stl (caja de 97 × 29,5 × 22,9 mm con las esquinas redondeadas).

Giro de la lengüeta: la brida va atornillada con los 4 M6 de la brida del FR5, que en el modelo (marco de wrist3)
están a 23°, 113°, 203° y 293° (pasador a 158°). La lengüeta cae entre dos tornillos: 68°, 158°, 248° o 338°. El
lado del pulgar de la mano del gemelo está a 219° (mano_mount girada −51°): la posición de tornillos más cercana es
248°, la de por defecto. La calibración de la cámara de la muñeca dice dónde está de verdad:
    python fairino_description/mjcf/crear_brida_camara.py --desde-calibracion
lee calibraciones/datos/camara_muneca.json, dice a qué ángulo está la cámara y, si cuadra con otra posición de
tornillos, vuelve a generar brida_camara.xml con ella.

Uso:
    python fairino_description/mjcf/crear_brida_camara.py                      # con LENGUETA_DEG
    python fairino_description/mjcf/crear_brida_camara.py --lengueta-deg 158
    python fairino_description/mjcf/crear_brida_camara.py --comprobar          # solo dice dónde queda la cámara
    python fairino_description/mjcf/crear_brida_camara.py --desde-calibracion  # con la calibración de la muñeca
"""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
MJCF = os.path.join(AQUI, "fairino_mjcf.xml")
SALIDA = os.path.join(AQUI, "brida_camara.xml")

# ── medidas (m) ──
CARA_BRIDA_FR5 = 0.102          # cara de la brida del FR5 en el marco de wrist3 (site «flange»)
BRIDA_GROSOR = 0.008            # brida intermedia
SOPORTE_EN_BRIDA = 0.008        # el soporte apoya ENCIMA de la lengüeta (cara de arriba de la brida)
TORRETAS_Z = 0.018              # cara de las torretas en el marco del soporte (ahí apoya la espalda de la OAK-D)
CAMARA_Y = 0.113                # centro de la OAK-D (agujeros VESA) en el soporte: 113 mm del eje de la brida
OAK_TAM = (0.097, 0.0295, 0.0229)   # ancho, alto, fondo de la OAK-D Pro
# ángulo de la lengüeta (dirección del eje de la brida a la cámara) en el marco de wrist3, en grados
LENGUETA_DEG = 248.0
TORNILLOS_DEG = (68.0, 158.0, 248.0, 338.0)   # donde puede caer la lengüeta (entre dos M6 de la brida del FR5)
# Orientación de la imagen: «fuera» = el abajo de la imagen (y de OpenCV) apunta hacia fuera, lejos del eje de la
# brida (la mano sale por arriba de la imagen); «dentro», al revés. Lo fija la calibración (solo afecta al dibujo de
# la vista de la cámara en el gemelo y al valor de partida de la calibración)
IMAGEN_ABAJO = "fuera"
# masas (kg): brida y soporte impresos (≈ 1,25 g/cm³ con relleno alto), OAK-D Pro 91 g (hoja de Luxonis)
MASAS = dict(brida=0.040, soporte=0.060, camara=0.091)
# campo de visión vertical de la cámara de color a 640x480 (F_PX = 465 px): 2·atan(240/465)
FOVY_DEG = 54.6


# ── geometría ──
def _quat_a_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_a_quat(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def _T(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _Rz(grados):
    a = math.radians(grados)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def T_w3_mano_mount(ruta=MJCF):
    """Pose de mano_mount en wrist3_Link según el MJCF (pos + quat)."""
    for b in ET.parse(ruta).getroot().iter("body"):
        if b.get("name") == "mano_mount":
            p = [float(v) for v in b.get("pos", "0 0 0").split()]
            q = [float(v) for v in b.get("quat", "1 0 0 0").split()]
            return _T(_quat_a_R(q), p)
    raise ValueError(f"{ruta}: no hay <body name='mano_mount'>")


def T_w3_brida(lengueta_deg=LENGUETA_DEG):
    """Marco de la brida intermedia (el de su STL: origen en el centro, z hacia la mano, lengüeta hacia +y) en el
    marco de wrist3: sobre la cara de la brida del FR5, girada para que la lengüeta apunte a lengueta_deg."""
    return _T(_Rz(float(lengueta_deg) - 90.0), [0.0, 0.0, CARA_BRIDA_FR5])


def T_brida_camara_optica(imagen_abajo=IMAGEN_ABAJO):
    """Cámara de color (convenio de OpenCV: x a la derecha, y hacia abajo, z hacia delante) en el marco de la brida
    intermedia: en el centro de la cara de cristal de la OAK-D, mirando hacia los dedos (+z)."""
    p = [0.0, CAMARA_Y, SOPORTE_EN_BRIDA + TORRETAS_Z + OAK_TAM[2]]
    R = np.eye(3) if imagen_abajo == "fuera" else np.diag([-1.0, -1.0, 1.0])
    return _T(R, p)


def T_w3_camara_modelo(lengueta_deg=LENGUETA_DEG, imagen_abajo=IMAGEN_ABAJO):
    """La cámara de la muñeca (OpenCV) en el marco de wrist3 según el modelo (antes de calibrarla)."""
    return T_w3_brida(lengueta_deg) @ T_brida_camara_optica(imagen_abajo)


def _fmt(v, n=6):
    return " ".join(f"{float(x):.{n}f}" for x in v)


def generar(lengueta_deg=LENGUETA_DEG, imagen_abajo=IMAGEN_ABAJO, ruta_mjcf=MJCF, salida=SALIDA):
    """Escribe brida_camara.xml (el cuerpo «brida_camara», en el marco de mano_mount). Devuelve su texto."""
    T_mm_b = np.linalg.inv(T_w3_mano_mount(ruta_mjcf)) @ T_w3_brida(lengueta_deg)
    pos, quat = T_mm_b[:3, 3], _R_a_quat(T_mm_b[:3, :3])
    oak_c = [0.0, CAMARA_Y, SOPORTE_EN_BRIDA + TORRETAS_Z]               # espalda de la OAK-D (su malla va de 0 a fondo)
    Tc = T_brida_camara_optica(imagen_abajo)
    # MuJoCo: la cámara mira por −z con +y hacia arriba (OpenCV: +z delante, +y abajo) → giro de 180° en x
    q_mj = _R_a_quat(Tc[:3, :3] @ np.diag([1.0, -1.0, -1.0]))
    q_cv = _R_a_quat(Tc[:3, :3])
    cara = SOPORTE_EN_BRIDA + TORRETAS_Z + OAK_TAM[2]
    lentes = "\n".join(
        f'    <geom name="oak_lente_{n}" type="cylinder" size="{r:.4f} 0.0006" pos="{x:.4f} {CAMARA_Y:.4f} '
        f'{cara + 0.0006:.4f}" material="oak_lente" contype="0" conaffinity="0" mass="0"/>'
        for n, x, r in (("izq", -0.0375, 0.0045), ("color", 0.0, 0.0055), ("der", 0.0375, 0.0045)))
    texto = f"""<!--
  GENERADO por crear_brida_camara.py (no editar a mano: cambiad sus parámetros y volved a ejecutarlo).
  Brida intermedia (8 mm) + soporte + OAK-D Pro de la muñeca (cámara A), colgando de mano_mount.
  Lengüeta a {float(lengueta_deg):.1f}° en el marco de wrist3 (posiciones de tornillos: 68/158/248/338°);
  imagen con el abajo hacia «{imagen_abajo}». Marco del cuerpo = el del STL de la brida: origen en su centro, z hacia
  la mano, lengüeta hacia +y.
  Site «camara_muneca»: la cámara de color con el convenio de OpenCV (x derecha, y abajo, z delante); lo usa el
  programa como valor de partida hasta que se calibra (calibraciones/datos/camara_muneca.json).
-->
<mujoco model="brida_camara">
  <body name="brida_camara" pos="{_fmt(pos)}" quat="{_fmt(quat)}" gravcomp="1">
    <geom name="brida_intermedia" type="mesh" mesh="brida_intermedia" material="brida_pla" mass="{MASAS['brida']}"/>
    <body name="soporte_camara_muneca" pos="0 0 {SOPORTE_EN_BRIDA:.4f}" gravcomp="1">
      <geom name="soporte_camara_muneca" type="mesh" mesh="soporte_camara_muneca" material="brida_pla" mass="{MASAS['soporte']}"/>
    </body>
    <body name="oakd_muneca" pos="{_fmt(oak_c, 4)}" gravcomp="1">
      <geom name="oakd_muneca" type="mesh" mesh="oakd_pro" material="oak_carcasa" mass="{MASAS['camara']}"/>
      <geom name="oak_cristal" type="box" size="{OAK_TAM[0] / 2 - 0.003:.4f} {OAK_TAM[1] / 2 - 0.003:.4f} 0.0003"
            pos="0 0 {OAK_TAM[2] + 0.0003:.4f}" material="oak_cristal" contype="0" conaffinity="0" mass="0"/>
    </body>
{lentes}
    <site name="camara_muneca" pos="{_fmt(Tc[:3, 3], 4)}" quat="{_fmt(q_cv)}" size="0.004" rgba="0 1 1 1" group="4"/>
    <camera name="camara_muneca" pos="{_fmt(Tc[:3, 3], 4)}" quat="{_fmt(q_mj)}" fovy="{FOVY_DEG}"/>
  </body>
</mujoco>
"""
    with open(salida, "w", encoding="utf-8") as f:
        f.write(texto)
    return texto


def angulo_camara(T_w3_cam):
    """Ángulo (°, marco de wrist3) de la dirección eje de la brida → centro de la cámara."""
    p = np.asarray(T_w3_cam, float)[:3, 3]
    return math.degrees(math.atan2(p[1], p[0])) % 360.0


def tornillo_mas_cercano(grados):
    """(posición de tornillos más cercana, diferencia en °)."""
    d = {t: abs((float(grados) - t + 180.0) % 360.0 - 180.0) for t in TORNILLOS_DEG}
    t = min(d, key=d.get)
    return t, d[t]


def _imprimir(T, titulo):
    ang = angulo_camara(T)
    print(f"{titulo}: cámara en ({1000 * T[0, 3]:+.1f}, {1000 * T[1, 3]:+.1f}, {1000 * T[2, 3]:+.1f}) mm del "
          f"origen de wrist3 ({1000 * (T[2, 3] - CARA_BRIDA_FR5):.1f} mm por delante de la brida del FR5, a "
          f"{1000 * math.hypot(T[0, 3], T[1, 3]):.1f} mm del eje), ángulo {ang:.1f}°, mira hacia "
          f"{np.round(T[:3, 2], 3).tolist()}")


def main():
    ap = argparse.ArgumentParser(description="Brida intermedia + cámara de la muñeca para el gemelo (brida_camara.xml)")
    ap.add_argument("--lengueta-deg", type=float, default=None,
                    help=f"ángulo de la lengüeta en el marco de wrist3 (por defecto {LENGUETA_DEG:.0f}; "
                         f"posiciones de tornillos: {', '.join(f'{t:.0f}' for t in TORNILLOS_DEG)})")
    ap.add_argument("--imagen-abajo", choices=("fuera", "dentro"), default=None)
    ap.add_argument("--comprobar", action="store_true", help="solo dice dónde queda la cámara (no escribe nada)")
    ap.add_argument("--desde-calibracion", nargs="?", const="calibraciones/datos/camara_muneca.json", default=None,
                    metavar="JSON", help="usa la calibración de la cámara de la muñeca para el giro de la lengüeta")
    a = ap.parse_args()
    lengueta = LENGUETA_DEG if a.lengueta_deg is None else float(a.lengueta_deg)
    imagen = IMAGEN_ABAJO if a.imagen_abajo is None else a.imagen_abajo
    if a.desde_calibracion:
        raiz = os.path.dirname(os.path.dirname(AQUI))
        ruta = a.desde_calibracion if os.path.isabs(a.desde_calibracion) else os.path.join(raiz, a.desde_calibracion)
        with open(ruta, encoding="utf-8") as f:
            d = json.load(f)
        T_cal = np.asarray(d["T_brida_cam"], float)
        _imprimir(T_cal, "Calibración")
        ang = angulo_camara(T_cal)
        t, dif = tornillo_mas_cercano(ang)
        # la lengüeta apunta al centro de la cámara (está en el eje de la lengüeta)
        print(f"   → la lengüeta está a {ang:.1f}°; posición de tornillos más cercana: {t:.0f}° ({dif:.1f}° de diferencia)")
        if dif > 12.0:
            print("⚠️  La cámara no cae en ninguna posición de tornillos (más de 12°): revisad el montaje o la calibración."
                  " No cambio el gemelo.")
            return 1
        lengueta = t
        # el abajo de la imagen: hacia fuera del eje (como el modelo) o hacia dentro
        y_cam = T_cal[:3, 1]
        radial = np.array([T_cal[0, 3], T_cal[1, 3], 0.0])
        imagen = "fuera" if float(y_cam @ radial) >= 0.0 else "dentro"
        print(f"   → imagen con el abajo hacia «{imagen}» del eje de la brida")
    T_mod = T_w3_camara_modelo(lengueta, imagen)
    _imprimir(T_mod, f"Modelo (lengüeta {lengueta:.0f}°)")
    if a.comprobar:
        return 0
    generar(lengueta, imagen)
    # ./arrancar_nivel6.sh vuelve a ajustar las esferas de cuRobo si fairino_mjcf.xml es más nuevo que
    # curobo_fr5/fr5_orca.yml: que se entere de que ha cambiado lo que incluye
    mjcf = os.path.join(AQUI, "fairino_mjcf.xml")
    if os.path.exists(mjcf):
        os.utime(mjcf)
    print(f"✓ Escrito {os.path.relpath(SALIDA, os.getcwd())}. Después: ./arrancar_nivel6.sh vuelve a ajustar las "
          "esferas de cuRobo (el MJCF es más nuevo que curobo_fr5/fr5_orca.yml) y "
          "python calibraciones/comprobar_zonas_j5j6.py dice si las zonas prohibidas J5-J6 siguen valiendo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
