"""
¿Las ZONAS PROHIBIDAS J5-J6 (config.FR5_ZONAS_PROHIBIDAS_DEG) protegen la brida intermedia y la cámara de la muñeca?

La OAK-D de la muñeca va en una lengüeta de la brida intermedia, a ~11 cm del eje de la brida y pegada a ella. Con la
muñeca muy doblada (|J5| grande) esa lengüeta y la cámara se acercan al giro del J4 (wrist1_Link) y, según J6, pueden
dar con él. Ese hueco solo depende de J5 y J6 (el giro del J4 va justo antes de ellos), así que se calcula en una tabla
J5 × J6 con las mallas del gemelo (fairino_mjcf.xml con brida_camara.xml) y se mira:
  · qué posturas (J5, J6) dejan la brida, el soporte o la cámara a menos de --umbral-cm del giro del J4, contando con
    el conector USB de la cámara (no está en el gemelo: una caja de --conector-mm por CADA extremo de la cámara, porque
    el cable puede salir por uno u otro según cómo se monte), y
  · si TODAS esas posturas caen dentro de alguna zona prohibida de config.py. Si no, propone zonas que las cubren.

Con la mano no hace falta: su saliente (la caja de la electrónica, que no está en el gemelo) es la zona MEDIDA del 9-dic,
que se mantiene. Contra el antebrazo y el brazo el hueco depende también de J4 y lo vigila el planificador con las
mallas (la nube de la mano ya lleva la brida y la cámara).

Uso (después de cambiar la cámara de sitio o de regenerar el gemelo con crear_brida_camara.py --desde-calibracion):
    python calibraciones/comprobar_zonas_j5j6.py                    # paso 2,5°, umbral 3 cm, conector 30 mm
    python calibraciones/comprobar_zonas_j5j6.py --paso 5 --umbral-cm 3.5
Sale con código 0 si las zonas de config.py cubren todo; 1 si no (y escribe las que lo harían).
"""
import argparse
import math
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

CUERPO_CAMARA = "oakd_muneca"


def _T_cuerpo_en_wrist3(ruta, cuerpo):
    """Pose del cuerpo del MJCF en el marco de wrist3_Link (los cuerpos que cuelgan de la brida no tienen joints por
    medio). None si no está. Leyendo el XML, sin mujoco (como camara_muneca.T_brida_cam_modelo)."""
    import xml.etree.ElementTree as ET
    from skill_shield.autonomo.choque_mano import _T_local, _expandir_includes
    root = ET.parse(ruta).getroot()
    _expandir_includes(root, os.path.dirname(os.path.abspath(ruta)))
    comp = root.find("compiler")
    grados = comp is not None and comp.get("angle", "degree") == "degree"
    w3 = next((b for b in root.iter("body") if b.get("name") == "wrist3_Link"), None)

    def buscar(b, T):
        for h in b.findall("body"):
            Th = T @ _T_local(h, grados)
            if h.get("name") == cuerpo:
                return Th
            r = buscar(h, Th)
            if r is not None:
                return r
        return None
    return None if w3 is None else buscar(w3, np.eye(4))


def _caja(lo, hi, paso):
    """Puntos en la superficie de la caja [lo, hi] (3,), separados ~paso."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ejes = [np.linspace(lo[k], hi[k], max(2, int(math.ceil((hi[k] - lo[k]) / paso)) + 1)) for k in range(3)]
    X, Y, Z = np.meshgrid(*ejes, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    borde = np.zeros(len(P), bool)
    for k in range(3):
        borde |= np.isclose(P[:, k], lo[k]) | np.isclose(P[:, k], hi[k])
    return P[borde]


def nube_muneca(ruta, paso=0.004, conector_m=0.03, conector_seccion=(0.014, 0.010)):
    """Puntos (marco de wrist3) de la brida intermedia, el soporte y la cámara de la muñeca y, si conector_m > 0, los
    conectores USB (cajas de conector_m de largo, con la sección dada, saliendo por los dos extremos de la cámara a
    media altura). Vacío si el MJCF no tiene la brida."""
    from skill_shield.autonomo.choque_mano import PIEZAS_MUNECA, nube_mano
    P = nube_mano(ruta, (), paso, 0, solo=lambda n: n in PIEZAS_MUNECA)
    if not len(P) or conector_m <= 0:
        return P
    T = _T_cuerpo_en_wrist3(ruta, CUERPO_CAMARA)
    if T is None:
        return P
    from skill_shield.autonomo.choque_mano import leer_stl
    base = os.path.join(os.path.dirname(os.path.abspath(ruta)), "..", "meshes", "oakd_pro.stl")
    V = (np.asarray(leer_stl(base), float).reshape(-1, 3) if os.path.exists(base)
         else np.array([[-0.0485, -0.01475, 0], [0.0485, 0.01475, 0.0229]]))
    lo, hi = V.min(0), V.max(0)
    cy, cz = (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2
    sy, sz = conector_seccion[0] / 2, conector_seccion[1] / 2
    cajas = [_caja((hi[0], cy - sy, cz - sz), (hi[0] + conector_m, cy + sy, cz + sz), paso),
             _caja((lo[0] - conector_m, cy - sy, cz - sz), (lo[0], cy + sy, cz + sz), paso)]
    C = np.vstack(cajas)
    return np.vstack([P, C @ T[:3, :3].T + T[:3, 3]])


def tabla_huecos(ruta, P, j5_deg, j6_deg, cadena=None, cota=0.15, paso_nube=0.004):
    """Hueco (m) de los puntos P (marco de wrist3) al giro del J4 (malla de wrist1_Link) en cada (J5, J6) de la
    rejilla (grados del MJCF). Más de 'cota' → cota."""
    from scipy.spatial import cKDTree
    from skill_shield.autonomo.choque_mano import nubes_mjcf, reducir
    from skill_shield.teleop_fr5.cinematica import cargar_cadena
    cad = cadena or cargar_cadena(ruta, verbose=False)
    arbol = cKDTree(nubes_mjcf(ruta, paso_nube)["wrist1_Link"])
    G = reducir(P, 0.02)
    out = np.full((len(j5_deg), len(j6_deg)), cota)
    q = np.zeros(6)
    for a, q5 in enumerate(j5_deg):
        for b, q6 in enumerate(j6_deg):
            q[4], q[5] = math.radians(q5), math.radians(q6)
            m = cad.fk_marcos(q)
            T = np.linalg.inv(m[3]) @ m[5]
            dg, _ = arbol.query(G @ T[:3, :3].T + T[:3, 3], distance_upper_bound=cota + 0.035)
            if np.all(np.isinf(dg)):
                continue
            d, _ = arbol.query(P @ T[:3, :3].T + T[:3, 3], distance_upper_bound=cota)
            out[a, b] = min(float(d.min()), cota)
    return out


def a_controladora(j_mjcf_deg, joint, cfg):
    """Grados del MJCF → grados de la controladora del joint (1-6): q_FR5 = SIGNO · q + OFFSET."""
    s = float(cfg.get("FR5_SIGNO", (1,) * 6)[joint - 1])
    o = float(cfg.get("FR5_OFFSET_DEG", (0,) * 6)[joint - 1])
    return s * np.asarray(j_mjcf_deg, float) + o


def cubiertas(riesgo, j5c, j6c, zonas):
    """Máscara de las celdas de riesgo que NO caen en ninguna zona (solo se miran zonas de J5 y J6)."""
    from skill_shield.hardware.fr5_servo import en_zona_prohibida
    A, B = np.meshgrid(j5c, j6c, indexing="ij")
    Q = np.zeros((A.size, 6))
    Q[:, 4], Q[:, 5] = A.ravel(), B.ravel()
    solo_j5j6 = [z for z in zonas or () if all(int(j) in (5, 6) for j, _, _ in z)]
    dentro = en_zona_prohibida(Q, solo_j5j6).reshape(A.shape)
    return riesgo & ~dentro


def proponer_zonas(riesgo, j5c, j6c, margen=5.0, tope=175.0):
    """Rectángulos [(J5 mín, máx), (J6 mín, máx)] (grados de la controladora) que cubren las celdas de riesgo: uno
    por grupo conectado, con 'margen' grados por cada lado y sin pasar de ±tope."""
    from scipy import ndimage
    etiquetas, n = ndimage.label(riesgo, structure=np.ones((3, 3), bool))
    out = []
    for k in range(1, n + 1):
        a, b = np.nonzero(etiquetas == k)
        r5 = (max(float(j5c[a].min()) - margen, -tope), min(float(j5c[a].max()) + margen, tope))
        r6 = (max(float(j6c[b].min()) - margen, -tope), min(float(j6c[b].max()) + margen, tope))
        out.append(((5, round(r5[0], 1), round(r5[1], 1)), (6, round(r6[0], 1), round(r6[1], 1))))
    return sorted(out)


def comprobar(cfg, ruta=None, paso_deg=2.5, umbral=0.03, conector_m=0.03, margen_deg=5.0, verbose=True):
    """(ok, info). info: tabla, rejillas (grados de la controladora), riesgo, sin_cubrir, propuestas, hueco_min."""
    ruta = ruta or cfg["RUTA_XML"]
    t0 = time.time()
    P = nube_muneca(ruta, conector_m=conector_m)
    if not len(P):
        if verbose:
            print("El gemelo no tiene la brida de la cámara (brida_camara.xml): nada que comprobar.")
        return True, {}
    j5 = np.arange(-175.0, 175.0 + 1e-9, paso_deg)
    j6 = np.arange(-175.0, 175.0 + 1e-9, paso_deg)
    tabla = tabla_huecos(ruta, P, j5, j6)
    j5c, j6c = a_controladora(j5, 5, cfg), a_controladora(j6, 6, cfg)
    riesgo = tabla < umbral
    zonas = list(cfg.get("FR5_ZONAS_PROHIBIDAS_DEG") or [])
    falta = cubiertas(riesgo, j5c, j6c, zonas)
    propuestas = proponer_zonas(riesgo, j5c, j6c, margen_deg)
    info = dict(tabla=tabla, j5=j5c, j6=j6c, riesgo=riesgo, sin_cubrir=falta, propuestas=propuestas,
                hueco_min=float(tabla.min()), segundos=time.time() - t0)
    if verbose:
        i, k = np.unravel_index(int(np.argmin(tabla)), tabla.shape)
        print(f"Brida + soporte + cámara{f' + conector USB de {conector_m * 1000:.0f} mm' if conector_m > 0 else ''} "
              f"contra el giro del J4, J5 × J6 cada {paso_deg:g}° ({info['segundos']:.0f} s):")
        print(f"  hueco mínimo {tabla.min() * 100:.1f} cm (J5 {j5c[i]:.0f}°, J6 {j6c[k]:.0f}°); "
              f"{int(riesgo.sum())} posturas a menos de {umbral * 100:.1f} cm")
        if falta.any():
            a, b = np.nonzero(falta)
            print(f"  ✗ {int(falta.sum())} de ellas NO están en ninguna zona prohibida "
                  f"(J5 {j5c[a].min():.0f}..{j5c[a].max():.0f}°, J6 {j6c[b].min():.0f}..{j6c[b].max():.0f}°)")
        else:
            print("  ✓ todas están dentro de las zonas prohibidas de config.py")
        print("  Zonas que las cubren (con ±{:g}°):".format(margen_deg))
        for z in propuestas:
            print(f"    {z},")
    return not falta.any(), info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paso", type=float, default=2.5, help="grados entre puntos de la tabla (2,5)")
    ap.add_argument("--umbral-cm", type=float, default=3.0, help="hueco mínimo con el giro del J4 (3 cm)")
    ap.add_argument("--conector-mm", type=float, default=30.0,
                    help="largo del conector USB por cada extremo de la cámara (30 mm; 0 = sin él)")
    ap.add_argument("--margen", type=float, default=5.0, help="grados de más por cada lado de las zonas propuestas")
    ap.add_argument("--mjcf", default=None, help="otro MJCF (por defecto el de config.RUTA_XML)")
    a = ap.parse_args()
    import config
    cfg = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    ok, _ = comprobar(cfg, a.mjcf, a.paso, a.umbral_cm / 100.0, a.conector_mm / 1000.0, a.margen)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
