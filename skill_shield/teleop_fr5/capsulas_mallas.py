"""
Cápsulas de colisión del FR5 + OrcaHand AJUSTADAS A LAS MALLAS del gemelo — las usa ModeloColision.

Las cápsulas de siempre (ik_teleop.ModeloColision) iban por la línea entre joints con radios puestos a mano. En el
FR5, como en los UR, el brazo va desplazado de esa línea: la cápsula «brazo» dejaba fuera el 96 % del brazo de
verdad (hasta 15 cm) y la «muñeca» el 60 % (hasta 8,7 cm); la de la mano no contaba con la muñeca de la Orca
(doblada a −65°, 10 cm de mano fuera). Aquí, para cada eslabón:

    puntos de sus mallas (las mismas que dibuja el gemelo: fairino_mjcf.xml y la OrcaHand que incluye) en su
    marco → la cápsula (eje, segmento y radio) que los cubre TODOS con el menor volumen, probando los ejes
    principales y los del eslabón → si partiéndolo en dos el volumen baja bastante, dos (o tres) cápsulas.

Cada cápsula queda FIJA en el marco de su eslabón (marco de fk_marcos: −1 = la base, 0..5 = tras cada joint), así
que con la FK se colocan sin más cuentas. La mano es la envolvente de muchas posturas a la vez (muñeca de la Orca
de punta a punta, dedos abiertos, cerrados, hacia atrás, separados…), en el marco de wrist3: ModeloColision no
sabe cómo está la mano.

Calcularlas lleva unos segundos: se guardan en <mjcf>_capsulas.json junto al MJCF con una clave del MJCF y de las
mallas, y se recalculan solas si cambian (p. ej. el 23-nov, al girar la mano 51°).

    python -m skill_shield.teleop_fr5.capsulas_mallas            # recalcular y ver cuánto cubren
"""
import functools
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

VERSION = 1
PASO = 0.006                  # m entre puntos de las mallas (como choque_mano)
# (nombre de la cápsula para ModeloColision, cuerpo del MJCF, marco de fk_marcos: −1 = T_base, 0..5 = tras el joint)
PIEZAS = (("base", "base_link", -1), ("base", "shoulder_Link", 0), ("brazo", "upperarm_Link", 1),
          ("antebrazo", "forearm_Link", 2), ("muneca", "wrist1_Link", 3), ("muneca", "wrist2_Link", 4),
          ("muneca", "wrist3_Link", 5))
MARCO_MANO = 5                # la mano, en el marco de wrist3 (va atornillada a él)
MAX_CAPSULAS = {"upperarm_Link": 3, "forearm_Link": 3, "mano": 5, "mano_muneca": 3}    # el resto, 2 (mano_muneca: brida intermedia + cámara, 10-dic)
GANANCIA = 0.2                # se parte una cápsula si así su volumen baja al menos esto (fracción)


# ── geometría ──
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _circulo_minimo(Q):
    """(centro, radio) del círculo mínimo que contiene los puntos 2D Q (Welzl iterativo, sobre su envolvente)."""
    Q = np.asarray(Q, float)
    if len(Q) > 3:
        try:
            from scipy.spatial import ConvexHull
            Q = Q[ConvexHull(Q).vertices]
        except Exception:                                # (puntos alineados: todos)
            pass
    Q = Q[np.random.default_rng(0).permutation(len(Q))]

    def dentro(p, c, r):
        return float(np.hypot(*(p - c))) <= r * (1.0 + 1e-9) + 1e-12

    def de_tres(a, b, c):
        ax, ay = a
        bx, by = b
        cx, cy = c
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-15:                               # alineados: el de los dos más lejanos
            pares = [(a, b), (a, c), (b, c)]
            p, q = max(pares, key=lambda pq: float(np.hypot(*(pq[0] - pq[1]))))
            m = 0.5 * (p + q)
            return m, float(np.hypot(*(p - m)))
        ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
        u = np.array([ux, uy])
        return u, float(np.hypot(*(a - u)))

    c, r = Q[0].copy(), 0.0
    for i in range(1, len(Q)):
        if dentro(Q[i], c, r):
            continue
        c, r = Q[i].copy(), 0.0
        for j in range(i):
            if dentro(Q[j], c, r):
                continue
            c = 0.5 * (Q[i] + Q[j])
            r = float(np.hypot(*(Q[i] - c)))
            for k in range(j):
                if not dentro(Q[k], c, r):
                    c, r = de_tres(Q[i], Q[j], Q[k])
    return c, r


def capsula_eje(P, u):
    """La cápsula de eje u que cubre todos los puntos P: radio = el del círculo mínimo de la sección y el segmento
    más corto con ese radio. (a, b, r)."""
    u = _unit(u)
    e1 = _unit(np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]))
    e2 = np.cross(u, e1)
    t = P @ u
    X = np.column_stack([P @ e1, P @ e2])
    c2, r = _circulo_minimo(X)
    h = np.sqrt(np.maximum(r * r - ((X - c2) ** 2).sum(1), 0.0))
    ta, tb = float(np.min(t + h)), float(np.max(t - h))   # el punto de cada lado tiene que caer en su semiesfera
    if ta > tb:                                          # cabe en una esfera (cualquier t entre los dos vale)
        ta = tb = 0.5 * (ta + tb)
    eje = c2[0] * e1 + c2[1] * e2
    return eje + ta * u, eje + tb * u, float(r)


def volumen(a, b, r):
    return math.pi * r * r * float(np.linalg.norm(np.asarray(b) - np.asarray(a))) + 4.0 / 3.0 * math.pi * r ** 3


def _ejes(P):
    c = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - c).T))
    return [V[:, 2], V[:, 1], V[:, 0], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]


def _mejor(P):
    """(a, b, r, volumen) de la mejor cápsula única (la de menor volumen entre los ejes probados)."""
    mejor = None
    for u in _ejes(P):
        a, b, r = capsula_eje(P, u)
        v = volumen(a, b, r)
        if mejor is None or v < mejor[3]:
            mejor = (a, b, r, v)
    return mejor


def ajustar(P, max_capsulas=2, ganancia=GANANCIA, min_puntos=30):
    """Cápsulas [(a, b, r)] que cubren entre todas los puntos P. Empieza con una y la parte en dos o en tres (por
    planos perpendiculares a uno de sus ejes: en tres, p. ej., las dos cabezas de un eslabón y el tubo de en medio)
    mientras eso baje su volumen al menos 'ganancia' y no pase de max_capsulas."""
    P = np.asarray(P, float)
    grupos = [(P, _mejor(P))]
    qs = np.linspace(0.1, 0.9, 17)
    while len(grupos) < max_capsulas:
        mejor = None
        for i, (Pg, f) in enumerate(grupos):
            for u in _ejes(Pg):
                t = Pg @ u
                cortes = [(s,) for s in np.quantile(t, qs)]
                if len(grupos) + 2 <= max_capsulas:      # en tres: dos cortes a la vez
                    cortes += [(s1, s2) for s1 in np.quantile(t, qs[:8]) for s2 in np.quantile(t, qs[9:])]
                for cs in cortes:
                    lim = (-np.inf,) + tuple(cs) + (np.inf,)
                    trozos = [Pg[(t > lim[k]) & (t <= lim[k + 1])] for k in range(len(lim) - 1)]
                    if any(len(x) < min_puntos for x in trozos):
                        continue
                    fs = [_mejor(x) for x in trozos]
                    # ganancia por cápsula añadida: partir en tres tiene que compensar el doble
                    baja = (f[3] - sum(x[3] for x in fs)) / f[3] / (len(trozos) - 1)
                    if mejor is None or baja > mejor[0]:
                        mejor = (baja, i, list(zip(trozos, fs)))
        if mejor is None or mejor[0] < ganancia:
            break
        _, i, nuevos = mejor
        grupos[i:i + 1] = nuevos
    return [(f[0], f[1], f[2]) for _, f in grupos]


def fuera(P, a, b, r):
    """Distancia (n,) de cada punto a la superficie de la cápsula (> 0 = fuera)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip((P - a) @ ab / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - r


# ── mallas ──
def _mjcf(ruta):
    from skill_shield.autonomo.choque_mano import _expandir_includes
    base = os.path.dirname(os.path.abspath(ruta))
    root = ET.parse(ruta).getroot()
    _expandir_includes(root, base)
    comp = root.find("compiler")
    grados = comp is not None and comp.get("angle", "degree") == "degree"
    meshdir = os.path.join(base, comp.get("meshdir", "")) if comp is not None else base
    mallas = {}
    for m in root.iter("mesh"):
        if m.get("file"):
            esc = np.array([float(v) for v in m.get("scale", "1 1 1").split()])
            mallas[m.get("name") or os.path.splitext(os.path.basename(m.get("file")))[0]] = \
                (os.path.join(meshdir, m.get("file")), esc)
    return root, grados, mallas


def clave(ruta):
    """Huella del MJCF (con sus includes) y de las mallas que usa: si cambia, las cápsulas se recalculan."""
    root, _, mallas = _mjcf(ruta)
    h = hashlib.sha1(f"v{VERSION}:{PASO}:{GANANCIA}:{sorted(MAX_CAPSULAS.items())}".encode())
    h.update(ET.tostring(root))
    for nombre, (archivo, esc) in sorted(mallas.items()):
        tam = os.path.getsize(archivo) if os.path.exists(archivo) else -1
        h.update(f"{nombre}:{os.path.basename(archivo)}:{tam}:{esc.tolist()}".encode())
    return h.hexdigest()


class _Muestras:
    """Puntos de cada malla (una vez) y los de un cuerpo o del subárbol de la mano en una postura."""

    def __init__(self, ruta, paso=PASO):
        from skill_shield.autonomo.choque_mano import leer_stl, muestrear
        self.root, self.grados, self.mallas = _mjcf(ruta)
        self.cuerpos = {b.get("name"): b for b in self.root.iter("body")}
        self.paso = paso
        self._rng = np.random.default_rng(0)
        self._cache = {}
        self._leer, self._muestrear = leer_stl, muestrear

    def malla(self, nombre):
        if nombre not in self._cache:
            archivo, esc = self.mallas[nombre]
            self._cache[nombre] = (self._muestrear(self._leer(archivo) * esc, self.paso, self._rng)
                                   if os.path.exists(archivo) else np.zeros((0, 3)))
        return self._cache[nombre]

    def _geoms(self, b, T):
        from skill_shield.autonomo.choque_mano import _T_local
        out = []
        for g in b.findall("geom"):
            nm = g.get("mesh")
            if nm and nm in self.mallas:
                Tg = T @ _T_local(g, self.grados)
                out.append(self.malla(nm) @ Tg[:3, :3].T + Tg[:3, 3])
        return out

    def cuerpo(self, nombre):
        """Las mallas del propio cuerpo (sin sus hijos), en su marco."""
        P = self._geoms(self.cuerpos[nombre], np.eye(4))
        return np.vstack(P) if P else np.zeros((0, 3))

    def mano(self, angulos, solo=None):
        """La mano (subárbol de mano_mount) en el marco de wrist3, con los joints en 'angulos' {nombre: rad}
        (como choque_mano.nube_mano). solo: si se da, solo los cuerpos cuyo nombre lo cumple."""
        from skill_shield.autonomo.choque_mano import CUERPO_MANO, _rot, _T_local

        def giro(b):
            T = np.eye(4)
            for j in b.findall("joint"):
                a = angulos.get(j.get("name"), 0.0)
                if a == 0.0 or j.get("type", "hinge") != "hinge":
                    continue
                p = np.array([float(v) for v in j.get("pos", "0 0 0").split()])
                G = np.eye(4)
                G[:3, :3] = _rot([float(v) for v in j.get("axis", "0 0 1").split()], a)
                G[:3, 3] = p - G[:3, :3] @ p
                T = T @ G
            return T

        def rec(b, T):
            T = T @ giro(b)
            out = self._geoms(b, T) if solo is None or solo(b.get("name") or "") else []
            for h in b.findall("body"):
                out.extend(rec(h, T @ _T_local(h, self.grados)))
            return out
        raiz = self.cuerpos[CUERPO_MANO]
        P = rec(raiz, _T_local(raiz, self.grados))
        return np.vstack(P) if P else np.zeros((0, 3))

    def rangos_mano(self):
        """{joint de la mano: (mín, máx)} del MJCF."""
        from skill_shield.autonomo.choque_mano import CUERPO_MANO
        out = {}

        def rec(b):
            for j in b.findall("joint"):
                if j.get("range") and j.get("type", "hinge") == "hinge":
                    lo, hi = (float(v) for v in j.get("range").split())
                    k = math.pi / 180.0 if self.grados else 1.0
                    out[j.get("name")] = (lo * k, hi * k)
            for h in b.findall("body"):
                rec(h)
        rec(self.cuerpos[CUERPO_MANO])
        return out


def posturas_mano(rangos, n_azar=40, semilla=0):
    """Posturas de la mano que se envuelven: la muñeca de la Orca de punta a punta por los dedos abiertos, cerrados,
    hacia atrás, en L, en gancho, separados y juntos (con el pulgar a un lado y al otro), y unas cuantas al azar."""
    def lim(nombre, cual):
        return rangos[nombre][0 if cual == "min" else 1] if nombre in rangos else 0.0
    dedos = [n for n in rangos if n != "right_wrist"]
    plantillas = [{}]
    por_tipo = lambda sufijo: [n for n in dedos if n.endswith(sufijo)]      # noqa: E731
    mcp, pip, abd = por_tipo("-mcp"), por_tipo("-pip"), por_tipo("-abd")
    plantillas += [{n: lim(n, "min") for n in mcp + pip},                        # hacia atrás
                   {n: lim(n, "max") for n in mcp + pip},                        # puño
                   {**{n: lim(n, "max") for n in mcp}, **{n: lim(n, "min") for n in pip}},   # en L
                   {n: lim(n, "max") for n in pip},                              # gancho
                   {n: lim(n, "min") for n in abd},                              # juntos / separados
                   {n: lim(n, "max") for n in abd}]
    pulgar = [n for n in dedos if n in ("right_t-cmc", "right_t-abd")]
    con_pulgar = []
    for p in plantillas:
        for cual in ("min", "max"):
            con_pulgar.append({**p, **{n: lim(n, cual) for n in pulgar}})
    w = rangos.get("right_wrist", (0.0, 0.0))
    out = [{**p, "right_wrist": float(a)} for a in np.linspace(w[0], w[1], 7) for p in plantillas + con_pulgar]
    rng = np.random.default_rng(semilla)
    for _ in range(n_azar):
        out.append({n: float(rng.uniform(*rangos[n])) for n in rangos})
    return out


def calcular(ruta, verbose=False):
    """Ajusta las cápsulas a las mallas del MJCF. dict(version, clave, piezas=[dict(nombre, cuerpo, marco, a, b, r)],
    cobertura={cuerpo: máximo fuera (m)})."""
    from skill_shield.autonomo.choque_mano import reducir
    M = _Muestras(ruta)
    piezas, cob = [], {}
    nubes = [(nombre, cuerpo, marco, M.cuerpo(cuerpo)) for nombre, cuerpo, marco in PIEZAS if cuerpo in M.cuerpos]
    rangos = M.rangos_mano()
    # la mano, como siempre (rejilla anclada donde iba antes de la brida intermedia: sus cápsulas, las de antes 8 mm más
    # allá), y aparte su propia cápsula para la brida intermedia, el soporte y la cámara de la muñeca (10-dic): si no,
    # la cámara, a 11 cm del eje, se llevaba una de las de la mano y las demás salían más gordas
    from skill_shield.autonomo.choque_mano import CUERPO_MANO, MANO_MOUNT_REFERENCIA, PIEZAS_MUNECA, _T_local
    off = (_T_local(M.cuerpos[CUERPO_MANO], M.grados)[:3, 3] - MANO_MOUNT_REFERENCIA) if CUERPO_MANO in M.cuerpos \
        else np.zeros(3)
    P = np.vstack([M.mano(a, solo=lambda n: n not in PIEZAS_MUNECA) for a in posturas_mano(rangos)])
    nubes.append(("mano", "mano", MARCO_MANO, reducir(P - off, PASO) + off))
    Pc = M.mano({}, solo=lambda n: n in PIEZAS_MUNECA)
    if len(Pc):
        nubes.append(("mano", "mano_muneca", MARCO_MANO, reducir(Pc - off, PASO) + off))
    for nombre, cuerpo, marco, P in nubes:
        if not len(P):
            continue
        caps = ajustar(P, MAX_CAPSULAS.get(cuerpo, 2))
        d = np.min([fuera(P, a, b, r) for a, b, r in caps], axis=0)
        cob[cuerpo] = float(d.max())
        for a, b, r in caps:
            piezas.append(dict(nombre=nombre, cuerpo=cuerpo, marco=int(marco), a=[round(float(v), 5) for v in a],
                               b=[round(float(v), 5) for v in b], r=round(float(r) + 1e-5, 5)))
        if verbose:
            print(f"   {cuerpo:14s} {len(P):6d} puntos → {len(caps)} cápsula(s) · radios "
                  + ", ".join(f"{r * 100:.1f}" for _, _, r in caps) + f" cm · lo más fuera: {d.max() * 1000:+.1f} mm")
    return dict(version=VERSION, clave=clave(ruta), mjcf=os.path.basename(ruta), paso=PASO, piezas=piezas,
                cobertura=cob)


def ruta_cache(ruta):
    base, _ = os.path.splitext(os.path.abspath(ruta))
    return base + "_capsulas.json"


@functools.lru_cache(maxsize=8)
def capsulas_de(ruta):
    """[(nombre, marco, a (3,), b (3,), r)] de las cápsulas ajustadas del MJCF: del archivo de caché si su clave
    coincide; si no, se calculan (unos segundos) y se guarda."""
    ruta = os.path.abspath(ruta)
    cache, k = ruta_cache(ruta), clave(ruta)
    datos = None
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as f:
                datos = json.load(f)
        except (OSError, ValueError):
            datos = None
    if not datos or datos.get("clave") != k or datos.get("version") != VERSION:
        print(f"⚙️  Colisiones: ajustando las cápsulas a las mallas de {os.path.basename(ruta)} (una vez, unos segundos)…")
        datos = calcular(ruta)
        try:
            with open(cache, "w", encoding="utf-8") as f:
                json.dump(datos, f, indent=1, ensure_ascii=False)
        except OSError as e:
            print(f"   (no se ha podido guardar {cache}: {e}; se recalcularán la próxima vez)")
    return [(p["nombre"], int(p["marco"]), np.array(p["a"], float), np.array(p["b"], float), float(p["r"]))
            for p in datos["piezas"]]


def _main():
    import argparse
    import sys
    sys.path.insert(0, os.getcwd())
    ap = argparse.ArgumentParser(description="Cápsulas de colisión ajustadas a las mallas del gemelo")
    ap.add_argument("mjcf", nargs="?", default=None, help="por defecto, RUTA_XML de config.py")
    a = ap.parse_args()
    if a.mjcf is None:
        from config import RUTA_XML
        a.mjcf = RUTA_XML
    print(f"Ajustando las cápsulas a las mallas de {a.mjcf}…")
    datos = calcular(a.mjcf, verbose=True)
    with open(ruta_cache(a.mjcf), "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=1, ensure_ascii=False)
    capsulas_de.cache_clear()
    print(f"✅ {len(datos['piezas'])} cápsulas → {ruta_cache(a.mjcf)}")


if __name__ == "__main__":
    _main()
