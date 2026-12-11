"""
Herramientas SIN marcadores con el YOLO de segmentación — paso 12 de la hoja de ruta.

El modelo (yolo_herramientas/modelos/*.pt, entrenado con yolo_herramientas/) da en cada imagen de la cámara una
máscara por herramienta (martillo, alicates, destornillador, taladro…) y otra por MANGO. Aquí, por cada herramienta:

    máscara → píxeles con profundidad estéreo (alineada con el color) → puntos 3D en la cámara (sin los del borde,
    que mezclan herramienta y mesa) → su mango (la máscara de mango que cae dentro) → punto de AGARRE = centro del
    mango (o de la herramienta si no se ve el mango) → eje largo (PCA en planta) y tamaño → seguimiento en el tiempo
    (suaviza y exige varias imágenes antes de darla por «estable») → con la calibración cámara→robot, en el MUNDO.

Lo que publica tiene el MISMO formato que las herramientas con ArUco (herramientas.py: tipo «herramienta», T_mundo,
caja, estable…), así que la web, el gemelo y la Tarea la tratan igual. Marco de la herramienta: origen en el punto de
agarre, z hacia ARRIBA (el mundo; la mano llega desde encima, como a una cosa tumbada en la mesa), x a lo largo de la
herramienta (del mango hacia la cabeza). Los puntos de uso y de dejada siguen siendo marcadores ArUco.

La inferencia va en su propio hilo (dar() no espera): el vídeo de la web no se frena aunque YOLO tarde.


  · Imagen HD: YOLO puede recibir la imagen del ISP (1352x1014, mismo campo de visión que la de 640x480): es la
    que se usó para entrenar y probar (probar_oak.py). K, la profundidad y el dibujo siguen siendo los de la
    imagen pequeña: las máscaras se pasan a su tamaño.
  · Agarre y eje: el mango se recuerda DENTRO de la caja de la herramienta, y el sentido del eje lo deciden las
    vistas con mango (ver _Pista).
  · El propio robot: las detecciones que caen sobre el brazo o la mano (poses reales recientes, las mismas con las
    que se quita el robot del mapa) se descartan (AUTONOMO_YOLO_QUITAR_ROBOT).

También en la CÁMARA A (AUTONOMO_YOLO_ROLES): sus ids van desde 700 y cada herramienta dice de qué cámara
es («camara»). La A no tiene mapa ni sabe dónde está el robot: la tarea usa lo que ve la A solo para MEDIR MEJOR la
herramienta que ya ve la cabeza (misma clase y sitio; camara_a.herramienta_de_a, AUTONOMO_CAM_A_PARA_HERRAMIENTAS).

Prueba en vivo, sin robot (cierra antes el modo autónomo):
    python -m skill_shield.autonomo.herramientas_yolo
"""
import os
import threading
import time

import cv2
import numpy as np

from skill_shield.autonomo.autocalib import ConCorreccion

ID_BASE = 500                 # ids en la lista: ArUco 20-49, pelotas desde 100, YOLO desde 500 (cámara A: 700)
ID_BASE_A = 700
ARRIBA = np.array([0.0, 0.0, 1.0])
GIRO_EJE = np.array([-1.0, -1.0, 1.0])     # dar la vuelta al eje largo: cambian de signo x e y de la caja


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def ejes_caja(eje, arriba):
    """Ejes de la caja de una herramienta (columnas x, y, z) a partir de su eje largo y de «arriba»."""
    e3 = _unit(arriba)
    e1 = _unit(np.asarray(eje, float) - (np.asarray(eje, float) @ e3) * e3)
    return np.column_stack([e1, np.cross(e3, e1), e3])


def puntos_mascara(mascara, prof_mm, K, dist=None, erosion_px=2, max_puntos=4000, z_max=None):
    """Puntos 3D (m, marco de la cámara) de los píxeles de la máscara con profundidad, sin el borde (mezcla con el
    fondo) ni lo que se sale de la profundidad típica de la herramienta. (N, 3) o None si hay pocos.
    La máscara puede ser de otra resolución (la imagen HD): se pasa a la de la profundidad, que es la de K."""
    m = np.asarray(mascara, bool)
    if prof_mm is None:
        return None
    if m.shape != prof_mm.shape[:2]:
        # por área y no al más cercano: al reducir la HD a la mitad, los mangos finos no se pierden
        m = cv2.resize(m.astype(np.float32), (prof_mm.shape[1], prof_mm.shape[0]), interpolation=cv2.INTER_AREA) >= 0.5
    if erosion_px and m.sum() > 400:                    # las finas (un destornillador lejos) no se erosionan
        k = np.ones((2 * erosion_px + 1, 2 * erosion_px + 1), np.uint8)
        m2 = cv2.erode(m.astype(np.uint8), k) > 0
        if m2.sum() >= 40:
            m = m2
    vv, uu = np.nonzero(m)
    z = prof_mm[vv, uu].astype(np.float64) * 0.001
    ok = z > 0
    if z_max is not None:
        ok &= z < float(z_max)
    if ok.sum() < 25:
        return None
    uu, vv, z = uu[ok], vv[ok], z[ok]
    if len(z) > max_puntos:                             # submuestreo fijo (repetible)
        i = np.linspace(0, len(z) - 1, max_puntos).astype(int)
        uu, vv, z = uu[i], vv[i], z[i]
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med))) * 1.4826
    ok = np.abs(z - med) <= max(3.0 * mad, 0.03)        # fuera lo que es fondo (mesa lejos, pared…)
    if ok.sum() < 25:
        return None
    uu, vv, z = uu[ok], vv[ok], z[ok]
    if dist is not None and np.any(np.abs(np.asarray(dist, float)) > 1e-9):
        pts = np.stack([uu, vv], 1).astype(np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, np.asarray(K, float), np.asarray(dist, float)).reshape(-1, 2)
        x, y = n[:, 0], n[:, 1]
    else:
        x, y = (uu - K[0][2]) / K[0][0], (vv - K[1][2]) / K[1][1]
    return np.stack([x * z, y * z, z], 1)


def mangos_de(herramientas, mangos, min_solape=0.3, dilatar_px=4):
    """Asocia cada mango a su herramienta: la que más lo contiene (fracción del mango dentro de la herramienta, un
    poco dilatada). herramientas, mangos: listas de máscaras. Devuelve {i_herramienta: i_mango}."""
    if not herramientas or not mangos:
        return {}
    k = np.ones((2 * dilatar_px + 1, 2 * dilatar_px + 1), np.uint8)
    hs = [cv2.dilate(np.asarray(h, np.uint8), k) > 0 for h in herramientas]
    pares = []
    for j, mg in enumerate(mangos):
        mg = np.asarray(mg, bool)
        area = int(mg.sum())
        if area == 0:
            continue
        for i, h in enumerate(hs):
            f = float(np.logical_and(mg, h).sum()) / area
            if f >= min_solape:
                pares.append((f, i, j))
    out, usados = {}, set()
    for _f, i, j in sorted(pares, reverse=True):          # cada herramienta, un mango; cada mango, una herramienta
        if i in out or j in usados:
            continue
        out[i] = j
        usados.add(j)
    return out


def mango_eje_radio(Pc, eje_def):
    """Del conjunto de puntos (cámara) del mango: (eje, radio, largo, propio, punto_eje). El eje es SU componente
    principal en 3D si el mango es alargado (propio=True: largo ≳ 2 veces el ancho); si no, eje_def (el de la
    herramienta). En el corte perpendicular al eje: el radio sale del ancho de lado (perpendicular a la línea de vista:
    la cámara ve la silueta entera, así que ese ancho es el diámetro aunque la profundidad solo tenga la cara de
    delante) y punto_eje, un punto del eje: lo más cercano a la cámara (la cara que mira a ella) más el radio."""
    Pc = np.asarray(Pc, float)
    c = Pc.mean(0)
    X = Pc - c
    w, V = np.linalg.eigh(X.T @ X)
    propio = bool(w[2] >= 4.0 * max(w[1], 1e-12))
    eje_def = _unit(eje_def)
    e = _unit(V[:, 2]) if propio else eje_def
    if e @ eje_def < 0:
        e = -e
    v = _unit(c)
    v = v - (v @ e) * e                                  # la línea de vista, en el corte perpendicular al eje
    if np.linalg.norm(v) < 1e-6:                         # mango justo a lo largo de la línea de vista
        v = V[:, 1] - (V[:, 1] @ e) * e
    v = _unit(v)
    lado = _unit(np.cross(e, v))
    s = X @ lado
    lo, hi = np.percentile(s, 5), np.percentile(s, 95)
    radio = float(np.clip((hi - lo) / 2.0, 0.004, 0.04))
    frente = float(np.percentile(X @ v, 5))
    punto_eje = c + (hi + lo) / 2.0 * lado + (frente + radio) * v
    t = X @ e
    return e, radio, float(np.percentile(t, 98) - np.percentile(t, 2)), propio, punto_eje


def circulo_mango(P, eje):
    """Con puntos de TODO alrededor del mango (las dos cámaras juntas): (punto del eje, radio) ajustando una
    circunferencia al corte perpendicular al eje (mínimos cuadrados). Con una sola cámara vale más la silueta
    (mango_eje_radio): la cara de delante sola y el ruido de la profundidad tuercen el ajuste."""
    P = np.asarray(P, float)
    e = _unit(eje)
    u = _unit(np.cross(e, [0.0, 0.0, 1.0] if abs(e[2]) < 0.9 else [1.0, 0.0, 0.0]))
    w = np.cross(e, u)
    c = P.mean(0)
    a, b = (P - c) @ u, (P - c) @ w
    sol, *_ = np.linalg.lstsq(np.c_[2 * a, 2 * b, np.ones(len(a))], a * a + b * b, rcond=None)
    r = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
    return c + sol[0] * u + sol[1] * w, float(np.clip(r, 0.004, 0.04))


def geometria(P_herr, P_mango, R_mundo_cam=None, de_pie_deg=35.0):
    """Del conjunto de puntos (cámara) de la herramienta y de su mango (o None): dict(agarre, centro, eje, arriba,
    semi, con_mango, off, eje_mango, radio, largo_mango, de_pie) en el marco de la cámara. Con R_mundo_cam, el eje
    largo se busca EN PLANTA (horizontal del mundo) y semi es (a lo largo, de lado, alto); sin calibración, en 3D y
    semi = (a lo largo, de lado, fondo).
    off: dónde está el agarre (el mango) respecto al centro de la caja, en los ejes de la caja
    (None sin mango); con él, la pista sabe dónde está el mango en las imágenes en que no se ve.
    El mango: su propio eje (en 3D; el de la herramienta si no es alargado) y su radio. El agarre se pone en el EJE del
    mango (la profundidad da su cara de delante: se mete el radio a lo largo de la línea de vista). de_pie: el eje del
    mango a menos de de_pie_deg de la vertical (solo con R_mundo_cam)."""
    P = np.asarray(P_herr, float)
    con_mango = P_mango is not None and len(P_mango) >= 15
    agarre = np.median(np.asarray(P_mango, float), 0) if con_mango else np.median(P, 0)
    R = np.eye(3) if R_mundo_cam is None else np.asarray(R_mundo_cam, float)
    Q = P @ R.T                                          # al mundo (solo el giro: el centro da igual aquí)
    c = Q.mean(0)
    if R_mundo_cam is not None:
        X = Q[:, :2] - c[:2]
        w, V = np.linalg.eigh(X.T @ X)
        e1 = np.array([V[0, 1], V[1, 1], 0.0])
        e3 = ARRIBA.copy()
    else:
        X = Q - c
        w, V = np.linalg.eigh(X.T @ X)
        e1 = V[:, 2].copy()
        e3 = -_unit(c)                                   # hacia la cámara
        e1 = _unit(e1 - (e1 @ e3) * e3)
    e1 = _unit(e1)
    if con_mango:                                        # x: del mango hacia la cabeza
        if (c - R @ agarre) @ e1 < 0:
            e1 = -e1
    eje_m, radio, largo_m, _propio, p_eje = mango_eje_radio(np.asarray(P_mango, float) if con_mango else P, R.T @ e1)
    agarre = p_eje + float((agarre - p_eje) @ eje_m) * eje_m   # en el eje del mango (no en su cara de delante)
    de_pie = bool(R_mundo_cam is not None and abs(float((R @ eje_m)[2])) >= np.cos(np.radians(de_pie_deg)))
    e2 = np.cross(e3, e1)
    B = np.column_stack([e1, e2, e3])                    # marco de la caja, en el mundo
    L = (Q - c) @ B
    lo, hi = np.percentile(L, 5, 0), np.percentile(L, 95, 0)
    semi = np.maximum((hi - lo) / 2.0, 0.01)
    centro_w = c + B @ ((hi + lo) / 2.0)
    off = B.T @ (R @ agarre - centro_w) if con_mango else None
    return dict(agarre=agarre, centro=R.T @ centro_w, eje=R.T @ e1, arriba=R.T @ e3, semi=semi,
                con_mango=con_mango, off=off, eje_mango=eje_m, radio=radio, largo_mango=largo_m, de_pie=de_pie)


def _muestra_mundo(P_cam, T, n):
    """Hasta n puntos (cámara) pasados al mundo, en mm enteros (para publicarlos sin que pesen)."""
    P = np.asarray(P_cam, float)
    if len(P) > n:
        P = P[np.linspace(0, len(P) - 1, n).astype(int)]
    T = np.asarray(T, float)
    return np.round((P @ T[:3, :3].T + T[:3, 3]) * 1000.0).astype(int).tolist()


class _Pista:
    """Una herramienta seguida: posiciones con media exponencial (en la cámara) y eje con su sentido.

    Antes, el agarre de cada imagen era el centro del mango si se veía y el de la herramienta si no,
    y la media mezclaba los dos: con el mango visto en la mitad de las imágenes, el agarre de un destornillador de
    20 cm acababa 2 cm hacia la hoja (y seguía saliendo «con mango»). Y el sentido del eje se copiaba siempre de la
    imagen anterior: si la primera no veía el mango, quedaba al revés para siempre. Ahora:
      · off: el mango DENTRO de la caja de la herramienta (en sus ejes). Las imágenes con mango lo miden; en las
        demás, el agarre se reconstruye con él (centro de la caja + off), sin mezclar con el centro;
      · voto: el sentido del eje (del mango hacia la cabeza) lo deciden las imágenes CON mango, por mayoría reciente.
        Si dicen lo contrario que la pista (dos o tres seguidas), se gira el eje y se vuelve a medir el mango; una
        sola en contra se toma por un mango mal detectado y no mueve el agarre."""

    def __init__(self, id_, clase, g, conf, ahora):
        self.id, self.clase = id_, clase
        self.votos = {clase: float(conf)}               # la clase la decide la mayoría (con su confianza)
        self.eje_mango = np.asarray(g.get("eje_mango", g["eje"]), float).copy()
        self.radio = float(g.get("radio") or 0.0) or None
        self.largo_mango = g.get("largo_mango")
        self.de_pie = 1.0 if g.get("de_pie") else 0.0   # media: > 0,5 = de pie
        self.puntos, self.puntos_mango = g.get("puntos"), g.get("puntos_mango")
        self.agarre, self.centro = np.asarray(g["agarre"], float).copy(), np.asarray(g["centro"], float).copy()
        self.eje = np.asarray(g["eje"], float).copy()
        self.semi = np.asarray(g["semi"], float).copy()
        self.arriba = np.asarray(g["arriba"] if g.get("arriba") is not None else -_unit(g["centro"]), float).copy()
        self.off = None if g.get("off") is None else np.asarray(g["off"], float).copy()
        self.con_mango = self.off is not None
        self.voto = 1.0 if self.con_mango else 0.0      # > 0: el sentido del eje lo confirman las vistas con mango
        self.t_mango = ahora if self.con_mango else None
        self.conf = float(conf)
        self.n, self.t = 1, ahora
        self.hist = [self.agarre.copy()]

    def votar(self, clase, conf):
        """Suma el voto de una imagen (con olvido) y devuelve la clase que gana."""
        for k in self.votos:
            self.votos[k] *= 0.9
        self.votos[clase] = self.votos.get(clase, 0.0) + float(conf)
        self.clase = max(self.votos, key=self.votos.get)
        return self.clase

    def nueva(self, g, conf, ahora, alfa=0.4):
        a = float(alfa)
        if ahora - self.t > 1.0:
            a = 1.0
        em = np.asarray(g.get("eje_mango", g["eje"]), float)
        self.eje_mango = _unit((1 - a) * self.eje_mango + a * (em if em @ self.eje_mango >= 0 else -em))
        if g.get("radio"):
            self.radio = float(g["radio"]) if self.radio is None else (1 - a) * self.radio + a * float(g["radio"])
        if g.get("largo_mango") is not None:
            self.largo_mango = g["largo_mango"]
        self.de_pie = (1 - a) * self.de_pie + a * (1.0 if g.get("de_pie") else 0.0)
        if g.get("puntos") is not None:
            self.puntos, self.puntos_mango = g["puntos"], g.get("puntos_mango")
        eje_g = np.asarray(g["eje"], float)
        arriba_g = np.asarray(g["arriba"] if g.get("arriba") is not None else self.arriba, float)
        off_g = None if g.get("off") is None else np.asarray(g["off"], float)
        girada = False
        if off_g is not None:                           # esta vista dice hacia dónde va la cabeza
            v = 1.0 if eje_g @ self.eje >= 0 else -1.0
            self.voto = 0.6 * self.voto + 0.4 * v
            if self.voto < 0.0:                         # las vistas con mango dicen que va al revés: se gira
                self.eje, self.voto, girada = -self.eje, -self.voto, True
            elif v < 0.0:
                off_g = None                            # una sola en contra: mango mal detectado (no mueve nada)
        if eje_g @ self.eje < 0:                        # la vista, con el sentido de la pista
            eje_g = -eje_g
            if off_g is not None:
                off_g = off_g * GIRO_EJE
        if off_g is not None:
            agarre_g = np.asarray(g["agarre"], float)   # el mango, medido
            if girada or self.off is None:
                # mango nuevo (o al otro lado): se toma tal cual, sin mezclarlo con el agarre de antes (que era el
                # centro de la herramienta o el otro extremo)
                self.off = off_g.copy()
                self.agarre = agarre_g.copy()
            else:
                self.off = (1 - a) * self.off + a * off_g
            self.con_mango, self.t_mango = True, ahora
        elif self.off is not None:                      # sin mango a la vista: donde está dentro de la caja
            agarre_g = np.asarray(g["centro"], float) + ejes_caja(eje_g, arriba_g) @ self.off
        else:                                           # nunca se ha visto el mango: el centro de la herramienta
            agarre_g = np.asarray(g["agarre"], float)
        self.agarre = (1 - a) * self.agarre + a * agarre_g
        self.centro = (1 - a) * self.centro + a * np.asarray(g["centro"], float)
        self.eje = _unit((1 - a) * self.eje + a * eje_g)
        self.arriba = _unit((1 - a) * self.arriba + a * arriba_g)
        self.semi = (1 - a) * self.semi + a * np.asarray(g["semi"], float)
        self.conf = (1 - a) * self.conf + a * float(conf)
        self.n += 1
        self.t = ahora
        self.hist = (self.hist + [agarre_g.copy()])[-30:]

    def temblor_mm(self):
        if len(self.hist) < 5:
            return None
        return float(np.linalg.norm(np.std(np.array(self.hist), axis=0)) * 1000)


class DetectorYOLO(ConCorreccion):
    """Herramientas sin marcadores. dar(img, K, dist, prof) por imagen (no espera); lista(), dibujar(img),
    caja_mundo(id) como DetectorHerramientas. modelo: para las pruebas, algo con inferir(img) → [(clase, conf,
    máscara)]; None = el .pt de AUTONOMO_YOLO_MODELO, cargado en el hilo (la cámara arranca sin esperarlo).
    robot: función P_mundo (N x 3), margen → máscara de los puntos que caen sobre el robot, o None si
    no se sabe dónde está (la pone camara.py: mapa.ConstructorMapa.puntos_robot)."""

    def __init__(self, cfg, raiz, modelo=None, hilo=True, rol="cabeza"):
        g = cfg if isinstance(cfg, dict) else {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
        self.g = g
        ruta = g.get("AUTONOMO_YOLO_MODELO", "yolo_herramientas/modelos/herramientas_obra_v1.pt")
        self.ruta_modelo = ruta if os.path.isabs(ruta) else os.path.join(raiz, ruta)
        r_c = g.get("CALIB_ROBOT_ARCHIVO", "calibraciones/datos/camara_robot.json")
        self.ruta_calib = r_c if os.path.isabs(r_c) else os.path.join(raiz, r_c)
        self.conf = float(g.get("AUTONOMO_YOLO_CONF", 0.5))
        self.conf_clase = {str(k).lower(): float(v) for k, v in (g.get("AUTONOMO_YOLO_CONF_CLASE") or {}).items()}
        self.ignorar = {str(c).lower() for c in (g.get("AUTONOMO_YOLO_CLASES_IGNORAR") or ())}
        self.clase_mango = str(g.get("AUTONOMO_YOLO_CLASE_MANGO", "mango")).lower()
        self.imgsz = int(g.get("AUTONOMO_YOLO_IMGSZ", 960))
        self.periodo = 1.0 / max(float(g.get("AUTONOMO_YOLO_HZ", 10.0)), 0.5)
        self.dist_max = float(g.get("AUTONOMO_YOLO_DIST_MAX", 1.6))
        self.min_px = int(g.get("AUTONOMO_YOLO_MIN_PX", 150))
        self.n_estable = int(g.get("AUTONOMO_YOLO_N_ESTABLE", 5))
        self.olvido_s = float(g.get("AUTONOMO_YOLO_OLVIDO_S", 1.5))
        self.salto_m = float(g.get("AUTONOMO_YOLO_SALTO_M", 0.10))
        self.de_pie_deg = float(g.get("AUTONOMO_YOLO_DE_PIE_DEG", 35.0))
        self.n_puntos = int(g.get("AUTONOMO_YOLO_PUNTOS_PUBLICAR", 200))   # para juntar las dos cámaras (0 = no)
        self.dispositivo = g.get("AUTONOMO_YOLO_DISPOSITIVO")
        # detecciones sobre el propio robot
        self.quitar_robot = bool(g.get("AUTONOMO_YOLO_QUITAR_ROBOT", True))
        self.robot_margen = float(g.get("AUTONOMO_YOLO_ROBOT_MARGEN", 0.015))
        self.robot_frac = float(g.get("AUTONOMO_YOLO_ROBOT_FRAC", 0.5))
        self.robot = None
        self.n_robot = 0                                 # cuántas se han descartado por ser el robot
        self._aviso_robot = None
        self.modelo = modelo
        self.error = None                                # por qué no funciona (para la terminal y la web)
        self.ms = None                                   # lo que tarda cada imagen (inferencia + 3D)
        self.pistas = {}
        self.rol = rol                                   # "cabeza" o "a": de qué cámara es
        self._sig = ID_BASE_A if rol == "a" else ID_BASE
        self.T_mundo_cam, self._mtime, self._t_calib = None, None, 0.0
        self.ultimas = []                                # lo de la última imagen (para dibujar)
        self._lock = threading.Lock()
        self._entrada, self._ev = None, threading.Event()
        self.vivo = True
        self._t_dado = 0.0
        self._hilo = None
        if hilo:
            self._hilo = threading.Thread(target=self._bucle, daemon=True, name="YOLO-herramientas")
            self._hilo.start()

    # ── modelo ──
    def _cargar(self):
        if self.modelo is not None:
            return True
        if not os.path.exists(self.ruta_modelo):
            self.error = f"no está el modelo {self.ruta_modelo}"
            return False
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # que ultralytics no instale nada por su cuenta (opencv…)
        os.environ.setdefault("YOLO_OFFLINE", "True")
        try:
            from ultralytics import YOLO
            import torch
        except Exception as e:
            self.error = f"no se puede importar ultralytics/torch ({type(e).__name__}: {e}); ./arrancar_nivel6.sh"
            return False
        disp = self.dispositivo
        if disp is None:
            disp = 0 if torch.cuda.is_available() else "cpu"
        t0 = time.monotonic()
        try:
            yolo = YOLO(self.ruta_modelo)
            half = disp != "cpu"
            # precisión: «quantize» (16 = FP16 en la GPU); «half» está obsoleto en ultralytics 8.4.2xx y avisaba
            # en cada imagen
            yolo.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, device=disp,
                         quantize=16 if half else None, verbose=False)    # calentar
        except Exception as e:
            self.error = f"no se pudo cargar {os.path.basename(self.ruta_modelo)} ({type(e).__name__}: {e})"
            return False
        self.modelo = _ModeloUltralytics(yolo, disp, half, self.imgsz,
                                         min(self.conf, min(self.conf_clase.values(), default=self.conf)))
        print(f"🔧 [autónomo] YOLO de herramientas: {os.path.basename(self.ruta_modelo)} en "
              f"{'la GPU' if half else 'la CPU'} ({time.monotonic() - t0:.1f} s) · clases: "
              + ", ".join(n for n in yolo.names.values()))
        return True

    # ── hilo ──
    def quiere(self, ahora=None):
        """¿Toca darle una imagen? Así la cámara solo convierte la imagen HD cuando hace falta."""
        ahora = time.monotonic() if ahora is None else ahora
        return self.vivo and ahora - self._t_dado >= self.periodo

    def dar(self, img_bgr, K, dist, prof_mm, tam_ref=None):
        """Nueva imagen (no espera). Se procesa a AUTONOMO_YOLO_HZ como mucho; la que llegue mientras tanto, fuera.
        img_bgr puede ser la imagen HD (el ISP, mismo campo de visión): K, la profundidad y el dibujo son los de la
        imagen pequeña, de tamaño tam_ref = (alto, ancho) (por defecto, el de la profundidad)."""
        ahora = time.monotonic()
        if ahora - self._t_dado < self.periodo:
            return
        self._t_dado = ahora
        self._entrada = (img_bgr.copy(), None if prof_mm is None else prof_mm.copy(), np.asarray(K, float),
                         None if dist is None else np.asarray(dist, float), tam_ref, self.generacion)
        self._ev.set()

    def _bucle(self):
        if not self._cargar():
            print(f"⚠️  [autónomo] YOLO de herramientas desactivado: {self.error}")
            return
        while self.vivo:
            if not self._ev.wait(0.5):
                continue
            self._ev.clear()
            e, self._entrada = self._entrada, None
            if e is None:
                continue
            t0 = time.perf_counter()
            img, prof, K, dist, tam_ref, gen = e
            if gen != self.generacion:                  # de antes de olvidar(): la cámara se ha movido
                continue
            try:
                self.paso(img, prof, K, dist, tam_ref=tam_ref, generacion=gen)
            except Exception as ex:                      # nunca debe tirar la cámara
                print(f"⚠️  [autónomo] YOLO de herramientas: {ex}")
            ms = 1000.0 * (time.perf_counter() - t0)
            self.ms = ms if self.ms is None else 0.9 * self.ms + 0.1 * ms

    @property
    def activo(self):
        return self.modelo is not None and self.error is None

    # ── calibración ──
    calib_externa = False            # True: T_mundo_cam la pone quien lo usa (la cámara de la muñeca, en cada parada)
    generacion = 0                   # sube con olvidar(): una imagen dada antes ya no se procesa

    def olvidar(self):
        """Olvida todo lo visto y las imágenes pendientes (la cámara de la muñeca se ha movido: lo seguido en su marco
        ya no vale, ni una imagen de antes con la pose de ahora)."""
        with self._lock:
            self.generacion += 1
            self._entrada = None
            self.pistas.clear()
            self.ultimas = []

    def _recargar(self, ahora):
        if self.calib_externa or ahora - self._t_calib < 1.0:
            return
        self._t_calib = ahora
        try:
            m = os.path.getmtime(self.ruta_calib)
        except OSError:
            m = None
        if m != self._mtime:
            self._mtime = m
            if m is None:
                self.T_mundo_cam = None
            else:
                from skill_shield.autonomo.calibracion import cargar
                self.T_mundo_cam = cargar(self.ruta_calib)["T_mundo_cam"]

    # ── el propio robot ──
    def _frac_robot(self, P_cam, T):
        """Fracción de los puntos (cámara) de una detección que caen sobre el robot, o None si no se sabe dónde está
        el robot (sin pose real reciente, sin calibración, sin mapa)."""
        if not self.quitar_robot or self.robot is None or T is None or P_cam is None or not len(P_cam):
            return None
        T = np.asarray(T, float)
        P = np.asarray(P_cam, float)[::max(1, len(P_cam) // 600)]
        try:
            m = self.robot(P @ T[:3, :3].T + T[:3, 3], self.robot_margen)
        except Exception as e:                           # sin filtro, pero que se sepa (una vez por motivo)
            if self._aviso_robot != str(e):
                self._aviso_robot = str(e)
                print(f"⚠️  [autónomo] YOLO: no puedo comprobar si una detección es el robot ({e})")
            return None
        if m is None or not len(m):
            return None
        return float(np.mean(m))

    # ── una imagen ──
    def paso(self, img_bgr, prof_mm, K, dist=None, ahora=None, tam_ref=None, generacion=None):
        ahora = time.monotonic() if ahora is None else ahora
        self._recargar(time.monotonic())
        # la imagen de YOLO puede ser la HD: las cuentas en píxeles, en los de la imagen pequeña
        h_i, w_i = img_bgr.shape[:2]
        h_r, w_r = tam_ref if tam_ref is not None else (prof_mm.shape[:2] if prof_mm is not None else (h_i, w_i))
        sx, sy = w_r / float(w_i), h_r / float(h_i)
        dets = self.modelo.inferir(img_bgr) if self.modelo is not None else []
        herrs, mangos = [], []
        for clase, conf, m in dets:
            c = str(clase).lower()
            if c == self.clase_mango:
                if conf >= self.conf_clase.get(c, 0.0):
                    mangos.append(np.asarray(m, bool))
            elif c not in self.ignorar and conf >= self.conf_clase.get(c, self.conf) and \
                    float(np.sum(m)) * sx * sy >= self.min_px:
                herrs.append((c, float(conf), np.asarray(m, bool)))
        asoc = mangos_de([h[2] for h in herrs], mangos,
                         dilatar_px=max(2, int(round(4.0 / max(min(sx, sy), 1e-6)))))
        T = self.T_mundo_cam
        R = None if T is None else np.asarray(T, float)[:3, :3]
        vistas, dibujo = [], []
        for i, (c, conf, m) in enumerate(herrs):
            mg = mangos[asoc[i]] if i in asoc else None
            P = puntos_mascara(m, prof_mm, K, dist, z_max=self.dist_max)
            d = dict(clase=c, conf=conf, contorno=_contorno(m, sx, sy), mango=None if mg is None else
                     _contorno(mg, sx, sy), agarre_px=None, id=None, estable=False, robot=False)
            dibujo.append(d)
            if P is None:
                continue
            f_rob = self._frac_robot(P, T)
            if f_rob is not None and f_rob >= self.robot_frac:
                d["robot"] = True                        # es la mano o el brazo: ni se sigue ni se publica
                self.n_robot += 1
                continue
            Pm = puntos_mascara(mg, prof_mm, K, dist, erosion_px=1, z_max=self.dist_max) if mg is not None else None
            geo = geometria(P, Pm, R, self.de_pie_deg)
            if self.n_puntos > 0 and T is not None:      # los puntos en el mundo (pocos), para juntar las 2 cámaras
                geo["puntos"] = _muestra_mundo(P, T, self.n_puntos)
                geo["puntos_mango"] = None if Pm is None or len(Pm) < 15 else _muestra_mundo(Pm, T, self.n_puntos)
            vistas.append((c, conf, geo, d))
            a = geo["agarre"]
            d["agarre_px"] = (int(round(K[0][0] * a[0] / a[2] + K[0][2])), int(round(K[1][1] * a[1] / a[2] + K[1][2])))
        with self._lock:
            if generacion is not None and generacion != self.generacion:
                return                                   # se ha olvidado todo mientras se procesaba esta imagen
            usadas = set()
            for c, conf, geo, d in sorted(vistas, key=lambda v: -v[1]):
                # la pista más cercana, sea de la clase que sea (YOLO a veces duda entre dos clases en imágenes
                # seguidas: antes eso hacía otra herramienta); a igual distancia, la de la misma clase
                libres = [s for i, s in self.pistas.items() if i not in usadas and ahora - s.t <= self.olvido_s
                          and np.linalg.norm(s.centro - geo["centro"]) <= self.salto_m]
                s = min(libres, key=lambda s: float(np.linalg.norm(s.centro - geo["centro"]))
                        + (0.0 if s.clase == c else 0.5 * self.salto_m), default=None)
                if s is not None:
                    s.nueva(geo, conf, ahora)
                    d["clase"] = s.votar(c, conf)
                else:
                    s = _Pista(self._sig, c, geo, conf, ahora)
                    self.pistas[self._sig] = s
                    self._sig += 1
                usadas.add(s.id)
                d["id"], d["estable"] = s.id, s.n >= self.n_estable
                a = s.agarre                             # el agarre de la pista (con el mango recordado)
                d["agarre_px"] = (int(round(K[0][0] * a[0] / a[2] + K[0][2])),
                                  int(round(K[1][1] * a[1] / a[2] + K[1][2])))
            for i in [i for i, s in self.pistas.items() if ahora - s.t > 5 * self.olvido_s]:
                del self.pistas[i]
            self.ultimas = dibujo

    # ── lo que se publica ──
    def _marcos(self, s, T):
        """(T_cam, T_mundo, T_caja_mundo) de una pista: origen en el agarre; con calibración z = arriba del mundo."""
        if T is None:
            e3 = -_unit(s.agarre)
            e1 = _unit(s.eje - (s.eje @ e3) * e3)
            Rc = np.column_stack([e1, np.cross(e3, e1), e3])
            return _T(Rc, s.agarre), None, None
        T = np.asarray(T, float)
        R = T[:3, :3]
        e1 = R @ s.eje
        e1 = _unit(np.array([e1[0], e1[1], 0.0]))
        if np.linalg.norm(e1) < 0.5:
            e1 = np.array([1.0, 0.0, 0.0])
        Rw = np.column_stack([e1, np.cross(ARRIBA, e1), ARRIBA])
        Tw = _T(Rw, R @ s.agarre + T[:3, 3])
        Tcaja = _T(Rw, R @ s.centro + T[:3, 3])
        return np.linalg.inv(T) @ Tw, Tw, Tcaja

    def lista(self, ahora=None):
        ahora = time.monotonic() if ahora is None else ahora
        T = self.T_mundo_cam
        with self._lock:
            vivas = sorted((s for s in self.pistas.values() if ahora - s.t <= self.olvido_s), key=lambda s: s.id)
            cuenta = {}
            for s in vivas:
                cuenta[s.clase] = cuenta.get(s.clase, 0) + 1
            vistos, out = {}, []
            for s in vivas:
                nombre = s.clase.replace("_", " ").capitalize()
                if cuenta[s.clase] > 1:
                    vistos[s.clase] = vistos.get(s.clase, 0) + 1
                    nombre = f"{nombre} {vistos[s.clase]}"
                Tc, Tw, Tcaja = self._marcos(s, T)
                tb = s.temblor_mm()
                em = s.eje_mango if T is None else np.asarray(T, float)[:3, :3] @ s.eje_mango
                out.append(dict(id=s.id, nombre=nombre, tipo="herramienta", fuente="yolo", camara=self.rol,
                                clase=s.clase,
                                radio_mango_m=None if s.radio is None else round(float(s.radio), 4),
                                largo_mango_m=None if s.largo_mango is None else round(float(s.largo_mango), 3),
                                eje_mango=[round(float(v), 4) for v in em], eje_mango_mundo=T is not None,
                                de_pie=bool(T is not None and s.de_pie > 0.5),
                                puntos=s.puntos, puntos_mango=s.puntos_mango,
                                confianza=round(s.conf, 2), con_mango=s.con_mango,
                                mango_edad_s=None if s.t_mango is None else round(ahora - s.t_mango, 2),
                                estable=s.n >= self.n_estable, edad_s=round(ahora - s.t, 2), n=s.n, estereo=True,
                                distancia_m=round(float(np.linalg.norm(s.agarre)), 3),
                                temblor_mm=None if tb is None else round(tb, 1),
                                T_cam=np.round(Tc, 5).tolist(),
                                T_mundo=None if Tw is None else np.round(Tw, 5).tolist(),
                                T_caja_mundo=None if Tcaja is None else np.round(Tcaja, 5).tolist(),
                                caja=[round(float(v), 4) for v in s.semi]))
        return out

    def caja_mundo(self, id_, margen=0.02):
        """La herramienta id_ (la elegida) como caja ORIENTADA (centro, semi, R) para quitarla del mapa, con margen
        de lado y por encima; por debajo llega solo hasta 1 cm sobre su parte de abajo (la mesa sigue contando)."""
        T = self.T_mundo_cam
        with self._lock:
            s = self.pistas.get(id_) if id_ is not None else None
            if s is None or T is None or time.monotonic() - s.t > self.olvido_s:
                return None
            _, _, Tcaja = self._marcos(s, T)
            semi = np.asarray(s.semi, float)
        c = Tcaja[:3, 3].copy()
        abajo = c[2] - semi[2] + 0.01
        arriba = c[2] + semi[2] + margen
        c[2] = (abajo + arriba) / 2.0
        semi_out = np.array([semi[0] + margen, semi[1] + margen, max((arriba - abajo) / 2.0, 0.005)])
        return c.tolist(), semi_out.tolist(), Tcaja[:3, :3].tolist()

    def dibujar(self, img):
        """Contornos de las herramientas (verde estable, naranja buscando, gris si es el propio robot), su mango
        relleno y el punto de agarre."""
        with self._lock:
            ultimas = list(self.ultimas)
        for d in ultimas:
            color = (150, 150, 150) if d.get("robot") else ((0, 200, 0) if d["estable"] else (0, 165, 255))
            if d["mango"] is not None and len(d["mango"]) and not d.get("robot"):
                capa = img.copy()
                cv2.fillPoly(capa, d["mango"], (200, 60, 200))
                cv2.addWeighted(capa, 0.35, img, 0.65, 0, dst=img)
                cv2.polylines(img, d["mango"], True, (200, 60, 200), 1, cv2.LINE_AA)
            if d["contorno"]:
                cv2.polylines(img, d["contorno"], True, color, 2, cv2.LINE_AA)
            if d["agarre_px"] is not None:
                cv2.drawMarker(img, d["agarre_px"], (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
            pts = np.vstack(d["contorno"]).reshape(-1, 2) if d["contorno"] else None
            if pts is None:
                continue
            x, y = int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 6, 12)
            txt = f"{d['clase']} {d['conf']:.2f}" + (" (robot)" if d.get("robot") else
                                                    "" if d["agarre_px"] is not None else " (sin profundidad)")
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def parar(self):
        self.vivo = False
        self._ev.set()


def _contorno(mascara, sx=1.0, sy=1.0):
    """Contornos de la máscara, pasados a la imagen en la que se dibuja (sx, sy: su escala respecto a la máscara)."""
    if mascara is None:
        return []
    cs, _ = cv2.findContours(np.asarray(mascara, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if len(c) >= 3]
    if abs(sx - 1.0) > 1e-9 or abs(sy - 1.0) > 1e-9:
        cs = [np.round(c.astype(np.float64) * [sx, sy]).astype(np.int32) for c in cs]
    return cs


class _ModeloUltralytics:
    """El .pt de ultralytics con la interfaz que usa el detector: inferir(img) → [(clase, conf, máscara HxW)]."""

    def __init__(self, yolo, disp, half, imgsz, conf):
        self.yolo, self.disp, self.half, self.imgsz, self.conf = yolo, disp, half, imgsz, conf

    def inferir(self, img):
        r = self.yolo.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.disp,
                              quantize=16 if self.half else None, retina_masks=True, verbose=False)[0]
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return []
        m = r.masks.data.cpu().numpy() > 0.5
        cls = r.boxes.cls.int().cpu().numpy()
        conf = r.boxes.conf.float().cpu().numpy()
        return [(r.names[int(c)], float(p), m[i]) for i, (c, p) in enumerate(zip(cls, conf))]


def probar(cfg):
    """Cámara de cabeza en vivo con el YOLO (sin robot): contornos, mango y posición de cada herramienta.
    Como en el modo autónomo: YOLO con la imagen HD del ISP (AUTONOMO_YOLO_HD) y el dibujo en la
    de 640x480."""
    from config import ANCHO_CAM, ALTO_CAM
    from skill_shield.vision.camara_oak import crear_pipeline_oak
    from skill_shield.vision.multicamara import abrir_dispositivo, intrinsecos_color
    det = DetectorYOLO(cfg, os.path.dirname(os.path.abspath(cfg.__file__)))
    hd = bool(getattr(cfg, "AUTONOMO_YOLO_HD", True)) and bool(getattr(cfg, "CAM_FOV_COMPLETO", True))
    esc = getattr(cfg, "AUTONOMO_YOLO_ISP_ESCALA", None)
    dev = abrir_dispositivo(crear_pipeline_oak(con_hd=False, salida_hd=True if hd else None,
                                               isp_escala=tuple(esc) if (hd and esc) else None),
                            getattr(cfg, "AUTONOMO_CAM_MXID", None))
    K, dist = intrinsecos_color(dev, ANCHO_CAM, ALTO_CAM)
    q = dev.getOutputQueue("color", maxSize=1, blocking=False)
    qd = dev.getOutputQueue("depth", maxSize=1, blocking=False)
    qhd = dev.getOutputQueue("color_hd", maxSize=1, blocking=False) if hd else None
    prof, t_imp = None, 0.0
    print("Q o Esc para salir." + (" YOLO con la imagen HD del ISP." if hd else ""))
    with dev:
        while True:
            p = q.tryGet()
            if p is None:
                time.sleep(0.003)
                continue
            img = p.getCvFrame()
            pd = qd.tryGet()
            prof = pd.getFrame() if pd is not None else prof
            if det.quiere():
                ph = qhd.tryGet() if qhd is not None else None
                det.dar(ph.getCvFrame() if ph is not None else img, K, dist, prof, tam_ref=img.shape[:2])
            det.dibujar(img)
            cv2.imshow("Herramientas (YOLO)", img)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            if time.monotonic() - t_imp > 1.0:
                t_imp = time.monotonic()
                if det.error:
                    print("   " + det.error)
                for h in det.lista():
                    Tm = np.array(h["T_mundo"] if h["T_mundo"] is not None else h["T_cam"])
                    print(f"   {h['nombre']:<18} {'estable' if h['estable'] else 'buscando':<8} conf {h['confianza']:.2f} "
                          f"{'con mango' if h['con_mango'] else 'SIN mango'}  agarre=({Tm[0, 3]:+.3f}, {Tm[1, 3]:+.3f}, "
                          f"{Tm[2, 3]:+.3f}) m  a {h['distancia_m']:.2f} m de la cámara  largo "
                          f"{2 * h['caja'][0] * 100:.0f} cm  temblor {h['temblor_mm']} mm"
                          + ("" if h["T_mundo"] is not None else "  (sin calibración: en la cámara)"))
    det.parar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import config as _cfg
    probar(_cfg)
