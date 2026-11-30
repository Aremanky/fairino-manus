"""
Herramientas SIN marcadores con el YOLO de segmentación (30-nov) — paso 12 de la hoja de ruta.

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

Prueba en vivo, sin robot (cierra antes el modo autónomo):
    python -m skill_shield.autonomo.herramientas_yolo
"""
import math
import os
import threading
import time

import cv2
import numpy as np

from skill_shield.autonomo.autocalib import ConCorreccion

ID_BASE = 500                 # ids en la lista: ArUco 20-49, pelotas desde 100, YOLO desde 500
ARRIBA = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def puntos_mascara(mascara, prof_mm, K, dist=None, erosion_px=2, max_puntos=4000, z_max=None):
    """Puntos 3D (m, marco de la cámara) de los píxeles de la máscara con profundidad, sin el borde (mezcla con el
    fondo) ni lo que se sale de la profundidad típica de la herramienta. (N, 3) o None si hay pocos."""
    m = np.asarray(mascara, bool)
    if prof_mm is None:
        return None
    if m.shape != prof_mm.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (prof_mm.shape[1], prof_mm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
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
    for f, i, j in sorted(pares, reverse=True):          # cada herramienta, un mango; cada mango, una herramienta
        if i in out or j in usados:
            continue
        out[i] = j
        usados.add(j)
    return out


def geometria(P_herr, P_mango, R_mundo_cam=None):
    """Del conjunto de puntos (cámara) de la herramienta y de su mango (o None): dict(agarre, centro, eje, semi) en
    el marco de la cámara. Con R_mundo_cam, el eje largo se busca EN PLANTA (horizontal del mundo) y semi es
    (a lo largo, de lado, alto); sin calibración, en 3D y semi = (a lo largo, de lado, fondo)."""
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
    e2 = np.cross(e3, e1)
    B = np.column_stack([e1, e2, e3])                    # marco de la caja, en el mundo
    L = (Q - c) @ B
    lo, hi = np.percentile(L, 5, 0), np.percentile(L, 95, 0)
    semi = np.maximum((hi - lo) / 2.0, 0.01)
    centro_w = c + B @ ((hi + lo) / 2.0)
    return dict(agarre=agarre, centro=R.T @ centro_w, eje=R.T @ e1, semi=semi, con_mango=con_mango)


class _Pista:
    """Una herramienta seguida: posiciones con media exponencial (en la cámara), eje con el signo alineado."""

    def __init__(self, id_, clase, g, conf, ahora):
        self.id, self.clase = id_, clase
        self.agarre, self.centro, self.eje, self.semi = g["agarre"].copy(), g["centro"].copy(), g["eje"].copy(), \
            np.asarray(g["semi"], float).copy()
        self.con_mango, self.conf = bool(g["con_mango"]), float(conf)
        self.n, self.t = 1, ahora
        self.hist = [self.agarre.copy()]

    def nueva(self, g, conf, ahora, alfa=0.4):
        a = float(alfa)
        if ahora - self.t > 1.0:
            a = 1.0
        eje = g["eje"] if g["eje"] @ self.eje >= 0 else -g["eje"]
        self.agarre = (1 - a) * self.agarre + a * g["agarre"]
        self.centro = (1 - a) * self.centro + a * g["centro"]
        self.eje = _unit((1 - a) * self.eje + a * eje)
        self.semi = (1 - a) * self.semi + a * np.asarray(g["semi"], float)
        self.con_mango = bool(g["con_mango"]) or (self.con_mango and a < 1.0)
        self.conf = (1 - a) * self.conf + a * float(conf)
        self.n += 1
        self.t = ahora
        self.hist = (self.hist + [np.asarray(g["agarre"], float).copy()])[-30:]

    def temblor_mm(self):
        if len(self.hist) < 5:
            return None
        return float(np.linalg.norm(np.std(np.array(self.hist), axis=0)) * 1000)


class DetectorYOLO(ConCorreccion):
    """Herramientas sin marcadores. dar(img, K, dist, prof) por imagen (no espera); lista(), dibujar(img),
    caja_mundo(id) como DetectorHerramientas. modelo: para las pruebas, algo con inferir(img) → [(clase, conf,
    máscara)]; None = el .pt de AUTONOMO_YOLO_MODELO, cargado en el hilo (la cámara arranca sin esperarlo)."""

    def __init__(self, cfg, raiz, modelo=None, hilo=True):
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
        self.dispositivo = g.get("AUTONOMO_YOLO_DISPOSITIVO")
        self.modelo = modelo
        self.error = None                                # por qué no funciona (para la terminal y la web)
        self.ms = None                                   # lo que tarda cada imagen (inferencia + 3D)
        self.pistas = {}
        self._sig = ID_BASE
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
            # (30-nov) precisión: «quantize» (16 = FP16 en la GPU); «half» está obsoleto en ultralytics 8.4.2xx y avisaba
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
    def dar(self, img_bgr, K, dist, prof_mm):
        """Nueva imagen (no espera). Se procesa a AUTONOMO_YOLO_HZ como mucho; la que llegue mientras tanto, fuera."""
        ahora = time.monotonic()
        if ahora - self._t_dado < self.periodo:
            return
        self._t_dado = ahora
        self._entrada = (img_bgr.copy(), None if prof_mm is None else prof_mm.copy(), np.asarray(K, float),
                         None if dist is None else np.asarray(dist, float))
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
            try:
                self.paso(*e)
            except Exception as ex:                      # nunca debe tirar la cámara
                print(f"⚠️  [autónomo] YOLO de herramientas: {ex}")
            ms = 1000.0 * (time.perf_counter() - t0)
            self.ms = ms if self.ms is None else 0.9 * self.ms + 0.1 * ms

    @property
    def activo(self):
        return self.modelo is not None and self.error is None

    # ── calibración ──
    def _recargar(self, ahora):
        if ahora - self._t_calib < 1.0:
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

    # ── una imagen ──
    def paso(self, img_bgr, prof_mm, K, dist=None, ahora=None):
        ahora = time.time() if ahora is None else ahora
        self._recargar(time.monotonic())
        dets = self.modelo.inferir(img_bgr) if self.modelo is not None else []
        herrs, mangos = [], []
        for clase, conf, m in dets:
            c = str(clase).lower()
            if c == self.clase_mango:
                mangos.append(np.asarray(m, bool))
            elif c not in self.ignorar and conf >= self.conf_clase.get(c, self.conf) and int(np.sum(m)) >= self.min_px:
                herrs.append((c, float(conf), np.asarray(m, bool)))
        asoc = mangos_de([h[2] for h in herrs], mangos)
        T = self.T_mundo_cam
        R = None if T is None else np.asarray(T, float)[:3, :3]
        vistas, dibujo = [], []
        for i, (c, conf, m) in enumerate(herrs):
            mg = mangos[asoc[i]] if i in asoc else None
            P = puntos_mascara(m, prof_mm, K, dist, z_max=self.dist_max)
            d = dict(clase=c, conf=conf, contorno=_contorno(m), mango=None if mg is None else _contorno(mg),
                     agarre_px=None, id=None, estable=False)
            if P is not None:
                Pm = puntos_mascara(mg, prof_mm, K, dist, erosion_px=1, z_max=self.dist_max) if mg is not None else None
                geo = geometria(P, Pm, R)
                vistas.append((c, conf, geo, d))
                a = geo["agarre"]
                d["agarre_px"] = (int(round(K[0][0] * a[0] / a[2] + K[0][2])), int(round(K[1][1] * a[1] / a[2] + K[1][2])))
            dibujo.append(d)
        with self._lock:
            usadas = set()
            for c, conf, geo, d in sorted(vistas, key=lambda v: -v[1]):
                libres = [s for i, s in self.pistas.items() if s.clase == c and i not in usadas
                          and ahora - s.t <= self.olvido_s]
                s = min(libres, key=lambda s: np.linalg.norm(s.centro - geo["centro"]), default=None)
                if s is not None and np.linalg.norm(s.centro - geo["centro"]) <= self.salto_m:
                    s.nueva(geo, conf, ahora)
                else:
                    s = _Pista(self._sig, c, geo, conf, ahora)
                    self.pistas[self._sig] = s
                    self._sig += 1
                usadas.add(s.id)
                d["id"], d["estable"] = s.id, s.n >= self.n_estable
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
        ahora = time.time() if ahora is None else ahora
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
                out.append(dict(id=s.id, nombre=nombre, tipo="herramienta", fuente="yolo", clase=s.clase,
                                confianza=round(s.conf, 2), con_mango=s.con_mango,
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
            if s is None or T is None or time.time() - s.t > self.olvido_s:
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
        """Contornos de las herramientas (verde estable, naranja buscando), su mango relleno y el punto de agarre."""
        with self._lock:
            ultimas = list(self.ultimas)
        for d in ultimas:
            color = (0, 200, 0) if d["estable"] else (0, 165, 255)
            if d["mango"] is not None and len(d["mango"]):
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
            txt = f"{d['clase']} {d['conf']:.2f}" + ("" if d["agarre_px"] is not None else " (sin profundidad)")
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def parar(self):
        self.vivo = False
        self._ev.set()


def _contorno(mascara):
    if mascara is None:
        return []
    cs, _ = cv2.findContours(np.asarray(mascara, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cs if len(c) >= 3]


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
    """Cámara de cabeza en vivo con el YOLO (sin robot): contornos, mango y posición de cada herramienta."""
    from config import ANCHO_CAM, ALTO_CAM
    from skill_shield.vision.camara_oak import crear_pipeline_oak
    from skill_shield.vision.multicamara import abrir_dispositivo, intrinsecos_color
    det = DetectorYOLO(cfg, os.path.dirname(os.path.abspath(cfg.__file__)))
    dev = abrir_dispositivo(crear_pipeline_oak(con_hd=False), getattr(cfg, "AUTONOMO_CAM_MXID", None))
    K, dist = intrinsecos_color(dev, ANCHO_CAM, ALTO_CAM)
    q = dev.getOutputQueue("color", maxSize=1, blocking=False)
    qd = dev.getOutputQueue("depth", maxSize=1, blocking=False)
    prof, t_imp = None, 0.0
    print("Q o Esc para salir.")
    with dev:
        while True:
            p = q.tryGet()
            if p is None:
                time.sleep(0.003)
                continue
            img = p.getCvFrame()
            pd = qd.tryGet()
            prof = pd.getFrame() if pd is not None else prof
            det.dar(img, K, dist, prof)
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
                          f"{Tm[2, 3]:+.3f}) m  largo {2 * h['caja'][0] * 100:.0f} cm  temblor {h['temblor_mm']} mm"
                          + ("" if h["T_mundo"] is not None else "  (sin calibración: en la cámara)"))
    det.parar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import config as _cfg
    probar(_cfg)
