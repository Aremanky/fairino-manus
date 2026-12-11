"""
Proceso de CÁMARA del modo autónomo — cámara de cabeza (la antigua cámara B).

Abre la OAK-D Pro por su MxId con el mismo pipeline que la teleoperación (color 640x480 +
profundidad alineada, crear_pipeline_oak) y deja en memoria compartida:
  · canal de imagen: el último fotograma de color en JPEG (lo sirve la web)
  · canal de info:   JSON con MxId, USB, FPS, matriz K de fábrica y la profundidad del centro

También calcula el MAPA DE OBSTÁCULOS (mapa.py) con la profundidad, si hay calibración
cámara→robot, y detecta las HERRAMIENTAS con marcadores ArUco (herramientas.py), dibujándolas
sobre la imagen; cada cosa a su canal. Y las herramientas SIN marcadores con el YOLO de segmentación
(herramientas_yolo.py, AUTONOMO_YOLO*), en su propio hilo, en la misma lista que las de ArUco. Va en su propio proceso
para que, si hiciera falta, se pueda lanzar con OTRO entorno virtual (AUTONOMO_PYTHON_PERCEPCION en config.py).

El mismo proceso sirve para la CÁMARA A (camara_a.py): con --rol a, su MxId y su calibración, sin mapa de obstáculos
propio (el mapa lo hace la cabeza): imagen, pelotas y herramientas. Con --canal-prof-a, además manda su profundidad
preparada a la cabeza, que la funde en su mapa (AUTONOMO_CAM_A_AL_MAPA).
Desde el 10-dic la A va en la MUÑECA (--montaje muneca, AUTONOMO_CAM_A_MONTAJE): su pose en el mundo cambia con el
brazo. Con --canal-qbrazo (la pose real del brazo que publica el modo autónomo) y su calibración en la brida
(camara_muneca.json; sin ella, la del gemelo) se sabe dónde está en cada imagen; solo detecta y manda profundidad con
el brazo QUIETO, y al moverse olvida lo que veía (camara_muneca.py).

Profundidad más fina: mono a 800P, disparidad extendida y más bits de subpíxel (AUTONOMO_CAM_MONO_800P…,
AUTONOMO_CAM_A_MONO_800P…). Si la OAK no acepta la combinación, se reintenta sin la extendida y luego como antes.

Prueba aislada, sin robot ni MuJoCo (se ve en una ventana; Q o Esc para salir):
    python -m skill_shield.autonomo.camara --ventana
    python -m skill_shield.autonomo.camara --ventana --rol a        (la cámara A, con lo de config.py)
Guardar la escena (color + profundidad + calibración) para revisar el mapa sin el robot:
    python -m skill_shield.autonomo.camara --grabar 10
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np


def _parsear():
    import config as cfg
    ap = argparse.ArgumentParser(description="Cámara de cabeza (o cámara A de la mesa) del modo autónomo")
    ap.add_argument("--rol", choices=("cabeza", "a"), default="cabeza",
                    help="cabeza = la de siempre · a = la cámara A (en la muñeca o fija en la mesa, --montaje)")
    ap.add_argument("--montaje", choices=("muneca", "mesa"), default=None,
                    help="con --rol a: muneca = en la brida intermedia (se mueve con el brazo; necesita --canal-qbrazo) · "
                         "mesa = fija. Por defecto AUTONOMO_CAM_A_MONTAJE")
    ap.add_argument("--mxid", default=None, help="por defecto, AUTONOMO_CAM_MXID (cabeza) o AUTONOMO_CAM_A_MXID (a)")
    ap.add_argument("--calibracion", default=None,
                    help="calibración cámara→robot de ESTA cámara; por defecto, CALIB_ROBOT_ARCHIVO "
                         "(cabeza) o AUTONOMO_CAM_A_CALIB_ARCHIVO (a)")
    ap.add_argument("--escala-prof", type=float, default=None,
                    help="corrección de escala del estéreo; por defecto AUTONOMO_CAM_ESCALA_PROF (cabeza) o "
                         "AUTONOMO_CAM_A_ESCALA_PROF (a)")
    ap.add_argument("--canal-img", default=None, help="nombre del canal de imagen (None = no publicar)")
    ap.add_argument("--canal-info", default=None, help="nombre del canal de info (None = no publicar)")
    ap.add_argument("--ventana", action="store_true", help="enseñar la imagen en una ventana")
    ap.add_argument("--calidad", type=int, default=int(getattr(cfg, "AUTONOMO_JPEG_CALIDAD", 80)))
    ap.add_argument("--padre", type=int, default=0, help="PID del modo autónomo (si muere, salir)")
    ap.add_argument("--ir-ma", type=int, default=None)
    ap.add_argument("--canal-qbrazo", default=None, help="pose real del brazo (para quitarlo del mapa)")
    ap.add_argument("--canal-mapa", default=None, help="mapa de obstáculos (None = no calcularlo)")
    ap.add_argument("--canal-mando", default=None, help="mandos de la web (borrar mapa…)")
    ap.add_argument("--canal-visto", default=None, help="qué ha visto la cámara (para el planificador)")
    ap.add_argument("--canal-herramientas", default=None, help="herramientas detectadas (None = no detectar)")
    ap.add_argument("--canal-prof-a", default=None,
                    help="profundidad de la cámara A para el mapa: la A la escribe, la cabeza la funde")
    ap.add_argument("--canal-congelar", default=None,
                    help="aviso del modo autónomo: hay una tarea → no aplicar la autocorrección")
    ap.add_argument("--grabar", type=int, default=0, metavar="N",
                    help="guardar N pares color+profundidad en diagnosticos/escena_*.npz y salir "
                         "(con el modo autónomo cerrado), para revisar el mapa fuera del robot")
    args = ap.parse_args()
    a = args.rol == "a"
    if args.montaje is None:
        args.montaje = str(getattr(cfg, "AUTONOMO_CAM_A_MONTAJE", "muneca")) if a else None
    args.muneca = a and args.montaje == "muneca"
    if args.mxid is None:
        args.mxid = getattr(cfg, "AUTONOMO_CAM_A_MXID" if a else "AUTONOMO_CAM_MXID", None)
    if args.calibracion is None:
        if args.muneca:
            args.calibracion = getattr(cfg, "AUTONOMO_CAM_A_MUNECA_ARCHIVO", "calibraciones/datos/camara_muneca.json")
        else:
            args.calibracion = (getattr(cfg, "AUTONOMO_CAM_A_CALIB_ARCHIVO", "calibraciones/datos/camara_a_robot.json")
                                if a else getattr(cfg, "CALIB_ROBOT_ARCHIVO", "calibraciones/datos/camara_robot.json"))
    if args.escala_prof is None:
        args.escala_prof = float(getattr(cfg, "AUTONOMO_CAM_A_ESCALA_PROF" if a else "AUTONOMO_CAM_ESCALA_PROF",
                                         1.0) or 1.0)
    if args.ir_ma is None:
        args.ir_ma = int(getattr(cfg, "AUTONOMO_CAM_A_IR_MA" if a else "AUTONOMO_CAM_IR_MA", 800))
    args.nombre = ("cámara de la muñeca (A)" if args.muneca else "cámara A (mesa)") if a else "cámara de cabeza"
    return args


class EstadoMuneca:
    """Con la cámara en la MUÑECA: cuándo se puede medir y con qué T_mundo_cam. Solo con el brazo quieto (y quieto
    QUIETA_S s): en cada parada nueva se olvida lo que veían los detectores (lo siguen en el marco de la cámara) y se
    les pone la pose de esa parada; en marcha no detectan. detectores: los que haya (DetectorHerramientas,
    DetectorPelotas, DetectorYOLO), con calib_externa = True."""

    def __init__(self, pose, detectores, tol_m=0.002, tol_deg=0.3):
        self.pose = pose
        self.dets = [d for d in detectores if d is not None]
        self.tol_m, self.tol_deg = float(tol_m), float(tol_deg)
        self.T = None                     # T_mundo_cam de la parada actual (None = en marcha o sin pose)
        self.q = None
        self.medir = False
        self.motivo = "sin pose del brazo"
        for d in self.dets:
            d.calib_externa = True
            d.T_mundo_cam = None

    def _otra(self, T):
        if self.T is None:
            return True
        dt = float(np.linalg.norm(T[:3, 3] - self.T[:3, 3]))
        c = float(np.clip((np.trace(self.T[:3, :3].T @ T[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
        return dt > self.tol_m or np.degrees(np.arccos(c)) > self.tol_deg

    def olvidar(self):
        for d in self.dets:
            d.olvidar()

    def actualizar(self, t_img):
        """¿Se puede detectar con la imagen de este instante? (y deja la pose en los detectores)"""
        if self.pose.T_brida_cam is None:
            T, quieta, q, self.motivo = None, False, None, "sin calibración ni gemelo"
        else:
            T, quieta, q = self.pose.en(t_img)
            self.motivo = ("sin pose del brazo" if T is None else "" if quieta else "el brazo se mueve")
        if T is None or not quieta:
            if self.T is not None:
                self.olvidar()
                for d in self.dets:
                    d.T_mundo_cam = None
            self.T, self.q, self.medir = None, None, False
            return False
        if self._otra(T):                 # parada nueva: lo de antes, fuera
            self.olvidar()
            self.T, self.q = T, q
            for d in self.dets:
                d.T_mundo_cam = T
        self.medir = True
        return True


def _modos_estereo(cfg, rol):
    """Modos del estéreo a probar al abrir la OAK, de mejor a «como siempre»: [(mono_800p, extendida, bits)].
    (None, None, None) = el pipeline de siempre (400P, lo de config.py)."""
    pre = "AUTONOMO_CAM_A_" if rol == "a" else "AUTONOMO_CAM_"
    m800 = bool(getattr(cfg, pre + "MONO_800P", False))
    ext = bool(getattr(cfg, pre + "EXTENDIDA", False))
    bits = getattr(cfg, pre + "SUBPIXEL_BITS", None)
    bits = int(bits) if bits else None
    modos = []
    for m in ((m800, ext, bits), (m800, False, bits), (None, None, None)):
        if m not in modos and (m[0] or m[1] or m[2] or m == (None, None, None)):
            modos.append(m)
    return modos


def _texto_modo(m):
    if m == (None, None, None):
        return "400P (como siempre)"
    return (("800P" if m[0] else "400P") + (" + extendida" if m[1] else "")
            + (f" + subpíxel {m[2]} bits" if m[2] else ""))


def rol_de_mxid(cfg, mxid):
    """"a" si ese MxId es el de la cámara A del modo autónomo; si no, "cabeza"."""
    mx_a = getattr(cfg, "AUTONOMO_CAM_A_MXID", None)
    return "a" if mxid and mx_a and str(mxid) == str(mx_a) else "cabeza"


def abrir_como_autonomo(cfg, rol, mxid, nombre="cámara", **kw):
    """La OAK abierta con el MISMO estéreo que usa el modo autónomo para ese rol (del mejor modo a «como
    siempre», _modos_estereo) y con la entrada de control para fijar el enfoque (camara_oak.fijar_enfoque). La usan
    este proceso y lo que tiene que medir lo mismo que ve el robot (calibraciones/calibrar_escala_profundidad.py,
    herramientas_diagnostico/medir_pelota.py): la escala o el error medidos con otro modo del estéreo no valen para este.
    kw: el resto de crear_pipeline_oak (con_hd, rellenar_huecos…). Devuelve (dev o None, modo, último error)."""
    from skill_shield.vision.camara_oak import crear_pipeline_oak
    from skill_shield.vision.multicamara import abrir_dispositivo
    dev, modo, error = None, (None, None, None), None
    for modo in _modos_estereo(cfg, rol):
        try:
            dev = abrir_dispositivo(crear_pipeline_oak(mono_800p=modo[0], extendida=modo[1], subpixel_bits=modo[2],
                                                       control=True, **kw), mxid)
            break
        except Exception as e:
            error = e
            print(f"⚠️  [autónomo] {nombre.capitalize()}: no se abre con estéreo {_texto_modo(modo)} ({e})")
    return dev, modo, error


class _CalibArchivo:
    """T_mundo_cam de un archivo de calibración, recargada si cambia (para la profundidad de la A)."""

    def __init__(self, ruta):
        self.ruta, self.T, self._mtime, self._t = ruta, None, None, 0.0

    def actual(self):
        ahora = time.monotonic()
        if ahora - self._t >= 1.0:
            self._t = ahora
            try:
                m = os.path.getmtime(self.ruta)
            except OSError:
                m = None
            if m != self._mtime:
                self._mtime = m
                self.T = None
                if m is not None:
                    try:
                        from skill_shield.autonomo.calibracion import cargar
                        self.T = cargar(self.ruta)["T_mundo_cam"]
                    except Exception as e:
                        print(f"⚠️  [autónomo] No se pudo leer {self.ruta}: {e}")
        return self.T


def imagen_web_hd(hd, limpia, pintada, ancho_max=1280):
    """La imagen de la web en HD: el fotograma HD del ISP (reducido a ancho_max) con lo pintado encima. Lo
    pintado se dibuja sobre la imagen pequeña (limpia → pintada), así que se lleva como DIFERENCIA ampliada: los
    contornos y textos salen con su color y los rellenos semitransparentes dejan ver el detalle HD de debajo."""
    h, w = hd.shape[:2]
    if w > ancho_max:
        hd = cv2.resize(hd, (ancho_max, round(h * ancho_max / w)), interpolation=cv2.INTER_AREA)
        h, w = hd.shape[:2]
    if limpia.shape != pintada.shape:
        return hd
    delta = pintada.astype(np.int16) - limpia.astype(np.int16)
    if not delta.any():
        return hd
    delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(hd.astype(np.int16) + delta, 0, 255).astype(np.uint8)


class PublicadorWeb:
    """Compone el vídeo HD de la web (imagen_web_hd) y lo comprime en SU hilo: hacerlo en el bucle de la
    cámara bajaba la cámara de ~24 a ~14 fps (convertir la HD, ampliar lo pintado y el JPEG grande, ~30-40 ms).
    El bucle solo le deja lo último (lo anterior sin hacer se descarta); cv2 suelta el GIL, así que va en paralelo."""

    def __init__(self, canal, calidad, ancho_max):
        import threading
        self.canal, self.calidad, self.ancho_max = canal, int(calidad), int(ancho_max)
        self.ms, self.wh, self.error = None, None, None
        self._ult, self._lock, self._hay = None, threading.Lock(), threading.Event()
        self.vivo = True
        self._hilo = threading.Thread(target=self._bucle, daemon=True, name="video-web-hd")
        self._hilo.start()

    def dar(self, paquete_hd, limpia, pintada):
        with self._lock:
            self._ult = (paquete_hd, limpia, pintada)
        self._hay.set()

    def _bucle(self):
        while self.vivo:
            if not self._hay.wait(0.5):
                continue
            self._hay.clear()
            with self._lock:
                d, self._ult = self._ult, None
            if d is None:
                continue
            t0 = time.perf_counter()
            try:
                hd = d[0].getCvFrame() if hasattr(d[0], "getCvFrame") else d[0]
                web = imagen_web_hd(hd, d[1], d[2], self.ancho_max)
            except Exception as e:                       # el vídeo nunca debe tirar la cámara
                if self.error is None:
                    print(f"⚠️  [autónomo] Vídeo HD de la web: {e} (sigo con la imagen pequeña)")
                self.error, web = str(e), d[2]
            ok, jpg = cv2.imencode(".jpg", web, [cv2.IMWRITE_JPEG_QUALITY, self.calidad])
            if ok and len(jpg) <= self.canal.capacidad:
                self.canal.escribir(jpg.tobytes())
                self.wh = web.shape[1::-1]
            ms = 1000.0 * (time.perf_counter() - t0)
            self.ms = ms if self.ms is None else 0.9 * self.ms + 0.1 * ms

    def parar(self):
        self.vivo = False
        self._hay.set()


def _ultimo(cola):
    p, q = None, cola.tryGet()
    while q is not None:
        p, q = q, cola.tryGet()
    return p


def _todos(cola):
    """Todas las imágenes que esperan en la cola, de la más vieja a la más nueva."""
    out, q = [], cola.tryGet()
    while q is not None:
        out.append(q)
        q = cola.tryGet()
    return out


def _t_seq(p):
    """(instante en s con el reloj del PC, nº de imagen) de una imagen de DepthAI; None lo que no tenga."""
    try:
        t = p.getTimestamp().total_seconds()
    except Exception:
        t = None
    try:
        s = int(p.getSequenceNum())
    except Exception:
        s = None
    return t, s


def emparejar(t_ref, candidatos, tol_s):
    """De candidatos [(t, x)], el x con t más cercano a t_ref si está a menos de tol_s; si no, None."""
    if t_ref is None:
        return None
    mejor = min((c for c in candidatos if c[0] is not None), key=lambda c: abs(c[0] - t_ref), default=None)
    return mejor[1] if mejor is not None and abs(mejor[0] - t_ref) <= tol_s else None


def trio_sincronizado(colores, profs, hds, tol_s):
    """(color, profundidad, hd) del MISMO instante: la imagen de color más reciente que tenga una profundidad a menos
    de tol_s de ella y la HD con su mismo nº de imagen (salen del mismo sensor) o, si no está, la más cercana en el
    tiempo (None si no hay ninguna). colores: [(t, seq, x)], profs: [(t, x)], hds: [(t, seq, x)]. None si no cuadra
    ninguna (entonces se usa lo último de cada una, como antes)."""
    for t, seq, c in reversed(list(colores)):
        prof = emparejar(t, profs, tol_s)
        if prof is None:
            continue
        hd = next((h for _th, sh, h in hds if seq is not None and sh == seq), None)
        if hd is None:
            hd = emparejar(t, [(th, h) for th, _sh, h in hds], tol_s)
        return c, prof, hd
    return None


class _HiloMapa:
    """El mapa de obstáculos en su PROPIO hilo. Antes iba en el mismo bucle que el vídeo y cada
    actualización (TSDF, quitar el robot, autocorrección con el brazo…: 100-250 ms, AUTONOMO_MAPA_HZ veces por
    segundo) dejaba la imagen congelada: la web se veía a tirones (~5 fps). Ahora el bucle de la cámara solo le
    pasa la última profundidad y sigue; el hilo coge siempre la más reciente (las intermedias se saltan, como
    antes con el límite de Hz). La mayor parte del trabajo es numpy, que suelta el GIL."""

    def __init__(self, constructor):
        self.c = constructor
        self._lock = threading.Lock()
        self._hay = threading.Event()
        self._datos = None
        self.ms = None                                    # lo que tarda una actualización (media)
        self.vivo = True
        threading.Thread(target=self._bucle, daemon=True, name="mapa").start()

    def dar(self, prof, K, img, halos):
        with self._lock:
            self._datos = (prof, K, img, halos)
        self._hay.set()

    def _bucle(self):
        while self.vivo:
            if not self._hay.wait(0.5):
                continue
            self._hay.clear()
            with self._lock:
                d, self._datos = self._datos, None
            if d is None:
                continue
            t0 = time.perf_counter()
            try:
                hecho = self.c.paso(d[0], d[1], d[2], halos=d[3])
            except Exception as e:                        # el mapa nunca debe tirar la cámara
                print(f"⚠️  [autónomo] Mapa de obstáculos: {e}")
                continue
            if hecho:
                ms = 1000.0 * (time.perf_counter() - t0)
                self.ms = ms if self.ms is None else 0.8 * self.ms + 0.2 * ms


def _prof_centro_mm(prof, r=6):
    """Mediana de la profundidad válida en un cuadrado de 2r px en el centro (mm) o None."""
    if prof is None:
        return None
    h, w = prof.shape[:2]
    trozo = prof[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]
    v = trozo[trozo > 0]
    return float(np.median(v)) if v.size else None


def _grabar(dev, K, n, ruta_calib=None):
    import config as cfg
    raiz = os.path.dirname(os.path.abspath(cfg.__file__))
    qc = dev.getOutputQueue("color", maxSize=1, blocking=False)
    qd = dev.getOutputQueue("depth", maxSize=1, blocking=False)
    colores, profs, prof = [], [], None
    time.sleep(1.0)                                       # que se asiente la exposición
    while len(colores) < n:
        pd = _ultimo(qd)
        prof = pd.getFrame() if pd is not None else prof
        pc = _ultimo(qc)
        if pc is None or prof is None:
            time.sleep(0.01)
            continue
        colores.append(pc.getCvFrame())
        profs.append(prof.copy())
        time.sleep(0.2)
    T = None
    ruta_c = ruta_calib or getattr(cfg, "CALIB_ROBOT_ARCHIVO", "calibraciones/datos/camara_robot.json")
    ruta_c = ruta_c if os.path.isabs(ruta_c) else os.path.join(raiz, ruta_c)
    if os.path.exists(ruta_c):
        from skill_shield.autonomo.calibracion import cargar
        T = cargar(ruta_c)["T_mundo_cam"]
    os.makedirs(os.path.join(raiz, "diagnosticos"), exist_ok=True)
    ruta = os.path.join(raiz, "diagnosticos", time.strftime("escena_%Y%m%d_%H%M%S.npz"))
    corr = np.zeros(3)
    if T is not None:                                     # la autocorrección con el brazo
        from skill_shield.autonomo.autocalib import Correccion
        c = Correccion(ruta_c)
        c.nueva_calibracion(os.path.getmtime(ruta_c))
        corr = c.t
    np.savez_compressed(ruta, color=np.array(colores), profundidad=np.array(profs), K=K,
                        T_mundo_cam=T if T is not None else np.full((4, 4), np.nan), correccion=corr)
    print(f"💾 [autónomo] {n} imágenes guardadas en {ruta}")
    return 0


def main():
    args = _parsear()
    import depthai  # noqa: F401  (que falle aquí, con un mensaje claro, si no está depthai)
    from config import ANCHO_CAM, ALTO_CAM
    from skill_shield.vision.camara_oak import fijar_enfoque
    from skill_shield.vision.multicamara import (activar_ir, comprobar_usb, intrinsecos_color, listar_camaras,
                                                 mxid_de)
    from skill_shield.autonomo.canal import Canal

    canal_img = Canal.esperar(args.canal_img) if args.canal_img else None
    canal_info = Canal.esperar(args.canal_info) if args.canal_info else None
    import config as cfg_g
    # los detectores leen la calibración de CALIB_ROBOT_ARCHIVO: aquí, la de ESTA cámara
    g_det = {k: getattr(cfg_g, k) for k in dir(cfg_g) if k.isupper()}
    g_det["CALIB_ROBOT_ARCHIVO"] = args.calibracion
    constructor = None
    if args.muneca and not args.canal_qbrazo:
        print("ℹ️  [autónomo] Cámara de la muñeca sin --canal-qbrazo: no sabe dónde está el brazo → solo imagen, no mide.")
    if args.canal_mapa and args.rol == "a":
        print("ℹ️  [autónomo] Cámara A: sin mapa de obstáculos (lo hace la cámara de cabeza).")
        args.canal_mapa = None
    if args.canal_mapa:                                  # mapa de obstáculos (paso 7)
        import config as cfg
        from skill_shield.autonomo.mapa import ConstructorMapa
        constructor = ConstructorMapa(cfg, os.path.dirname(os.path.abspath(cfg.__file__)),
                                      Canal.esperar(args.canal_qbrazo) if args.canal_qbrazo else None,
                                      Canal.esperar(args.canal_mapa),
                                      Canal.esperar(args.canal_mando) if args.canal_mando else None,
                                      Canal.esperar(args.canal_visto) if args.canal_visto else None,
                                      canal_congelar=Canal.esperar(args.canal_congelar) if args.canal_congelar
                                      else None,
                                      canal_prof_a=Canal.esperar(args.canal_prof_a) if args.canal_prof_a else None)
        if constructor.canal_prof_a is not None:
            print("🧱 [autónomo] Mapa de obstáculos: también con la profundidad de la cámara A")
        print(f"🧱 [autónomo] Mapa de obstáculos: rejilla {tuple(int(v) for v in constructor.mapa.n)} de "
              f"{constructor.mapa.res * 100:.0f} cm")
    detector, canal_herr, canal_mando_h = None, None, None
    if args.canal_herramientas:                          # herramientas con ArUco (paso 5)
        import config as cfg
        from skill_shield.autonomo.herramientas import DetectorHerramientas
        detector = DetectorHerramientas(g_det, os.path.dirname(os.path.abspath(cfg.__file__)))
        canal_herr = Canal.esperar(args.canal_herramientas)
        canal_mando_h = Canal.esperar(args.canal_mando) if args.canal_mando else None
        print("🔧 [autónomo] Herramientas en el catálogo: "
              + ", ".join(f"{e['nombre']} (id {i})" for i, e in sorted(detector.cat.items())))
    pelotas = None
    if args.canal_herramientas:                          # pelotas por color + profundidad
        import config as cfg
        if getattr(cfg, "AUTONOMO_PELOTAS", None):
            from skill_shield.autonomo.pelotas import DetectorPelotas
            pelotas = DetectorPelotas(g_det, os.path.dirname(os.path.abspath(cfg.__file__)))
            print(f"⚽ [autónomo] Pelotas ({args.nombre}): " + ", ".join(e["nombre"] for e in pelotas.cat))
    yolo = None
    if args.canal_herramientas:                          # herramientas sin marcadores con YOLO (paso 12)
        import config as cfg
        if getattr(cfg, "AUTONOMO_YOLO", False) and args.rol in tuple(getattr(cfg, "AUTONOMO_YOLO_ROLES", ("cabeza",))):
            try:
                from skill_shield.autonomo.herramientas_yolo import DetectorYOLO
                yolo = DetectorYOLO(g_det, os.path.dirname(os.path.abspath(cfg.__file__)), rol=args.rol)
                print(f"🔧 [autónomo] YOLO de herramientas ({args.nombre}): cargando "
                      f"{os.path.basename(yolo.ruta_modelo)} en segundo plano…")
                # lo que cae sobre el propio robot (sus poses reales recientes, las mismas con las que
                # se quita del mapa) no es una herramienta: la mano salía como «taladro»
                if constructor is not None and getattr(cfg, "AUTONOMO_YOLO_QUITAR_ROBOT", True):
                    yolo.robot = constructor.puntos_robot
                elif args.muneca:
                    pass                                 # (abajo: con las piezas de la mano de la pose del brazo)
                elif args.rol == "a":
                    # la A no tiene mapa (no sabe dónde está el robot): la tarea solo usa lo que ve la A para
                    # MEDIR MEJOR la herramienta que ya ve la cabeza (misma clase y sitio), que sí descarta el robot
                    print(f"ℹ️  [autónomo] YOLO ({args.nombre}): mide la herramienta que ya ve la cabeza (misma "
                          "clase y sitio); lo que caiga sobre el robot puede salir en su imagen, pero no se usa.")
                elif getattr(cfg, "AUTONOMO_YOLO_QUITAR_ROBOT", True):
                    print(f"ℹ️  [autónomo] YOLO ({args.nombre}): sin mapa no se sabe dónde está el robot; sus "
                          "detecciones no se pueden descartar.")
            except Exception as e:                       # sin YOLO, la cámara sigue (ArUco y pelotas)
                print(f"⚠️  [autónomo] YOLO de herramientas desactivado: {e}")
                yolo = None
    # YOLO con la imagen HD del ISP (1352x1014, mismo campo de visión que la de 640x480): la que se
    # usó para entrenarlo y probarlo (probar_oak.py). La profundidad, el mapa y lo demás siguen a 640x480.
    import config as cfg_hd
    yolo_hd = (yolo is not None and bool(getattr(cfg_hd, "AUTONOMO_YOLO_HD", True))
               and bool(getattr(cfg_hd, "CAM_FOV_COMPLETO", True)))
    # el vídeo de la web en HD (las dos cámaras): la misma imagen del ISP que usa el YOLO; lo pintado
    # (detecciones, mango, textos) se calcula a ANCHO_CAM x ALTO_CAM y se lleva encima. Mapa y medidas, igual.
    web_hd = (bool(getattr(cfg_hd, "AUTONOMO_WEB_HD", True)) and bool(getattr(cfg_hd, "CAM_FOV_COMPLETO", True))
              and canal_img is not None)
    web_ancho = int(getattr(cfg_hd, "AUTONOMO_WEB_HD_ANCHO", 1280))
    web_dt = 1.0 / max(1.0, float(getattr(cfg_hd, "AUTONOMO_WEB_HD_HZ", 15))) if web_hd else 0.0
    t_web, web_wh = 0.0, (ANCHO_CAM, ALTO_CAM)
    kw_hd = {}
    if yolo_hd or web_hd:
        kw_hd["salida_hd"] = True
        if getattr(cfg_hd, "AUTONOMO_YOLO_ISP_ESCALA", None):
            kw_hd["isp_escala"] = tuple(cfg_hd.AUTONOMO_YOLO_ISP_ESCALA)
    t_herr, t_pub = 0.0, 0.0
    # cámara en la MUÑECA: dónde está en cada imagen (pose real del brazo + calibración en la brida) y cuándo mide
    muneca, lector_q = None, None
    if args.muneca:
        import config as cfg_m
        from skill_shield.autonomo.camara_muneca import (HistorialPoses, LectorPoseBrazo, PoseMuneca,
                                                         cargar_T_brida_cam, sobre_capsulas)
        from skill_shield.teleop_fr5.cinematica import cargar_cadena
        raiz_m = os.path.dirname(os.path.abspath(cfg_m.__file__))
        ruta_m = args.calibracion if os.path.isabs(args.calibracion) else os.path.join(raiz_m, args.calibracion)
        T_bc, fuente_bc = cargar_T_brida_cam(ruta_m, getattr(cfg_m, "RUTA_XML", None))
        hist = HistorialPoses()
        pose_m = PoseMuneca(cargar_cadena(getattr(cfg_m, "RUTA_XML", None), verbose=False), T_bc, fuente_bc,
                            quieta_s=float(getattr(cfg_m, "AUTONOMO_CAM_A_QUIETA_S", 0.35)),
                            quieta_deg_s=float(getattr(cfg_m, "AUTONOMO_CAM_A_QUIETA_DEG_S", 0.5)), historial=hist)
        if args.canal_qbrazo:
            lector_q = LectorPoseBrazo(Canal.esperar(args.canal_qbrazo), hist)
        muneca = EstadoMuneca(pose_m, (detector, pelotas, yolo))
        try:
            mtime_m = os.path.getmtime(ruta_m)
        except OSError:
            mtime_m = None
        t_calib_m = time.monotonic()
        print("📷 [autónomo] Cámara de la muñeca: " + (
            f"calibrada en la brida ({os.path.basename(ruta_m)})" if fuente_bc == "calibrada" else
            "SIN CALIBRAR: con la pose del gemelo (se ve, pero la tarea no usa lo que mide; "
            "calibraciones/calibrar_camara_robot.py --camara muneca)" if fuente_bc == "modelo" else
            "sin calibración ni gemelo: no mide") + "; mide solo con el brazo quieto")
        if yolo is not None and getattr(cfg_m, "AUTONOMO_YOLO_QUITAR_ROBOT", True) and lector_q is not None:
            # los dedos salen en la imagen: lo que cae sobre las piezas de la mano (en su postura real) no es herramienta
            yolo.robot = lambda P, margen: (None if lector_q.caps_recientes() is None
                                            else sobre_capsulas(P, lector_q.caps_recientes(), margen))

    def _info(**kw):
        if canal_info is not None:
            canal_info.escribir(json.dumps(kw).encode())

    print(f"📷 [autónomo] OAK-D disponibles: {listar_camaras()}")
    import config as cfg_
    from skill_shield.autonomo.camara_a import distancia_minima
    # del mejor modo del estéreo a «como siempre», con la entrada de control (enfoque fijo)
    dev, modo, error = abrir_como_autonomo(
        cfg_, args.rol, args.mxid, args.nombre,
        con_hd=False,                                     # profundidad «honrada» para el mapa
        rellenar_huecos=getattr(cfg_, "AUTONOMO_CAM_RELLENAR_HUECOS", 0),
        temporal=getattr(cfg_, "AUTONOMO_CAM_FILTRO_TEMPORAL", False),
        confianza=getattr(cfg_, "AUTONOMO_CAM_CONFIANZA", 200), **kw_hd)
    if dev is None:
        print(f"✗ [autónomo] No se pudo abrir la {args.nombre} (MxId {args.mxid}): {error}")
        print("   ¿Está conectada? ¿La tiene abierta otro programa (teleoperación, calibración)?")
        _info(ok=False, error=str(error), mxid=args.mxid, t=time.monotonic())
        return 1
    # más cerca de esto el estéreo no mide con el modo abierto (y AUTONOMO_MAPA_Z_MIN como mínimo)
    ext = bool(getattr(cfg_, "STEREO_EXTENDED", False)) if modo[1] is None else bool(modo[1])
    z_min_cam = max(float(getattr(cfg_, "AUTONOMO_MAPA_Z_MIN", 0.35)), distancia_minima(bool(modo[0]), ext))
    print(f"📏 [autónomo] {args.nombre.capitalize()}: estéreo {_texto_modo(modo)} · el mapa no usa lo que esté a "
          f"menos de {100 * z_min_cam:.0f} cm")
    if constructor is not None:
        constructor.mapa.z_min = z_min_cam
    # cámara A → mapa de la cabeza: su profundidad preparada (sin sus pelotas ni lo poco fiable)
    canal_prof_a, calib_a, t_prof_a = None, None, 0.0
    if args.rol == "a" and args.canal_prof_a:
        canal_prof_a = Canal.esperar(args.canal_prof_a)
        calib_a = _CalibArchivo(args.calibracion if os.path.isabs(args.calibracion) else os.path.join(
            os.path.dirname(os.path.abspath(cfg_.__file__)), args.calibracion))
        periodo_a = 1.0 / max(float(getattr(cfg_, "AUTONOMO_CAM_A_MAPA_HZ", 4.0)), 0.5)
        dist_max_a = getattr(cfg_, "AUTONOMO_CAM_A_MAPA_DIST_MAX", 1.2)
        libre_a = bool(getattr(cfg_, "AUTONOMO_MAPA_PELOTAS_LIBRE_DELANTE", True))
        print(f"🧱 [autónomo] Cámara A: manda su profundidad al mapa de la cabeza ({1 / periodo_a:.0f}/s)")

    with dev:
        usb = comprobar_usb(dev, args.rol)
        activar_ir(dev, args.rol, args.ir_ma)
        # lente fija donde se calibró (la calibración cámara→robot también la fija): con el autoenfoque,
        # K y la profundidad alineada dejan de valer
        fijar_enfoque(dev, getattr(cfg_, "AUTONOMO_CAM_ENFOQUE", "calibrado"), args.nombre)
        K, dist = intrinsecos_color(dev, ANCHO_CAM, ALTO_CAM)
        mxid = mxid_de(dev)
        print(f"📷 [autónomo] {args.nombre.capitalize()} {mxid}: {ANCHO_CAM}x{ALTO_CAM}, "
              f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f} px")
        # color, profundidad y HD del MISMO instante para detectar (antes iba lo último de cada cola: con el brazo
        # o la herramienta moviéndose, la profundidad podía ser de otra imagen). Las colas guardan unas pocas.
        sincronizar = bool(getattr(cfg_, "AUTONOMO_CAMARA_SINCRONIZAR", True))
        tol_sync = float(getattr(cfg_, "AUTONOMO_CAMARA_SYNC_MS", 25.0)) / 1000.0
        n_cola = 4 if sincronizar else 1
        qc = dev.getOutputQueue("color", maxSize=n_cola, blocking=False)
        qd = dev.getOutputQueue("depth", maxSize=n_cola, blocking=False)
        qhd = dev.getOutputQueue("color_hd", maxSize=n_cola, blocking=False) if (yolo_hd or web_hd) else None
        hd_ult = None                                      # último fotograma HD (para el YOLO y la web)
        from collections import deque
        buf_c, buf_d, buf_hd = deque(maxlen=6), deque(maxlen=8), deque(maxlen=6)
        pd_ult, n_sync, n_sin_sync, t_aviso_sync = None, 0, 0, time.monotonic()
        pub_web = PublicadorWeb(canal_img, args.calidad, web_ancho) if web_hd else None
        if web_hd:
            print(f"🔧 [autónomo] {args.nombre.capitalize()}: vídeo de la web en HD (hasta {web_ancho} px de ancho); "
                  f"lo pintado y las medidas, a {ANCHO_CAM}x{ALTO_CAM}")
        if yolo_hd:
            print(f"🔧 [autónomo] YOLO ({args.nombre}) con la imagen HD del ISP; la profundidad y el mapa, a "
                  f"{ANCHO_CAM}x{ALTO_CAM}")
            if usb is not None and getattr(usb, "name", "") not in ("SUPER", "SUPER_PLUS"):
                print(f"⚠️  [autónomo] {args.nombre.capitalize()} sin USB3: la imagen HD puede quitarle fotogramas al "
                      "resto. Si va a tirones, AUTONOMO_YOLO_HD = False.")
        if args.grabar:
            return _grabar(dev, K, args.grabar, args.calibracion)
        prof, n, t_fps, fps, t_info = None, 0, time.monotonic(), 0.0, 0.0
        t_prof, t_arranque, avisado_prof = time.monotonic(), time.monotonic(), False   # ¿llega profundidad?
        # corrección de escala de la profundidad del estéreo (1.0 = tal cual). Con una cinta: un cartón
        # plano en el centro de la imagen a D mm medidos; si «centro:» marca M, ESCALA = D / M
        escala_prof = float(args.escala_prof or 1.0)
        if abs(escala_prof - 1.0) > 1e-6:
            print(f"📏 [autónomo] {args.nombre}: profundidad del estéreo × {escala_prof:.4f}")
        img_ult = None                                    # último color (el mapa descarta lo saturado)
        # caja negra: los últimos segundos de imagen, profundidad y detecciones, para guardarlos si la tarea falla
        caja_negra, canal_cn, t_cn, lista_cn = None, None, 0.0, None
        if args.canal_congelar and getattr(cfg_, "AUTONOMO_CAJA_NEGRA", True):
            from skill_shield.autonomo.caja_negra import CajaNegraCamara
            caja_negra = CajaNegraCamara(args.nombre, getattr(cfg_, "AUTONOMO_CAJA_NEGRA_S", 10.0),
                                         getattr(cfg_, "AUTONOMO_CAJA_NEGRA_HZ", 5.0))
            canal_cn = Canal.esperar(args.canal_congelar)
        hilo_mapa = _HiloMapa(constructor) if constructor is not None else None      # aparte
        ms_det, ms_jpg, t_tiempos = None, None, time.monotonic()

        def _media(m, v):
            return v if m is None else 0.9 * m + 0.1 * v
        def _prof_de(p_):
            f = p_.getFrame()
            if abs(escala_prof - 1.0) > 1e-6:
                f = np.clip(f.astype(np.float32) * escala_prof, 0, 65535).astype(np.uint16)
            return f
        while True:
            pds = _todos(qd)
            for p_ in pds:
                buf_d.append((_t_seq(p_)[0], p_))
            pd = pds[-1] if pds else None
            if pd is not None:
                pd_ult = pd
                prof = pd.getFrame()
                t_prof = time.monotonic()
                if abs(escala_prof - 1.0) > 1e-6:
                    prof = np.clip(prof.astype(np.float32) * escala_prof, 0, 65535).astype(np.uint16)
                if canal_prof_a is not None and time.monotonic() - t_prof_a >= periodo_a:
                    t_prof_a = time.monotonic()
                    try:
                        if muneca is not None:          # en la muñeca: solo quieta, calibrada y con su pose de ahora
                            T_a = muneca.T if (muneca.medir and muneca.pose.calibrada) else None
                        else:
                            T_a = calib_a.actual()
                        if T_a is not None:
                            from skill_shield.autonomo.camara_a import empaquetar_prof, preparar_prof
                            halos_a = (pelotas.pixeles_halo() if pelotas is not None and getattr(
                                cfg_, "AUTONOMO_MAPA_SIN_HALO_PELOTAS", True) else None)
                            sub, Ks, msub = preparar_prof(prof, K, img_ult, halos_a, T_a, paso=2, z_min=z_min_cam,
                                                          libre_halos=libre_a)
                            b_a = empaquetar_prof(sub, Ks, T_a, msub, dist_max=dist_max_a)
                            if len(b_a) <= canal_prof_a.capacidad:
                                canal_prof_a.escribir(b_a)
                    except Exception as e:                # el mapa nunca debe tirar la cámara
                        print(f"⚠️  [autónomo] Profundidad de la cámara A para el mapa: {e}")
                if hilo_mapa is not None:
                    try:
                        # los halos se calculan aquí (las pelotas cambian en este hilo) y el mapa, en el suyo
                        hilo_mapa.dar(prof, K, img_ult, (
                            pelotas.pixeles_halo() if pelotas is not None and getattr(cfg_, "AUTONOMO_MAPA_SIN_HALO_PELOTAS", True)
                            else None))
                        # lo que corrige el brazo vale para todo lo que ve la cámara
                        T_corr = constructor.T_corr
                        if detector is not None:
                            detector.correccion = T_corr
                        if pelotas is not None:
                            pelotas.correccion = T_corr
                        if yolo is not None:
                            yolo.correccion = T_corr
                    except Exception as e:                # el mapa nunca debe tirar la cámara
                        print(f"⚠️  [autónomo] Mapa de obstáculos: {e}")
            pcs = _todos(qc)
            for p_ in pcs:
                buf_c.append((*_t_seq(p_), p_))
            pc = pcs[-1] if pcs else None
            if pc is None:
                time.sleep(0.002)
                if args.padre and os.getppid() != args.padre:      # el modo autónomo murió
                    print("📷 [autónomo] El proceso principal ya no existe → cierro la cámara.")
                    break
            else:
                img = pc.getCvFrame()
                img_ult = img.copy()
                if qhd is not None:                         # una sola lectura de la cola HD por vuelta
                    phs = _todos(qhd)
                    for p_ in phs:
                        buf_hd.append((*_t_seq(p_), p_))
                    if phs:
                        hd_ult = phs[-1]
                n += 1
                ahora = time.monotonic()
                # lo que se usa para DETECTAR: color, profundidad y HD del mismo instante (el vídeo, lo último)
                img_det, prof_det, hd_det = img, prof, hd_ult
                if sincronizar and prof is not None:
                    trio = trio_sincronizado(buf_c, buf_d, buf_hd, tol_sync)
                    if trio is not None:
                        c_s, d_s, h_s = trio
                        img_det = img if c_s is pc else c_s.getCvFrame()
                        prof_det = prof if d_s is pd_ult else _prof_de(d_s)
                        hd_det = h_s if h_s is not None else hd_ult
                        n_sync += 1
                    else:
                        n_sin_sync += 1
                    if ahora - t_aviso_sync >= 30.0:
                        if n_sin_sync > n_sync:
                            print(f"⚠️  [autónomo] {args.nombre}: color y profundidad no casan en el tiempo en "
                                  f"{n_sin_sync} de {n_sync + n_sin_sync} imágenes (> {tol_sync * 1000:.0f} ms): se "
                                  "detecta con lo último de cada una")
                        t_aviso_sync, n_sync, n_sin_sync = ahora, 0, 0
                medir = True
                if muneca is not None:                  # en la muñeca: solo con el brazo quieto (y su pose de entonces)
                    t_img = None
                    try:
                        t_img = _t_seq(c_s if (sincronizar and prof is not None and trio is not None) else pc)[0]
                    except Exception:
                        t_img = None
                    medir = muneca.actualizar(t_img if t_img is not None else ahora)
                    if ahora - t_calib_m >= 1.0:        # ¿se ha calibrado (o regenerado el gemelo) mientras tanto?
                        t_calib_m = ahora
                        try:
                            m_ = os.path.getmtime(ruta_m)
                        except OSError:
                            m_ = None
                        if m_ != mtime_m:
                            mtime_m = m_
                            T_bc, fuente_bc = cargar_T_brida_cam(ruta_m, getattr(cfg_m, "RUTA_XML", None))
                            muneca.pose.T_brida_cam, muneca.pose.fuente = T_bc, fuente_bc
                            muneca.olvidar()
                            muneca.T = None
                            print(f"📷 [autónomo] Cámara de la muñeca: calibración {'nueva' if fuente_bc == 'calibrada' else 'quitada'}")
                if detector is not None:
                    try:
                        if medir and ahora - t_herr >= 1.0 / 15:          # detección a ~15 Hz
                            t_herr = ahora
                            t_d = time.perf_counter()
                            detector.paso(img_det, K, dist, prof_mm=prof_det)
                            if pelotas is not None:
                                pelotas.paso(img_det, K, prof_det, dist=dist if getattr(
                                    cfg_, "AUTONOMO_PELOTAS_QUITAR_DISTORSION", True) else None)
                            ms_det = _media(ms_det, 1000.0 * (time.perf_counter() - t_d))
                        if yolo is not None:                    # no espera: va en su hilo (AUTONOMO_YOLO_HZ)
                            if medir and yolo.quiere():
                                # la HD solo se convierte cuando YOLO la va a usar
                                ph = hd_det if yolo_hd else None
                                yolo.dar(ph.getCvFrame() if ph is not None else img_det, K, dist, prof_det,
                                         tam_ref=img.shape[:2])
                            yolo.dibujar(img)
                        detector.dibujar(img, K, dist)
                        if pelotas is not None:
                            pelotas.dibujar(img)
                        if ahora - t_pub >= 0.1:
                            t_pub = ahora
                            objetivo = None
                            if canal_mando_h is not None:
                                b_m, _ = canal_mando_h.leer()
                                objetivo = json.loads(b_m).get("objetivo_id") if b_m else None
                            lista = detector.lista() + (pelotas.lista() if pelotas is not None else []) + (
                                yolo.lista() if yolo is not None else [])
                            lista_cn = [{k: v for k, v in h.items() if k not in ("puntos", "puntos_mango")}
                                        for h in lista] if caja_negra is not None else None
                            T_mc = detector.T_mundo_cam          # con la autocorrección: para afinar
                            extra_m = {}
                            if muneca is not None:              # en la muñeca: la pose de la parada y si está calibrada
                                extra_m = dict(montaje="muneca", quieta=bool(muneca.medir),
                                               q_brazo=None if muneca.q is None else
                                               [round(float(v), 6) for v in muneca.q],
                                               pose_fuente=muneca.pose.fuente, motivo=muneca.motivo)
                            canal_herr.escribir(json.dumps(dict(lista=lista, objetivo=objetivo,
                                                                calibrada=T_mc is not None and (
                                                                    muneca is None or muneca.pose.calibrada),
                                                                T_mundo_cam=None if T_mc is None else
                                                                np.round(np.asarray(T_mc, float), 6).tolist(),
                                                                **extra_m)).encode())
                            if constructor is not None:          # la herramienta a coger no es obstáculo
                                caja = None
                                if objetivo is not None:
                                    caja = detector.caja_mundo(objetivo) or (
                                        pelotas.caja_mundo(objetivo) if pelotas is not None else None) or (
                                        yolo.caja_mundo(objetivo) if yolo is not None else None)
                                constructor.excluir_extra = ([caja] if caja else []) + (
                                    pelotas.cajas_mundo() if pelotas is not None and getattr(cfg, "AUTONOMO_MAPA_SIN_HALO_PELOTAS", True)
                                    else []) + (
                                    detector.cajas_hojas(hoja=tuple(getattr(cfg, "AUTONOMO_MAPA_HOJA", (0.6, 0.6, 0.6))),
                                                         margen=tuple(getattr(cfg, "AUTONOMO_MAPA_HOJA_MARGEN",
                                                                              (0.005, 0.005, 0.03))))
                                    if getattr(cfg, "AUTONOMO_MAPA_QUITAR_HOJAS", True) else [])
                    except Exception as e:                        # nunca debe tirar la cámara
                        print(f"⚠️  [autónomo] Herramientas: {e}")
                if ahora - t_fps >= 1.0:
                    fps, n, t_fps = n / (ahora - t_fps), 0, ahora
                z = _prof_centro_mm(prof)
                h, w = img.shape[:2]
                cv2.drawMarker(img, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 18, 1)
                cv2.putText(img, f"{fps:4.1f} fps   centro: " + (f"{z:.0f} mm" if z else "sin profundidad"),
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                if muneca is not None:
                    cv2.putText(img, "QUIETA: mide" if muneca.medir else f"no mide: {muneca.motivo}",
                                (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 220, 0) if muneca.medir else (0, 165, 255), 1, cv2.LINE_AA)
                if caja_negra is not None:
                    try:
                        caja_negra.apuntar(ahora, img, prof_det, lista_cn)
                        if ahora - t_cn >= 0.5:                 # ¿pide la tarea guardar la caja negra?
                            t_cn = ahora
                            b_cn, _ = canal_cn.leer()
                            if b_cn:
                                caja_negra.mirar_peticion(json.loads(b_cn))
                    except Exception as e:                      # la caja negra nunca debe tirar la cámara
                        print(f"⚠️  [autónomo] Caja negra: {e}")
                        caja_negra = None
                if pub_web is not None and hd_ult is not None:
                    if ahora - t_web >= web_dt:             # el HD se hace en su hilo (PublicadorWeb)
                        t_web = ahora
                        pub_web.dar(hd_ult, img_ult, img)
                        ms_jpg = pub_web.ms
                        web_wh = pub_web.wh or web_wh
                elif canal_img is not None:
                    t_j = time.perf_counter()
                    web_wh = img.shape[1::-1]
                    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.calidad])
                    if ok and len(jpg) <= canal_img.capacidad:
                        canal_img.escribir(jpg.tobytes())
                    ms_jpg = _media(ms_jpg, 1000.0 * (time.perf_counter() - t_j))
                if ahora - t_info >= 0.5:
                    t_info = ahora
                    # con un modo del estéreo nuevo, la OAK podría abrir y no dar profundidad: avisarlo
                    if not avisado_prof and ahora - t_prof > 5.0 and ahora - t_arranque > 8.0:
                        avisado_prof = True
                        print(f"⚠️  [autónomo] {args.nombre.capitalize()}: llega imagen pero NO profundidad desde hace "
                              f"{ahora - t_prof:.0f} s (estéreo {_texto_modo(modo)}). Si sigue así, poned "
                              f"AUTONOMO_CAM_{'A_' if args.rol == 'a' else ''}EXTENDIDA = False (o MONO_800P = False).")
                    try:
                        est_mapa = constructor.estado() if constructor is not None else None
                    except Exception:                     # (lo está cambiando el hilo del mapa: a la próxima)
                        est_mapa = None
                    tiempos = dict(mapa_ms=None if hilo_mapa is None or hilo_mapa.ms is None else round(hilo_mapa.ms),
                                   deteccion_ms=None if ms_det is None else round(ms_det),
                                   yolo_ms=None if yolo is None or yolo.ms is None else round(yolo.ms),
                                   jpeg_ms=None if ms_jpg is None else round(ms_jpg, 1))
                    _info(ok=True, mxid=mxid, usb=getattr(usb, "name", str(usb)), fps=round(fps, 1),
                          ancho=w, alto=h, K=K.tolist(), montaje=args.montaje,
                          quieta=None if muneca is None else bool(muneca.medir),
                          calibrada_muneca=None if muneca is None else bool(muneca.pose.calibrada),
                          web_ancho=int(web_wh[0]) if canal_img is not None else None,
                          web_alto=int(web_wh[1]) if canal_img is not None else None, dist=np.asarray(dist).ravel().tolist(),
                          prof_centro_mm=z, t=time.monotonic(), mapa=est_mapa, tiempos=tiempos)
                    if ahora - t_tiempos >= 10.0:         # para ver qué frena el vídeo, si algo
                        t_tiempos = ahora
                        print(f"📷 [autónomo] {args.nombre}: {fps:.1f} fps · mapa {tiempos['mapa_ms']} ms (en su hilo) · "
                              f"detección {tiempos['deteccion_ms']} ms · jpeg {tiempos['jpeg_ms']} ms"
                              + (f" · YOLO {tiempos['yolo_ms']} ms (en su hilo)" if yolo is not None else "")
                              + (f" · {yolo.n_robot} detecciones descartadas por caer sobre el robot"
                                 if yolo is not None and yolo.n_robot else ""))
                if args.ventana:
                    cv2.imshow("Autonomo - " + (("camara de la muneca" if args.muneca else "camara A (mesa)")
                                                if args.rol == "a" else "camara de cabeza"), img)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        if hilo_mapa is not None:
            hilo_mapa.vivo = False
        if yolo is not None:
            yolo.parar()
        if pub_web is not None:
            pub_web.parar()
        if lector_q is not None:
            lector_q.parar()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
