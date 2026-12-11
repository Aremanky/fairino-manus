"""
Cámara de la MUÑECA (10-dic-2026): la OAK-D Pro «A» va en la brida intermedia, entre el FR5 y la mano, en el lado
del pulgar, mirando hacia donde apuntan los dedos (gemelo: fairino_description/mjcf/brida_camara.xml).

Se mueve con el brazo, así que su pose en el mundo cambia en cada imagen:
    T_mundo_cam(t) = T_mundo_brida(q(t)) · T_brida_cam
  · T_brida_cam: la calibración «ojo en la mano» (calibraciones/calibrar_camara_robot.py --camara muneca →
    calibraciones/datos/camara_muneca.json). Sin calibrar, la del gemelo (el site «camara_muneca» del MJCF): vale
    para VER, no para coger (la tarea no usa sus medidas: «calibrada» = False).
  · q(t): la pose REAL del FR5 en el instante de la imagen. El modo autónomo la publica a 60 Hz (canal «qbrazo»);
    aquí se guarda con su hora y se interpola a la hora de cada imagen (DepthAI da la hora de la imagen con el mismo
    reloj, time.monotonic()).
  · Solo se mide con el brazo QUIETO (y quieto un rato: la mano y la cámara siguen oscilando al pararse). En marcha,
    lo que se viera iría desplazado lo que se mueve la cámara en lo que tarda la imagen, y los detectores siguen las
    cosas en el marco de la cámara: al moverse se vacían y vuelven a empezar al pararse.

Sin hardware: se prueba solo (tests/test_camara_muneca.py).
"""
import json
import math
import os
import threading
import time
from collections import deque

import numpy as np

ARCHIVO_DEF = "calibraciones/datos/camara_muneca.json"
SITE = "camara_muneca"


def T_brida_cam_modelo(ruta_xml):
    """La cámara de la muñeca (convenio de OpenCV) en el marco de wrist3 según el gemelo: el site «camara_muneca» de
    brida_camara.xml. None si el MJCF no la tiene. Leyendo el XML (sin mujoco: el proceso de la cámara puede ir con
    otro entorno de Python, AUTONOMO_PYTHON_PERCEPCION)."""
    import xml.etree.ElementTree as ET
    from skill_shield.autonomo.choque_mano import _T_local, _expandir_includes
    if not ruta_xml or not os.path.exists(ruta_xml):
        return None
    root = ET.parse(ruta_xml).getroot()
    _expandir_includes(root, os.path.dirname(os.path.abspath(ruta_xml)))
    comp = root.find("compiler")
    grados = comp is not None and comp.get("angle", "degree") == "degree"
    w3 = next((b for b in root.iter("body") if b.get("name") == "wrist3_Link"), None)
    if w3 is None:
        return None

    def buscar(b, T):
        for st in b.findall("site"):
            if st.get("name") == SITE:
                return T @ _T_local(st, grados)
        for h in b.findall("body"):
            r = buscar(h, T @ _T_local(h, grados))
            if r is not None:
                return r
        return None
    return buscar(w3, np.eye(4))


def cargar_T_brida_cam(ruta_calib, ruta_xml=None, con_modelo=True):
    """(T_brida_cam, fuente): fuente = "calibrada" (del archivo), "modelo" (la del gemelo, si con_modelo) o
    (None, None) si no hay ninguna."""
    if ruta_calib and os.path.exists(ruta_calib):
        try:
            with open(ruta_calib, encoding="utf-8") as f:
                d = json.load(f)
            return np.asarray(d["T_brida_cam"], float), "calibrada"
        except (OSError, ValueError, KeyError) as e:
            print(f"⚠️  Cámara de la muñeca: no puedo leer {ruta_calib} ({e})")
    if con_modelo and ruta_xml:
        try:
            T = T_brida_cam_modelo(ruta_xml)
            if T is not None:
                return T, "modelo"
        except Exception as e:
            print(f"⚠️  Cámara de la muñeca: no puedo sacar su pose del gemelo ({e})")
    return None, None


class HistorialPoses:
    """Pose real del brazo con su hora (time.monotonic()), para saber dónde estaba la cámara al hacer cada imagen y si
    el brazo estaba quieto."""

    def __init__(self, max_s=4.0):
        self.max_s = float(max_s)
        self._t = deque()
        self._q = deque()
        self._lock = threading.Lock()

    def agregar(self, t, q):
        t = float(t)
        with self._lock:
            if self._t and t <= self._t[-1]:
                return
            self._t.append(t)
            self._q.append(np.asarray(q, float)[:6].copy())
            while self._t and self._t[-1] - self._t[0] > self.max_s:
                self._t.popleft()
                self._q.popleft()

    def __len__(self):
        return len(self._t)

    def ultima(self):
        with self._lock:
            return (self._t[-1], self._q[-1].copy()) if self._t else (None, None)

    def en(self, t, tolerancia_s=0.15):
        """q interpolada en el instante t, o None si no hay pose de ese momento (más de tolerancia_s fuera)."""
        with self._lock:
            if not self._t:
                return None
            T = np.fromiter(self._t, float)
            Q = np.array(self._q)
        if t <= T[0]:
            return Q[0].copy() if T[0] - t <= tolerancia_s else None
        if t >= T[-1]:
            return Q[-1].copy() if t - T[-1] <= tolerancia_s else None
        k = int(np.searchsorted(T, t))
        a = (t - T[k - 1]) / max(T[k] - T[k - 1], 1e-9)
        return (1.0 - a) * Q[k - 1] + a * Q[k]

    def quieto(self, t, ventana_s=0.3, max_deg_s=0.5, tolerancia_s=0.15):
        """¿El brazo estuvo quieto en [t − ventana_s, t]? (ningún joint más rápido que max_deg_s, con poses que cubran
        la ventana; si la última pose es vieja, se mira hasta ella)."""
        with self._lock:
            if len(self._t) < 2:
                return False
            T = np.fromiter(self._t, float)
            Q = np.array(self._q)
        if t - T[-1] > tolerancia_s or T[-1] - T[0] < min(ventana_s, 0.05):
            return False
        sel = T >= min(t, T[-1]) - ventana_s
        if sel.sum() < 2 or T[sel][0] > min(t, T[-1]) - ventana_s + 0.1:
            return False
        Ts, Qs = T[sel], Q[sel]
        recorrido = np.degrees(np.max(Qs.max(0) - Qs.min(0)))
        dur = max(float(Ts[-1] - Ts[0]), 1e-3)
        return bool(recorrido <= max_deg_s * max(dur, 0.1) + 0.05)


class PoseMuneca:
    """T_mundo_cam en cada imagen y si la cámara estaba quieta. cadena: teleop_fr5.cinematica.CadenaFR5."""

    def __init__(self, cadena, T_brida_cam, fuente="calibrada", quieta_s=0.3, quieta_deg_s=0.5, historial=None):
        self.c = cadena
        self.T_brida_cam = None if T_brida_cam is None else np.asarray(T_brida_cam, float)
        self.fuente = fuente
        self.quieta_s, self.quieta_deg_s = float(quieta_s), float(quieta_deg_s)
        self.hist = historial if historial is not None else HistorialPoses()

    @property
    def calibrada(self):
        return self.T_brida_cam is not None and self.fuente == "calibrada"

    def T_mundo_cam(self, q):
        return self.c.fk_marcos(np.asarray(q, float))[5] @ self.T_brida_cam

    def en(self, t):
        """(T_mundo_cam o None, quieta, q o None) en el instante t."""
        if self.T_brida_cam is None:
            return None, False, None
        q = self.hist.en(t)
        if q is None:
            return None, False, None
        return self.T_mundo_cam(q), self.hist.quieto(t, self.quieta_s, self.quieta_deg_s), q


class LectorPoseBrazo:
    """Hilo que lee el canal «qbrazo» (lo escribe el modo autónomo, mapa.empaquetar_pose) y guarda cada pose REAL nueva
    con la hora a la que se escribió. También guarda las cápsulas de las piezas de la mano (para no tomar los dedos,
    que salen en la imagen, por una herramienta)."""

    def __init__(self, canal, historial, periodo_s=0.004):
        self.canal, self.hist, self.periodo_s = canal, historial, float(periodo_s)
        self.caps_mano = None
        self._t_caps = 0.0
        self.vivo = True
        self._t_ult = None
        threading.Thread(target=self._bucle, daemon=True, name="pose-brazo-muneca").start()

    def _bucle(self):
        from skill_shield.autonomo.mapa import desempaquetar_pose
        while self.vivo:
            try:
                b, t = self.canal.leer()
                if b and t is not None and t != self._t_ult:
                    self._t_ult = t
                    q, real, caps = desempaquetar_pose(b)
                    if q is not None and real:
                        self.hist.agregar(t, q)
                        if caps is not None:
                            self.caps_mano, self._t_caps = caps, t
            except Exception:                           # nunca debe tirar la cámara
                pass
            time.sleep(self.periodo_s)

    def caps_recientes(self, edad_max=1.0):
        return self.caps_mano if self.caps_mano is not None and time.monotonic() - self._t_caps <= edad_max else None

    def parar(self):
        self.vivo = False


def sobre_capsulas(P, caps, margen=0.015):
    """Máscara de los puntos P (N x 3, mundo) a menos de margen de alguna cápsula (n x 7: a, b, r)."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = np.zeros(len(P), bool)
    for c in np.asarray(caps, float).reshape(-1, 7):
        a, b, r = c[:3], c[3:6], c[6]
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip((P - a) @ ab / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(P))
        out |= np.linalg.norm(P - (a + t[:, None] * ab), axis=1) < r + margen
    return out


def angulo_desde_eje(T_brida_cam):
    """(ángulo en grados de la dirección eje de la brida → cámara en el marco de wrist3, distancia al eje en m)."""
    p = np.asarray(T_brida_cam, float)[:3, 3]
    return math.degrees(math.atan2(p[1], p[0])) % 360.0, float(math.hypot(p[0], p[1]))
