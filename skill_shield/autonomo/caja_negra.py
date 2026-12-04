"""
Caja negra de los intentos fallidos: los últimos segundos (AUTONOMO_CAJA_NEGRA_S, 10 s) de lo que vio cada cámara
(color con lo dibujado, profundidad y lo detectado) y de lo que hizo el robot (pose real, lo mandado, fase y estado)
más el plan, guardados en diagnosticos/caja_negra/<fecha>_<n>/ cuando la tarea falla o reintenta.

  · Cámaras (camara.py): CajaNegraCamara apunta cada imagen (a AUTONOMO_CAJA_NEGRA_HZ) y guarda al ver una petición
    nueva en el canal de congelar ({"caja_negra": {"id", "ruta"}}, la escribe modo.py).
  · Robot (Tarea): CajaNegraRobot apunta cada vuelta y guarda robot.jsonl, plan.json y motivo.txt al fallar.
  · Verla: python herramientas_diagnostico/ver_caja_negra.py diagnosticos/caja_negra/<carpeta>
Los relojes son time.monotonic() en todos los procesos (el mismo en Linux): se pueden juntar.
"""
import json
import os
import shutil
import threading
import time
from collections import deque

import numpy as np


class CajaNegraCamara:
    def __init__(self, nombre, segundos=10.0, hz=5.0):
        self.nombre, self.seg, self.periodo = str(nombre), float(segundos), 1.0 / max(float(hz), 0.1)
        self.buf = deque()
        self.t_ult = -1e9
        self.id_hecho = None
        self._lock = threading.Lock()

    def apuntar(self, ahora, img, prof, detecciones):
        """Una imagen (BGR, ya con lo dibujado), su profundidad (mm, uint16) y lo detectado (lista publicada)."""
        if ahora - self.t_ult < 0.999 * self.periodo or img is None:
            return
        import cv2
        self.t_ult = ahora
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        png = None
        if prof is not None:
            ok2, p = cv2.imencode(".png", np.ascontiguousarray(prof[::2, ::2]))
            png = p.tobytes() if ok2 else None
        with self._lock:
            self.buf.append((ahora, jpg.tobytes() if ok else None, png, detecciones))
            while self.buf and ahora - self.buf[0][0] > self.seg:
                self.buf.popleft()

    def mirar_peticion(self, d):
        """d: el JSON del canal de congelar. Si trae una petición nueva, guarda (en un hilo) y devuelve True."""
        cn = (d or {}).get("caja_negra")
        if not cn or cn.get("id") == self.id_hecho or not cn.get("ruta"):
            return False
        self.id_hecho = cn["id"]
        threading.Thread(target=self.guardar, args=(cn["ruta"],), daemon=True, name="caja-negra").start()
        return True

    def guardar(self, ruta):
        with self._lock:
            buf = list(self.buf)
        d = os.path.join(ruta, f"cam_{self.nombre}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "detecciones.jsonl"), "w", encoding="utf-8") as f:
            for i, (t, jpg, png, det) in enumerate(buf):
                if jpg is not None:
                    with open(os.path.join(d, f"{i:04d}_color.jpg"), "wb") as fi:
                        fi.write(jpg)
                if png is not None:
                    with open(os.path.join(d, f"{i:04d}_prof.png"), "wb") as fi:
                        fi.write(png)
                f.write(json.dumps(dict(i=i, t=round(t, 3), lista=det), ensure_ascii=False) + "\n")
        print(f"📼 [autónomo] Caja negra ({self.nombre}): {len(buf)} imágenes → {d}")


class CajaNegraRobot:
    def __init__(self, raiz, segundos=10.0, hz=20.0, max_carpetas=20, carpeta="diagnosticos/caja_negra"):
        self.dir = carpeta if os.path.isabs(carpeta) else os.path.join(raiz or ".", carpeta)
        self.seg, self.periodo, self.max = float(segundos), 1.0 / max(float(hz), 0.1), int(max_carpetas)
        self.buf = deque()
        self.t_ult = -1e9
        self.n = 0
        self.peticion = None                     # dict(id, ruta): la lee modo.py y la pasa a las cámaras

    def apuntar(self, ahora, **campos):
        if ahora - self.t_ult < 0.999 * self.periodo:
            return
        self.t_ult = ahora
        self.buf.append(dict(t=round(ahora, 3), **{k: _json(v) for k, v in campos.items()}))
        while self.buf and ahora - self.buf[0]["t"] > self.seg:
            self.buf.popleft()

    def guardar(self, motivo, plan=None, extra=None):
        """Guarda lo del robot y el plan, y pide a las cámaras lo suyo. Devuelve la carpeta (o None)."""
        self.n += 1
        ruta = os.path.join(self.dir, time.strftime("%Y%m%d_%H%M%S") + f"_{self.n:02d}")
        try:
            os.makedirs(ruta, exist_ok=True)
            with open(os.path.join(ruta, "motivo.txt"), "w", encoding="utf-8") as f:
                f.write(str(motivo) + "\n")
            with open(os.path.join(ruta, "robot.jsonl"), "w", encoding="utf-8") as f:
                for r in self.buf:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            with open(os.path.join(ruta, "plan.json"), "w", encoding="utf-8") as f:
                json.dump(dict(resumen_plan(plan), extra=_json(extra), t=round(time.monotonic(), 3)), f,
                          ensure_ascii=False, indent=1)
        except OSError as e:
            print(f"⚠️  Caja negra: no se pudo guardar ({e})")
            return None
        self.peticion = dict(id=os.path.basename(ruta), ruta=ruta)
        self._limpiar()
        print(f"📼 Caja negra: {ruta}")
        return ruta

    def _limpiar(self):
        try:
            viejas = sorted(d for d in os.listdir(self.dir) if os.path.isdir(os.path.join(self.dir, d)))
        except OSError:
            return
        for d in viejas[:-self.max] if self.max > 0 else []:
            shutil.rmtree(os.path.join(self.dir, d), ignore_errors=True)


def resumen_plan(plan):
    """Lo esencial de un plan para la caja negra: fases (nombre, mano, comprobar, posturas) y datos de agarre."""
    if plan is None:
        return dict(plan=None)
    fases = []
    for f in getattr(plan, "fases", []):
        fases.append(dict(nombre=f.nombre, mano=f.mano, comprobar=f.comprobar, dur=f.dur,
                          qs=None if f.qs is None else np.round(f.qs, 4).tolist()))
    return dict(nombre=getattr(plan, "nombre", None), q0=_json(getattr(plan, "q0", None)), fases=fases,
                herramienta=_json(getattr(plan, "herramienta", None)), agarre=_json(getattr(plan, "agarre", None)))


def _json(v):
    """Para json.dump: arrays a listas (redondeadas), lo demás tal cual si se puede."""
    if isinstance(v, np.ndarray):
        return np.round(v, 4).tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
