"""
Proceso `fr5_servo`: envía ServoJ al FAIRINO FR5 REAL cada 8 ms.

Hasta ahora el FR5 solo existía en MuJoCo. Este módulo arranca un PROCESO aparte (no un
hilo: el GIL del bucle principal — cámaras, MediaPipe, IK, torch — metería retrasos de
decenas de ms) que habla con la controladora del FR5 por el SDK Python de FAIRINO y le
manda `ServoJ` a ritmo fijo (FR5_PERIODO_S = 0.008).

Reparto:
  · Bucle principal / HiloFisica → `FR5Servo.publicar(q_rad)`: deja el último objetivo de
    joint1..6 (rad, convenio del MJCF) en memoria compartida. No espera a nada.
  · Proceso fr5_servo, cada 8 ms:
      1. lee el objetivo (si lleva más de FR5_WATCHDOG_S sin llegar → mantiene la pose)
      2. rad → grados (signo/offset por joint), recorta a los límites del FR5 con margen
      3. genera un paso con VELOCIDAD y ACELERACIÓN limitadas (frena a tiempo, sin pasarse)
      4. robot.ServoJ(...)  — o solo lo calcula si FR5_SIMULACRO = True
  · Al habilitar se parte de la pose REAL del robot (GetActualJointPosDegree); si la del
    simulador está lejos (> FR5_DESFASE_MAX_DEG) el robot se acerca DESPACIO
    (FR5_VEL_APROX_DEG_S) y solo después pasa a la velocidad normal.

Seguridad (no sustituye a la seta de emergencia ni a las zonas de seguridad del FR5):
  · Si el proceso principal muere, este proceso lo detecta (cambia el ppid) y termina con
    ServoMoveEnd.
  · FR5_ERRORES_MAX ServoJ fallidos seguidos → deja de enviar y avisa.

Prueba aislada (sin cámaras ni MuJoCo), por ejemplo mañana al llegar el robot:
    python -m skill_shield.hardware.fr5_servo                 # conecta, lee y SIMULA 5 s
    python -m skill_shield.hardware.fr5_servo --real          # mantiene la pose actual 5 s
    python -m skill_shield.hardware.fr5_servo --real --oscilar 2   # joint6 ±2° despacio

Requiere el SDK Python de FAIRINO (no está en PyPI): carpeta `fairino/` del repositorio
oficial fairino-python-sdk, en el PYTHONPATH o en FR5_SDK_RUTA.
"""
import math
import multiprocessing as mp
import os
import sys
import threading
import time

import numpy as np

# Estados del proceso (FR5Servo.estado()["estado"])
INICIANDO, ESPERA, ACERCANDO, ENVIANDO, ERROR, TERMINADO, RECONECTANDO = range(7)
NOMBRE_ESTADO = {INICIANDO: "iniciando", ESPERA: "conectado (en espera)",
                 ACERCANDO: "acercándose a la pose del simulador", ENVIANDO: "enviando ServoJ",
                 ERROR: "ERROR", TERMINADO: "terminado",
                 RECONECTANDO: "sin conexión (reintentando solo)"}

# Rangos reales del FR5 en grados (los mismos que LIMITES_CTRL_BRAZO de config.py)
LIMITES_FR5_DEG = [(-175.0, 175.0), (-265.0, 85.0), (-160.0, 160.0),
                   (-265.0, 85.0), (-175.0, 175.0), (-175.0, 175.0)]

PARAMETROS_POR_DEFECTO = dict(
    FR5_IP="192.168.58.2",          # IP de fábrica de la controladora FAIRINO
    FR5_SDK_RUTA=None,              # carpeta que CONTIENE fairino/ (None = ya está en el path)
    FR5_PERIODO_S=0.008,            # 8 ms entre ServoJ (también es el cmdT que se le pasa)
    FR5_CMD_TYPE=0,                 # 0 = XML-RPC · 1 = UDP (puerto 20007, menos latencia)
    FR5_SIMULACRO=True,             # True = conecta y lee, pero NO manda ServoJ
    FR5_VEL_MAX_DEG_S=60.0,         # tope de velocidad por joint (el FR5 admite ~180°/s)
    FR5_ACEL_MAX_DEG_S2=300.0,      # tope de aceleración por joint
    FR5_ACEL_FRENADA_DEG_S2=None,   # frenada en lo imprevisto (watchdog, objetivo que se para); None = 3 × la de arriba
    FR5_VEL_APROX_DEG_S=10.0,       # velocidad al acercarse a la pose del simulador
    FR5_DESFASE_MAX_DEG=5.0,        # por debajo de esto se considera "sincronizado"
    FR5_MARGEN_LIMITES_DEG=3.0,     # no se piden posiciones a menos de esto de los topes
    FR5_WATCHDOG_S=0.25,            # sin objetivos nuevos durante esto → mantener pose
    FR5_ERRORES_MAX=10,             # ServoJ fallidos SEGUIDOS antes de dejar de enviar
    FR5_SIGNO=(1, 1, 1, 1, 1, 1),   # MJCF → controladora (comprobar joint a joint)
    FR5_OFFSET_DEG=(0, 0, 0, 0, 0, 0),
    FR5_PRIORIDAD_RT=50,            # SCHED_FIFO si hay permisos (0 = no intentarlo)
    FR5_CPU=None,                   # núcleo fijo para el proceso (None = cualquiera)
    FR5_TIMEOUT_CONEXION_S=5.0,
    FR5_FIJAR_LIMITES_BLANDOS=False,  # escribir los límites blandos en la controladora al conectar
    FR5_LIMITES_BLANDOS_DEG=None,     # ((min, max) × 6) en grados; None = no tocar
    # posturas que NUNCA (la mano da con el giro del J4): [((joint, mín, máx), (joint, mín, máx))], grados de la
    # controladora; prohibida si TODOS los joints de una zona están a la vez en su rango. None = ninguna
    FR5_ZONAS_PROHIBIDAS_DEG=None,
    # detección de colisiones (None = no tocar lo que tenga la controladora)
    FR5_CARGA_KG=None,                # masa de lo que cuelga de la brida (mano + adaptador), kg
    FR5_CARGA_CDM_MM=None,            # su centro de masas en el marco de la brida (x, y, z) mm
    FR5_ANGULO_INSTALACION=None,      # (inclinación, giro) en grados, como en la WebApp
    FR5_NIVEL_COLISION=None,          # 6 niveles 1-10 (más alto = hace falta más fuerza)
    FR5_ESTRATEGIA_COLISION=None,     # 0 pausa con error · 2 para con error · (ver SDK)
    FR5_PARAR_SI_COLISION=True,       # colisión/fallo durante el ServoJ → dejar de enviar YA
    # herramienta (TCP) en la palma de la ORCA (None = no tocar la de la controladora)
    FR5_TCP_MM=None,                  # (x, y, z, rx, ry, rz) mm/° del TCP respecto a la brida
    FR5_HERRAMIENTA_ID=1,             # nº de sistema de herramienta en la controladora (1-14)
    FR5_RESET_REHABILITAR=True,       # el reset también hace disable → enable
    # reconexión automática (apagar y encender el FR5 sin reiniciar el programa).
    # False = como antes: si no conecta al arrancar o se pierde, hay que reiniciar el programa.
    FR5_RECONECTAR=False,
    FR5_RECONEXION_S=2.0,             # cada cuánto se vuelve a mirar si la controladora contesta
    FR5_PERDIDA_S=2.0,                # sin respuesta de la controladora durante esto → conexión perdida
    FR5_RPC_TIMEOUT_S=2.0,            # tiempo máximo de cada llamada XML-RPC (antes: infinito)
)

# Índices de la memoria compartida de estado
_E_ESTADO, _E_CICLOS, _E_RETRASOS, _E_ERR, _E_PER_MED, _E_PER_MAX, _E_SJ_MED, _E_SJ_MAX = range(8)
_E_QCMD = 8           # 8..13: último comando enviado (o pose real si no se envía), grados
_E_QREAL = 14         # 14..19: pose REAL leída del robot (grados)
_E_TREAL = 20         # time.monotonic() de esa lectura
_E_MAIN, _E_SUB, _E_COLIS, _E_RSTATE = 21, 22, 23, 24   # códigos de fallo de la controladora
_E_TOR = 25          # 25..30: par REAL de cada joint (N·m, del paquete de estado), para identificar la carga
_E_HAB = 31          # rbtEnableState de la controladora (1 = habilitado, 0 = no; −1 = no se sabe)
_E_CARGA_CTRL = 32   # carga que tiene puesta la controladora (kg, GetTargetPayload; −1 = no se sabe)
_E_TOR_TGT = 33      # 33..38: par de CONSIGNA de cada joint (jt_tgt_tor, N·m), para el diagnóstico
_E_CDM_CTRL = 39     # 39..41: centro de masas de la carga de la controladora (mm, brida; NaN = no se sabe)
_E_CARGA_HECHA = 42  # nº de la última petición de carga atendida (poner_carga)
_E_CARGA_COD = 43    # su resultado: 0 = puesta (o simulacro); otro = código de error de la controladora
_N_ESTADO = 44
PERIODO_LECTURA_S = 0.02    # pose real: 50 Hz (del paquete de estado en tiempo real, sin RPC)


# ══════════════════════════════════════════════════════════════════════════════
# LADO DEL PROCESO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

class FR5Servo:
    """Asa del proceso fr5_servo para el programa principal."""

    def __init__(self, **parametros):
        self.p = dict(PARAMETROS_POR_DEFECTO)
        self.p.update({k: v for k, v in parametros.items() if k in PARAMETROS_POR_DEFECTO})
        # fork: arrancamos ANTES de abrir el visor/cámaras (main() lo hace así), y el hijo
        # solo usa sockets. "spawn" reimportaría Skill_Shield_Nivel_6 entero (torch, MediaPipe…).
        self._ctx = mp.get_context("fork")
        self._obj = self._ctx.Array("d", 8)      # q0..q5 (rad), t_publicación, nº de secuencia
        self._est = self._ctx.Array("d", _N_ESTADO)
        self._est[_E_HAB] = -1                   # aún no se sabe si está habilitado
        self._est[_E_CARGA_CTRL] = -1
        self._est[_E_CDM_CTRL:_E_CDM_CTRL + 3] = [float("nan")] * 3
        self._carga = self._ctx.Array("d", 5)    # petición de carga: nº, kg, x, y, z (mm, brida)
        self._n_carga = 0
        self._habilitado = self._ctx.Value("i", 0)
        self._reset = self._ctx.Value("i", 0)    # petición de ResetAllError
        self._salir = self._ctx.Event()
        self._listo = self._ctx.Event()          # el hijo ya intentó conectar
        self._proc = None
        self._seq = 0

    @classmethod
    def desde_config(cls, espacio):
        """Toma los FR5_* de un diccionario (p. ej. globals() tras `from config import *`)."""
        return cls(**{k: espacio[k] for k in PARAMETROS_POR_DEFECTO if k in espacio})

    def iniciar(self, esperar=True):
        """Arranca el proceso y (opcionalmente) espera a saber si conectó. Devuelve True si OK."""
        self._proc = self._ctx.Process(
            target=_proceso_fr5_servo, name="fr5_servo", daemon=True,
            args=(self.p, self._obj, self._est, self._habilitado, self._salir, self._listo, self._reset,
                  self._carga))
        self._proc.start()
        if esperar:
            self._listo.wait(self.p["FR5_TIMEOUT_CONEXION_S"] + 2.0)
        ok = self.conectado
        modo = "SIMULACRO (no se envía nada)" if self.p["FR5_SIMULACRO"] else "REAL"
        print(f"🦾 fr5_servo [{modo}] {self.p['FR5_IP']}: {self.estado()['texto']}")
        return ok

    def publicar(self, q_rad):
        """Último objetivo de joint1..6 en rad (convenio del MJCF). Barato: llamable a 500 Hz."""
        self._seq += 1
        with self._obj.get_lock():
            self._obj[0:6] = [float(v) for v in q_rad[:6]]
            self._obj[6] = time.monotonic()
            self._obj[7] = float(self._seq)

    def habilitar(self, si=True):
        """True: empieza a mandar ServoJ (desde la pose real) · False: ServoMoveEnd y espera."""
        self._habilitado.value = 1 if si else 0

    def resetear(self):
        """ServoMoveEnd + ResetAllError en la controladora (tras una colisión o un fallo).
        y después disable → enable (FR5_RESET_REHABILITAR), para las falsas colisiones.
        El brazo queda DESARMADO: hay que volver a armar (pedal / ARMAR)."""
        self._habilitado.value = 0
        self._reset.value = 1

    @property
    def conectado(self):
        """Conectado y SIN error: se le pueden mandar comandos."""
        return self._proc is not None and self._proc.is_alive() and \
            int(self._est[_E_ESTADO]) in (ESPERA, ACERCANDO, ENVIANDO)

    @property
    def en_linea(self):
        """Conectado, aunque esté en ERROR (la pose real se sigue leyendo)."""
        return self._proc is not None and self._proc.is_alive() and \
            int(self._est[_E_ESTADO]) in (ESPERA, ACERCANDO, ENVIANDO, ERROR)

    @property
    def en_error(self):
        return self.en_linea and int(self._est[_E_ESTADO]) == ERROR

    def estado(self):
        e = list(self._est[:])
        cod = int(e[_E_ESTADO])
        return dict(estado=cod, texto=NOMBRE_ESTADO.get(cod, "?"), ciclos=int(e[_E_CICLOS]),
                    retrasos=int(e[_E_RETRASOS]), errores_servoj=int(e[_E_ERR]),
                    periodo_medio_ms=e[_E_PER_MED], periodo_max_ms=e[_E_PER_MAX],
                    servoj_medio_ms=e[_E_SJ_MED], servoj_max_ms=e[_E_SJ_MAX],
                    q_deg=e[_E_QCMD:_E_QCMD + 6], q_real_deg=e[_E_QREAL:_E_QREAL + 6],
                    edad_real_s=(time.monotonic() - e[_E_TREAL]) if e[_E_TREAL] else None,
                    codigo=(int(e[_E_MAIN]), int(e[_E_SUB])), colision=bool(e[_E_COLIS]),
                    estado_robot=int(e[_E_RSTATE]))

    def q_real_rad(self, max_edad_s=0.3):
        """Pose REAL del FR5 en el convenio del MJCF (rad), o None si no hay lectura reciente.
        Inversa de q_FR5[°] = SIGNO · grados(q_MJCF) + OFFSET. (También en ERROR: el gemelo
        sigue enseñando el robot.)"""
        if not self.en_linea:
            return None
        e = self._est[:]
        if not e[_E_TREAL] or time.monotonic() - e[_E_TREAL] > max_edad_s:
            return None
        q_deg = np.asarray(e[_E_QREAL:_E_QREAL + 6], float)
        return np.radians(q_deg - np.asarray(self.p["FR5_OFFSET_DEG"], float)) \
            * np.asarray(self.p["FR5_SIGNO"], float)

    def par_real(self, max_edad_s=0.3):
        """Par REAL de cada joint (N·m, en el sentido del MJCF: × FR5_SIGNO), o None."""
        if not self.en_linea:
            return None
        e = self._est[:]
        if not e[_E_TREAL] or time.monotonic() - e[_E_TREAL] > max_edad_s:
            return None
        return np.asarray(e[_E_TOR:_E_TOR + 6], float) * np.asarray(self.p["FR5_SIGNO"], float)

    def habilitado_ctrl(self):
        """¿Está el FR5 habilitado en la controladora? True / False, o None si no se sabe."""
        if not self.en_linea:
            return None
        h = int(self._est[_E_HAB])
        return None if h < 0 else h != 0

    def diag_par(self):
        """Para el diagnóstico de la carga: (par de consigna J1-J6 en N·m o None, carga de la
        controladora en kg o None). Ambos tal como los da la controladora (sin FR5_SIGNO)."""
        if not self.en_linea:
            return None, None
        e = self._est[:]
        tgt = list(e[_E_TOR_TGT:_E_TOR_TGT + 6])
        c = e[_E_CARGA_CTRL]
        return (tgt if any(abs(v) > 1e-9 for v in tgt) else None), (None if c < 0 else float(c))

    def carga_ctrl(self):
        """(kg, centro de masas en mm en la brida) que tiene puestos la controladora, o None si no se sabe."""
        if not self.en_linea:
            return None
        e = self._est[:]
        if e[_E_CARGA_CTRL] < 0:
            return None
        c = e[_E_CDM_CTRL:_E_CDM_CTRL + 3]
        return float(e[_E_CARGA_CTRL]), (None if any(v != v for v in c) else tuple(float(v) for v in c))

    def poner_carga(self, kg, cdm_mm=(0.0, 0.0, 0.0)):
        """Pide escribir en la controladora la carga de la brida: kg y centro de masas (mm, marco de la brida). Se
        hace con el brazo PARADO: el proceso la aplica cuando no está mandando ServoJ (habilitar(False) antes).
        Devuelve el nº de la petición, para carga_hecha()."""
        self._n_carga += 1
        x, y, z = (float(v) for v in (cdm_mm if cdm_mm is not None else (0.0, 0.0, 0.0)))
        with self._carga.get_lock():
            self._carga[1:5] = [float(kg), x, y, z]
            self._carga[0] = float(self._n_carga)
        return self._n_carga

    def carga_hecha(self, n):
        """None mientras la petición n de poner_carga está pendiente; si no, su resultado (0 = puesta)."""
        e = self._est[:]
        if int(e[_E_CARGA_HECHA]) < int(n):
            return None
        return int(e[_E_CARGA_COD])

    @property
    def enviando(self):
        """True mientras el proceso manda ServoJ (habilitado y sin error)."""
        return self.conectado and int(self._est[_E_ESTADO]) in (ACERCANDO, ENVIANDO)

    def parar(self, timeout=2.0):
        """ServoMoveEnd + CloseRPC en el hijo y espera a que termine."""
        if self._proc is None:
            return
        self._habilitado.value = 0
        self._salir.set()
        self._proc.join(timeout)
        if self._proc.is_alive():
            print("⚠ fr5_servo no terminó a tiempo → terminate()")
            self._proc.terminate()
            self._proc.join(1.0)
        self._proc = None


def sincronizar_mujoco(modelo, datos, q, qpos_idx, dof_idx, ctrl_idx):
    """Pone el brazo del simulador EXACTAMENTE en q (rad): posición, velocidad 0 y ctrl = q,
    para que la simulación, la IK y el generador suave arranquen de la postura REAL."""
    import mujoco
    for k in range(6):
        datos.qpos[qpos_idx[k]] = float(q[k])
        datos.qvel[dof_idx[k]] = 0.0
        datos.ctrl[ctrl_idx[k]] = float(q[k])
    mujoco.mj_forward(modelo, datos)


# ══════════════════════════════════════════════════════════════════════════════
# LADO DEL PROCESO fr5_servo
# ══════════════════════════════════════════════════════════════════════════════

def _importar_sdk(ruta):
    if ruta:
        sys.path.insert(0, ruta)
    from fairino import Robot     # noqa: E402  (SDK oficial de FAIRINO)
    return Robot


def _prioridad_tiempo_real(p):
    if p["FR5_CPU"] is not None:
        try:
            os.sched_setaffinity(0, {int(p["FR5_CPU"])})
        except Exception as e:
            print(f"  fr5_servo: no puedo fijar la CPU {p['FR5_CPU']} ({e})")
    if p["FR5_PRIORIDAD_RT"]:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(p["FR5_PRIORIDAD_RT"])))
            print(f"  fr5_servo: prioridad de tiempo real SCHED_FIFO {p['FR5_PRIORIDAD_RT']}")
        except (PermissionError, AttributeError, OSError):
            try:
                os.nice(-10)
            except OSError:
                pass   # sin permisos: se queda con la prioridad normal (suele bastar)


class _LlamadaServoJ:
    """Adapta la firma de ServoJ: SDK v2 (con axisPos) o v1 antiguo (sin axisPos)."""

    def __init__(self, robot, p):
        self.robot, self.p = robot, p
        self.v2 = True
        self.epos = [0.0, 0.0, 0.0, 0.0]
        # ServoJ por UDP (cmdType 1): si los primeros envíos fallan, se vuelve a XML-RPC (0) y se avisa
        self.tipo = int(p.get("FR5_CMD_TYPE", 0) or 0)
        self._udp_ok, self._udp_mal = 0, 0

    def __call__(self, q_deg, cmd_id):
        q = [float(v) for v in q_deg]
        if self.v2:
            try:
                r = self.robot.ServoJ(joint_pos=q, axisPos=self.epos, acc=0.0, vel=0.0,
                                      cmdT=self.p["FR5_PERIODO_S"], filterT=0.0, gain=0.0,
                                      id=cmd_id, cmdType=self.tipo)
                if self.tipo == 1 and self._udp_ok < 25:     # mientras no esté claro que el UDP va bien
                    if _ret(r) == 0:
                        self._udp_ok += 1
                    else:
                        self._udp_mal += 1
                        if self._udp_mal >= 3:
                            self.tipo = 0
                            print(f"  fr5_servo: ServoJ por UDP no funciona (código {_ret(r)}) → vuelvo a XML-RPC")
                return r
            except TypeError:
                self.v2 = False
                print("  fr5_servo: SDK antiguo (ServoJ sin axisPos/cmdType) → firma v1")
        return self.robot.ServoJ(q, 0.0, 0.0, self.p["FR5_PERIODO_S"], 0.0, 0.0)


class _LectorPoseReal:
    """Pose real (°): del paquete de estado en tiempo real del SDK (lo actualiza su hilo de
    estado, sin RPC) y, si este SDK no lo tiene, GetActualJointPosDegree (RPC) a 10 Hz."""

    def __init__(self, robot):
        self.robot = robot
        self.rapido = True
        self.t_rpc = 0.0
        self.par = None                  # par real de cada joint (N·m) de la última lectura rápida
        self.hab = -1                    # rbtEnableState (1 = habilitado, 0 = no, −1 = no se sabe)
        self.par_tgt = None              # par de consigna (jt_tgt_tor), solo para el diagnóstico

    def __call__(self, ahora):
        if self.rapido:
            try:
                r = self.robot.GetRobotRealTimeState()
                pkg = r[1] if isinstance(r, (tuple, list)) else r
                try:
                    self.par = [float(v) for v in list(pkg.jt_cur_tor)[:6]]
                except Exception:
                    self.par = None
                try:
                    self.hab = int(pkg.rbtEnableState)
                except Exception:
                    self.hab = -1
                try:
                    self.par_tgt = [float(v) for v in list(pkg.jt_tgt_tor)[:6]]
                except Exception:
                    self.par_tgt = None
                q = [float(v) for v in list(pkg.jt_cur_pos)[:6]]
                if len(q) == 6 and any(abs(v) > 1e-9 for v in q):
                    return q
            except Exception:
                pass
            self.rapido = False
            print("  fr5_servo: este SDK no da el estado en tiempo real → pose real por RPC a 10 Hz")
        if ahora - self.t_rpc < 0.1:
            return None
        self.t_rpc = ahora
        try:
            r = self.robot.GetActualJointPosDegree(1)
            if _ret(r) == 0:
                return [float(v) for v in list(r[1])[:6]]
        except Exception:
            pass
        return None


def _limites_blandos(robot, p, q_real):
    """Escribe (o, en simulacro, solo compara) los límites blandos de los joints en la
    controladora. Devuelve los límites que hay que respetar (grados, (6, 2)) o None."""
    lim = p.get("FR5_LIMITES_BLANDOS_DEG")
    if lim is None:
        return None
    lim = np.asarray(lim, dtype=float).reshape(6, 2)
    try:
        r = robot.GetJointSoftLimitDeg(0)
        actuales = np.asarray(r[1], dtype=float).reshape(6, 2) if _ret(r) == 0 else None
    except Exception:
        actuales = None
    if actuales is not None:
        print("  fr5_servo: límites blandos en la controladora (°): "
              + "  ".join(f"j{i + 1}[{a:.0f},{b:.0f}]" for i, (a, b) in enumerate(actuales)))
    if not p.get("FR5_FIJAR_LIMITES_BLANDOS"):
        return actuales
    fuera = [i + 1 for i in range(6) if not (lim[i, 0] <= q_real[i] <= lim[i, 1])]
    if fuera:
        print(f"⚠ fr5_servo: el robot está FUERA de los límites blandos nuevos en j{fuera} → "
              f"no los escribo (llévalo dentro con el mando y vuelve a arrancar)")
        return actuales
    if actuales is not None and np.allclose(actuales, lim, atol=0.05):
        print("✓ fr5_servo: límites blandos ya puestos")
        return lim
    if p["FR5_SIMULACRO"]:
        print("  fr5_servo [SIMULACRO]: pondría los límites blandos (°): "
              + "  ".join(f"j{i + 1}[{a:.0f},{b:.0f}]" for i, (a, b) in enumerate(lim)))
        return actuales
    try:
        e_pos = _ret(robot.SetLimitPositive([float(v) for v in lim[:, 1]]))
        e_neg = _ret(robot.SetLimitNegative([float(v) for v in lim[:, 0]]))
    except Exception as e:
        e_pos = e_neg = f"excepción: {e}"
    try:
        r = robot.GetJointSoftLimitDeg(0)
        leidos = np.asarray(r[1], dtype=float).reshape(6, 2) if _ret(r) == 0 else None
    except Exception:
        leidos = None
    if e_pos == 0 and e_neg == 0 and leidos is not None and np.allclose(leidos, lim, atol=0.05):
        print("✓ fr5_servo: límites blandos escritos y comprobados en la controladora")
        return lim
    print(f"⚠ fr5_servo: NO se pudieron fijar los límites blandos (SetLimitPositive → {e_pos}, "
          f"SetLimitNegative → {e_neg}). Ponlos a mano en la web del FR5 (ajustes de seguridad).")
    return leidos if leidos is not None else actuales


def _ret(r):
    """Los métodos del SDK devuelven err o (err, datos)."""
    return r[0] if isinstance(r, (tuple, list)) else r


_TIMEOUT = "SIN RESPUESTA"


def _proxy_directo(ip, timeout=3.0):
    """Conexión XML-RPC suelta con la controladora (puerto 20003), con tiempo máximo y SIN pasar
    por la clase RPC del SDK. Crear otro Robot.RPC no vale: abre una segunda conexión de estado
    (CNDE, puerto 20005) que la controladora rechaza, y al fallar el SDK marca RPC.is_connect =
    False para TODO el proceso (todas las llamadas devuelven -4). Los nombres de los métodos
    XML-RPC son los mismos que los del SDK (ResetAllError, RobotEnable, ServoMoveEnd…)."""
    import xmlrpc.client

    class _Transporte(xmlrpc.client.Transport):
        def make_connection(self, host):
            c = super().make_connection(host)
            c.timeout = timeout
            return c
    return xmlrpc.client.ServerProxy(f"http://{ip}:20003", transport=_Transporte())


def _directo(proxy, metodo, *args):
    """Código de error de una llamada XML-RPC directa (o el texto del fallo)."""
    try:
        return _ret(getattr(proxy, metodo)(*args))
    except Exception as e:                       # noqa: BLE001 (timeout, conexión rechazada…)
        return f"{type(e).__name__}: {e}"


class FR5SinRespuesta(RuntimeError):
    """La controladora no contesta (apagada, cable, reinicio…). NO hereda de OSError a propósito:
    varias funciones del SDK (ServoJ por XML-RPC, GetControllerIP…) reintentan PARA SIEMPRE con
    `except socket.error`; con esta excepción el fallo sale y fr5_servo no se queda colgado."""


class _ProxySeguro:
    """Sustituto de la conexión XML-RPC interna del SDK (robot.robot) con tiempo máximo por
    llamada y los fallos de red convertidos en FR5SinRespuesta (reconexión)."""

    def __init__(self, ip, timeout):
        self._px = _proxy_directo(ip, timeout)

    def __getattr__(self, nombre):
        import http.client
        metodo = getattr(self._px, nombre)

        def _llamar(*args):
            try:
                return metodo(*args)
            except (OSError, http.client.HTTPException) as e:
                raise FR5SinRespuesta(f"{nombre}: {type(e).__name__}: {e}") from None
        return _llamar


def _renovar_xmlrpc(robot, ip, p=None):
    """Cambia la conexión XML-RPC interna del SDK por una nueva (la vieja puede tener una
    petición colgada). La conexión de estado del SDK (CNDE) no se toca.
    con FR5_RECONECTAR, la nueva es un _ProxySeguro (con tiempo máximo)."""
    import xmlrpc.client
    if p is not None and p.get("FR5_RECONECTAR"):
        robot.robot = _ProxySeguro(ip, float(p.get("FR5_RPC_TIMEOUT_S", 2.0)))
    else:
        robot.robot = xmlrpc.client.ServerProxy(f"http://{ip}:20003")


def _controladora_contesta(px):
    """True si la controladora responde a una llamada XML-RPC barata (cualquier código vale:
    lo que importa es que hay alguien al otro lado)."""
    return not isinstance(_directo(px, "GetControllerIP"), str)


def _hilo_latido(ip, vivo, parar, periodo=0.5, timeout=1.0):
    """hilo que pregunta a la controladora cada `periodo` s por una conexión XML-RPC
    propia (con tiempo máximo) y apunta en vivo[0] cuándo contestó por última vez. Así se nota
    que el FR5 se ha apagado aunque el SDK siga devolviendo la última pose (su conexión de estado
    CNDE no avisa cuando el robot se apaga de golpe: solo deja de recibir)."""
    def _bucle():
        px = _proxy_directo(ip, timeout)
        while not parar.wait(periodo):
            if _controladora_contesta(px):
                vivo[0] = time.monotonic()
    h = threading.Thread(target=_bucle, name="fr5_latido", daemon=True)
    h.start()
    return h


def _cnde_caido(robot):
    """True si el hilo de estado del SDK (CNDE, puerto 20005) marcó un fallo de comunicación."""
    try:
        return int(getattr(robot, "_com_err_flag", [0])[0]) != 0
    except Exception:
        return False


def _rpc(f, *args, timeout=2.0):
    """Llama al SDK sin quedarse colgado: tras una colisión la controladora puede no
    contestar (p. ej. a ServoMoveEnd) y el SDK espera para siempre. La llamada va en un hilo; si
    no vuelve en `timeout` s, devuelve _TIMEOUT y el bucle de fr5_servo sigue vivo."""
    res = {}

    def _correr():
        try:
            res["r"] = f(*args)
        except Exception as e:                   # noqa: BLE001
            res["e"] = e
    h = threading.Thread(target=_correr, daemon=True)
    h.start()
    h.join(timeout)
    if h.is_alive():
        return _TIMEOUT
    if "e" in res:
        return f"excepción: {res['e']}"
    return res["r"]


def _leer_codigos(robot):
    """(main_code, sub_code, colisión, estado del robot) del paquete de estado (sin RPC)."""
    try:
        r = robot.GetRobotRealTimeState()
        pkg = r[1] if isinstance(r, (tuple, list)) else r
        return (int(pkg.main_code), int(pkg.sub_code), int(getattr(pkg, "collisionState", 0)),
                int(pkg.robot_state))
    except Exception:
        return None


def _suscribir_estado(Robot, ip):
    """Pide a la controladora que mande también los NIVELES DE COLISIÓN por la conexión de estado (CNDE, puerto
    20005). El SDK no los incluye por defecto (GetRobotRealTimeState().collisionLevel sale a 0) y solo deja cambiar
    la lista ANTES de abrir la conexión. True si quedan pedidos."""
    RS = getattr(Robot, "RobotState", None)
    anadir = getattr(Robot, "AddRobotRealtimeState", None)
    if RS is None or anadir is None or not hasattr(RS, "CollisionLevel"):
        return False
    actuales = (getattr(Robot, "_ip_states", None) or {}).get(ip) or getattr(Robot, "DEFAULT_CNDE_STATES", [])
    if RS.CollisionLevel in actuales:
        return True
    try:
        return anadir([RS.CollisionLevel], ip=ip) == 0
    except Exception as e:
        print(f"  fr5_servo: no pude pedir los niveles de colisión a la controladora ({e})")
        return False


def _leer_carga_ctrl(robot, est):
    """Carga (kg) y centro de masas (mm, brida) que tiene puestos la controladora → memoria compartida."""
    try:
        r_ = robot.GetTargetPayload(0)
        est[_E_CARGA_CTRL] = float(r_[1]) if _ret(r_) == 0 and r_[1] is not None else -1
    except Exception:
        est[_E_CARGA_CTRL] = -1
    try:
        r_ = robot.GetTargetPayloadCog(0)
        if _ret(r_) == 0 and r_[1] is not None:
            est[_E_CDM_CTRL:_E_CDM_CTRL + 3] = [float(v) for v in list(r_[1])[:3]]
    except Exception:
        pass


def _aplicar_carga(robot, p, carga, est):
    """Escribe en la controladora la carga pedida (kg + centro de masas en mm, brida) y deja el resultado en la
    memoria compartida. Solo con el brazo parado (sin ServoJ). En simulacro no manda nada."""
    with carga.get_lock():
        n, kg, x, y, z = (float(v) for v in carga[:5])
    txt = f"{kg:.2f} kg, centro de masas ({x:.0f}, {y:.0f}, {z:.0f}) mm"
    if p["FR5_SIMULACRO"]:
        print(f"  fr5_servo [SIMULACRO]: pondría la carga medida = {txt}")
        cod = 0
    else:
        r1 = _ret(_rpc(robot.SetLoadWeight, 0, kg, timeout=2.0))
        r2 = _ret(_rpc(robot.SetLoadCoord, x, y, z, 0, timeout=2.0))
        cod = r1 if r1 != 0 else r2
        print(f"  fr5_servo: carga de la brida = {txt} → " + ("✓" if cod == 0 else f"⚠ código {cod}"))
        _leer_carga_ctrl(robot, est)
    if cod == 0 and p["FR5_SIMULACRO"]:
        est[_E_CARGA_CTRL] = kg
        est[_E_CDM_CTRL:_E_CDM_CTRL + 3] = [x, y, z]
    est[_E_CARGA_COD] = cod if isinstance(cod, (int, float)) else -1
    est[_E_CARGA_HECHA] = n


def _guardar_controladora(datos):
    """Lo que tiene puesto la controladora (seguridad y carga) en calibraciones/datos/fr5_controladora.json, para
    tenerlo en el historial y poder copiarlo a config.py."""
    import json
    raiz = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ruta = os.path.join(raiz, "calibraciones", "datos", "fr5_controladora.json")
    if not os.path.isdir(os.path.dirname(ruta)):
        return None
    try:                                        # igual que la última vez: no se toca (ni su fecha)
        with open(ruta, encoding="utf-8") as f:
            antes = json.load(f)
        if {k: v for k, v in antes.items() if k != "fecha"} == json.loads(json.dumps(datos)):
            return ruta
    except (OSError, ValueError):
        pass
    try:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(dict(datos, fecha=time.strftime("%Y-%m-%dT%H:%M:%S")), f, indent=2, ensure_ascii=False)
        return ruta
    except OSError:
        return None


def _configurar_colisiones(robot, p):
    """enseña (y si config lo pide, ESCRIBE) lo que decide las colisiones falsas:
    carga en la brida, ángulo de instalación, niveles y estrategia de colisión. Lo que tiene la controladora se
    guarda en calibraciones/datos/fr5_controladora.json (para el historial y para copiarlo a config.py)."""
    leido = {}
    try:
        r = robot.GetRobotInstallAngle()
        if _ret(r) == 0:
            leido["angulo_instalacion_deg"] = [float(r[1][0]), float(r[1][1])]
            print(f"  fr5_servo: ángulo de instalación en la controladora: inclinación "
                  f"{float(r[1][0]):.1f}°, giro {float(r[1][1]):.1f}°")
    except Exception:
        pass
    try:
        time.sleep(0.1)                         # que llegue algún paquete de estado con los niveles
        r = robot.GetRobotRealTimeState()
        pkg = r[1] if isinstance(r, (tuple, list)) else r
        niveles = [int(v) for v in list(pkg.collisionLevel)[:6]]
        if any(niveles):
            leido["niveles_colision"] = niveles
            print("  fr5_servo: niveles de colisión en la controladora: "
                  + " ".join(f"j{i + 1}={v}" for i, v in enumerate(niveles)))
        else:
            print("  fr5_servo: la controladora no manda los niveles de colisión por la conexión de estado (salen a 0):"
                  " míralos en la WebApp (ajustes de seguridad)")
    except Exception:
        pass
    # la carga y el centro de masas que tiene AHORA la controladora (los de la WebApp o los de la última vez)
    try:
        rw, rc = robot.GetTargetPayload(0), robot.GetTargetPayloadCog(0)
        if _ret(rw) == 0 and _ret(rc) == 0 and rw[1] is not None and rc[1] is not None:
            cog = [float(v) for v in rc[1]]
            leido.update(carga_kg=float(rw[1]), cdm_mm=cog)
            print(f"  fr5_servo: carga en la controladora: {float(rw[1]):.2f} kg, centro de masas "
                  f"({cog[0]:.0f}, {cog[1]:.0f}, {cog[2]:.0f}) mm")
            if p.get("FR5_CARGA_CDM_MM") is None and max(abs(v) for v in cog) < 1.0 and float(rw[1]) > 0.1:
                print("  ⚠ fr5_servo: el centro de masas de la carga está en (0, 0, 0) (en la brida): con la mano, la "
                      "controladora espera pares equivocados y puede dar falsas colisiones. El modo autónomo lo mide "
                      "y lo escribe (AUTONOMO_FR5_CARGA_DINAMICA); para medirlo bien en varias posturas: "
                      "python calibraciones/identificar_carga.py")
    except Exception:
        pass
    ordenes = []
    if p.get("FR5_CARGA_KG") is not None:
        ordenes.append(("carga", lambda: robot.SetLoadWeight(0, float(p["FR5_CARGA_KG"])),
                        f"{float(p['FR5_CARGA_KG']):.2f} kg"))
    if p.get("FR5_CARGA_CDM_MM") is not None:
        x, y, z = (float(v) for v in p["FR5_CARGA_CDM_MM"])
        ordenes.append(("centro de masas", lambda: robot.SetLoadCoord(x, y, z, 0), f"({x:.0f}, {y:.0f}, {z:.0f}) mm"))
    if p.get("FR5_ANGULO_INSTALACION") is not None:
        ya, za = (float(v) for v in p["FR5_ANGULO_INSTALACION"])
        ordenes.append(("ángulo de instalación", lambda: robot.SetRobotInstallAngle(ya, za),
                        f"inclinación {ya:.1f}°, giro {za:.1f}°"))
    if p.get("FR5_NIVEL_COLISION") is not None:
        niv = [float(v) for v in p["FR5_NIVEL_COLISION"]]
        ordenes.append(("niveles de colisión", lambda: robot.SetAnticollision(0, niv, 0),
                        " ".join(f"{v:.0f}" for v in niv)))
    if p.get("FR5_ESTRATEGIA_COLISION") is not None:
        est = int(p["FR5_ESTRATEGIA_COLISION"])
        ordenes.append(("estrategia de colisión", lambda: robot.SetCollisionStrategy(est), str(est)))
    if p.get("FR5_TCP_MM") is not None:
        # TCP en la palma. No cambia nada de lo que hace este programa (manda ServoJ en
        # joints, con su propia cinemática); sirve para la WebApp, la detección de colisiones y
        # los movimientos cartesianos de la controladora. Tipo 0 = herramienta, instalada en el
        # extremo del robot (0), carga nº 0 (la misma de SetLoadWeight).
        tcp = [float(v) for v in p["FR5_TCP_MM"]]
        hid = int(p.get("FR5_HERRAMIENTA_ID", 1))
        ordenes.append(("herramienta (TCP)", lambda: robot.SetToolCoord(hid, tcp, 0, 0, 0, 0),
                        f"nº {hid}: ({tcp[0]:.1f}, {tcp[1]:.1f}, {tcp[2]:.1f}) mm, "
                        f"({tcp[3]:.1f}, {tcp[4]:.1f}, {tcp[5]:.1f})°"))
    for nombre, f, txt in ordenes:
        if p["FR5_SIMULACRO"]:
            print(f"  fr5_servo [SIMULACRO]: pondría {nombre} = {txt}")
            continue
        try:
            rc = _ret(f())
        except Exception as e:
            rc = f"excepción: {e}"
        print(f"  fr5_servo: {nombre} = {txt} → " + ("✓" if rc == 0 else f"⚠ código {rc}"))
    if p.get("FR5_TCP_MM") is not None:
        try:                                    # comprobar qué TCP tiene activo la controladora
            r = robot.GetTCPOffset(0)
            if _ret(r) == 0 and r[1] is not None:
                leido["tcp"] = [float(v) for v in r[1]]
                print("  fr5_servo: TCP activo en la controladora: ("
                      + ", ".join(f"{float(v):.1f}" for v in r[1]) + ") mm/°")
        except Exception:
            pass
    if leido and not p["FR5_SIMULACRO"]:
        ruta = _guardar_controladora(leido)
        if ruta:
            print(f"  fr5_servo: lo que tiene la controladora → {os.path.relpath(ruta)}")


def limites_envio_deg(p, lim_blandos=None):
    """(mín, máx) en grados de la controladora de lo que fr5_servo llega a ENVIAR: los topes del
    FR5 con FR5_MARGEN_LIMITES_DEG y, si se conocen, los límites blandos de la controladora con
    0,5° de margen. Un objetivo fuera de este rango se RECORTA: el robot no llega a él."""
    m = float(p["FR5_MARGEN_LIMITES_DEG"])
    lim_inf = np.array([a + m for a, _ in LIMITES_FR5_DEG])
    lim_sup = np.array([b - m for _, b in LIMITES_FR5_DEG])
    if lim_blandos is not None:            # nunca pedir nada que la controladora rechace
        lim_blandos = np.asarray(lim_blandos, dtype=float).reshape(6, 2)
        lim_inf = np.maximum(lim_inf, lim_blandos[:, 0] + 0.5)
        lim_sup = np.minimum(lim_sup, lim_blandos[:, 1] - 0.5)
    return lim_inf, lim_sup


def en_zona_prohibida(q_deg, zonas):
    """¿La postura (grados de la controladora, joints 1-6) cae en alguna zona prohibida? zonas: como
    FR5_ZONAS_PROHIBIDAS_DEG. Funciona también con un lote (N, 6): devuelve una máscara (N,)."""
    q = np.asarray(q_deg, float)
    lote = q.ndim == 2
    Q = q.reshape(-1, 6)
    fuera = np.zeros(len(Q), bool)
    for zona in zonas or ():
        dentro = np.ones(len(Q), bool)
        for j, a, b in zona:
            dentro &= (Q[:, int(j) - 1] >= float(a)) & (Q[:, int(j) - 1] <= float(b))
        fuera |= dentro
    return fuera if lote else bool(fuera[0])


def limites_autonomo_deg(cfg):
    """Límites de los joints (grados de la controladora) en el modo AUTÓNOMO: AUTONOMO_FR5_LIMITES_DEG o, si no
    los hay, los de la teleoperación (FR5_LIMITES_BLANDOS_DEG). Los usan el planificador y fr5_servo."""
    lim = cfg.get("AUTONOMO_FR5_LIMITES_DEG")
    return cfg.get("FR5_LIMITES_BLANDOS_DEG") if lim is None else [(float(x), float(y)) for x, y in lim]


def limites_envio_rad(p, lim_blandos=None):
    """limites_envio_deg en el convenio del MJCF: (6, 2) en rad (lo que se puede `publicar`
    sabiendo que el robot va a llegar). Inversa de q_FR5[°] = SIGNO · grados(q_MJCF) + OFFSET."""
    lo, hi = limites_envio_deg(p, lim_blandos)
    signo = np.asarray(p["FR5_SIGNO"], dtype=float)
    offset = np.asarray(p["FR5_OFFSET_DEG"], dtype=float)
    a, b = np.radians(lo - offset) * signo, np.radians(hi - offset) * signo
    return np.column_stack([np.minimum(a, b), np.maximum(a, b)])


def paso_limitado(q, v, objetivo, v_max, a_max, dt, a_freno=None):
    """
    Un paso hacia `objetivo` con |v| ≤ v_max y |a| ≤ a_max, frenando a tiempo para no
    pasarse (v ≤ √(2·a·|e|)). Vectorizado por joint. Devuelve (q, v) nuevos.
    a_freno (≥ a_max, None = a_max): si el objetivo se para o se echa atrás de golpe y con a_max ya no da
    para parar en él, se frena con hasta a_freno. Antes, el paso que lo cruzaba se clavaba en el objetivo con v = 0:
    de 60 °/s a 0 en 8 ms (7500 °/s²). Ahora solo se clava si eso cabe en a_freno; si no, se pasa un poco y vuelve.
    """
    a_f = float(a_max) if a_freno is None else max(float(a_freno), float(a_max))
    e = objetivo - q
    # velocidad máx. que aún permite parar en el objetivo (frenada discreta: v·dt + v²/2a ≤ |e|)
    v_frenada = a_max * (np.sqrt(dt * dt + 2.0 * np.abs(e) / a_max) - dt)
    v_des = np.sign(e) * np.minimum(v_max, v_frenada)
    dv = v_des - v
    frenando = dv * v < 0                               # el cambio va contra la velocidad: baja |v|
    v_n = v + np.clip(dv, -np.where(frenando, a_f, a_max) * dt, np.where(frenando, a_f, a_max) * dt)
    # si la frenada llega a darle la vuelta, la parte de después (acelerar hacia el otro lado) va con a_max
    vuelta = frenando & (v_n * v < 0)
    v = np.where(vuelta, np.sign(v_n) * np.minimum(np.abs(v_n), a_max * dt), v_n)
    q_nuevo = q + v * dt
    # si el paso cruzara el objetivo, se queda en él… solo si parar ahí no pasa de a_freno
    cruza = (np.sign(objetivo - q_nuevo) * np.sign(e) < 0) & (np.abs(v) <= a_f * dt + 1e-12)
    q_nuevo = np.where(cruza, objetivo, q_nuevo)
    v = np.where(cruza, 0.0, v)
    return q_nuevo, v


def acel_frenada(p):
    """Aceleración (°/s²) con la que se frena en lo imprevisto (sin objetivos nuevos, objetivo que se para de
    golpe): FR5_ACEL_FRENADA_DEG_S2, o 3 × FR5_ACEL_MAX_DEG_S2 si es None. Nunca menos que FR5_ACEL_MAX_DEG_S2."""
    a = float(p["FR5_ACEL_MAX_DEG_S2"])
    f = p.get("FR5_ACEL_FRENADA_DEG_S2")
    return max(a, 3.0 * a if f is None else float(f))


def punto_parada(q, v, a):
    """Dónde se queda parado (por joint) quien va a velocidad v si frena con aceleración a."""
    return q + v * np.abs(v) / (2.0 * max(float(a), 1e-9))


def _proceso_fr5_servo(p, obj, est, habilitado, salir, listo, reset=None, carga=None):
    """Proceso fr5_servo. Sin FR5_RECONECTAR: una sola sesión (como siempre). Con FR5_RECONECTAR
: si no conecta o se pierde la conexión (FR5 apagado, cable…), se queda en
    RECONECTANDO, mira cada FR5_RECONEXION_S si la controladora contesta y, cuando vuelve, abre
    una sesión NUEVA del SDK. Nunca se arma solo: tras reconectar hay que volver a armar."""
    est[_E_ESTADO] = INICIANDO
    ppid = os.getppid()
    try:
        Robot = _importar_sdk(p["FR5_SDK_RUTA"])
    except ImportError as e:
        print(f"✗ fr5_servo: no encuentro el SDK de FAIRINO ({e}). Copia la carpeta "
              f"fairino/ del fairino-python-sdk o pon su ruta en FR5_SDK_RUTA.")
        est[_E_ESTADO] = ERROR
        listo.set()
        return
    if not p.get("FR5_RECONECTAR"):
        _sesion_fr5(Robot, p, obj, est, habilitado, salir, listo, reset, ppid, carga)
        if est[_E_ESTADO] != ERROR:
            est[_E_ESTADO] = TERMINADO
        return

    periodo = max(0.5, float(p.get("FR5_RECONEXION_S", 2.0)))
    try:
        while not salir.is_set() and os.getppid() == ppid:
            motivo = _sesion_fr5(Robot, p, obj, est, habilitado, salir, listo, reset, ppid, carga)
            if motivo in ("salir", "padre") or salir.is_set():
                break
            # sin conexión: nada de comandos ni de pose vieja hasta que el FR5 vuelva
            habilitado.value = 0
            est[_E_TREAL] = 0.0
            est[_E_ESTADO] = RECONECTANDO
            listo.set()
            print(f"🔌 fr5_servo: sin conexión con el FR5 ({p['FR5_IP']}) → reintento cada "
                  f"{periodo:g} s; cuando vuelva, se reconecta solo (y hay que volver a armar)")
            px = _proxy_directo(p["FR5_IP"], 1.0)
            while not salir.wait(periodo) and os.getppid() == ppid:
                if _controladora_contesta(px):
                    print("🔌 fr5_servo: la controladora vuelve a contestar → reconectando…")
                    break
    except KeyboardInterrupt:
        pass
    finally:
        listo.set()
        est[_E_ESTADO] = TERMINADO


def _sesion_fr5(Robot, p, obj, est, habilitado, salir, listo, reset, ppid, carga=None):
    """Una conexión con el FR5, de principio a fin. Devuelve por qué terminó:
    "salir" (lo pidió el programa), "padre" (el programa murió), "sin_conexion" (no conectó)
    o "perdida" (la controladora dejó de contestar)."""
    reconectar = bool(p.get("FR5_RECONECTAR"))
    robot = None
    motivo = "salir"
    parar_latido = threading.Event()
    try:
        # ── Conexión ──────────────────────────────────────────────────────────
        if reconectar:
            # El SDK trae su propia reconexión (30 intentos de 1 s, y mientras dura TODAS sus
            # llamadas se quedan esperando): se apaga, la reconexión la lleva fr5_servo.
            try:
                Robot.RPC._reconnect_enable = False
            except Exception:
                pass
        _suscribir_estado(Robot, p["FR5_IP"])          # niveles de colisión en el paquete de estado
        try:
            robot = Robot.RPC(p["FR5_IP"])
            if reconectar:
                if hasattr(robot, "SetReConnectParam"):
                    robot.SetReConnectParam(False, 1, 1000)
                _renovar_xmlrpc(robot, p["FR5_IP"], p)   # llamadas XML-RPC con tiempo máximo
            r = robot.GetActualJointPosDegree(0)
            err, q_real = (r[0], list(r[1])) if isinstance(r, (tuple, list)) else (r, None)
        except Exception as e:
            err, q_real = f"excepción: {e}", None
        if err != 0 or q_real is None or len(q_real) < 6:
            print(f"✗ fr5_servo: sin conexión con el FR5 en {p['FR5_IP']} "
                  f"(GetActualJointPosDegree → {err}). ¿Cable, IP del PC en 192.168.58.x, "
                  f"robot encendido?")
            est[_E_ESTADO] = RECONECTANDO if reconectar else ERROR
            return "sin_conexion"
        vivo = [time.monotonic()]            # última respuesta de la controladora (latido)
        if reconectar:
            habilitado.value = 0             # tras (re)conectar, NUNCA se arranca enviando
            _hilo_latido(p["FR5_IP"], vivo, parar_latido)
        est[_E_QCMD:_E_QCMD + 6] = q_real[:6]
        est[_E_QREAL:_E_QREAL + 6] = q_real[:6]
        est[_E_TREAL] = time.monotonic()
        est[_E_ESTADO] = ESPERA
        print(f"✓ fr5_servo: FR5 conectado, pose real (°) = "
              f"[{', '.join(f'{v:.1f}' for v in q_real[:6])}]")
        lim_blandos = _limites_blandos(robot, p, q_real)
        _configurar_colisiones(robot, p)
        _leer_carga_ctrl(robot, est)                # carga que usa el modelo de la controladora
        listo.set()
        if not p.get("_prioridad_hecha"):           # (una vez por proceso, no por reconexión)
            _prioridad_tiempo_real(p)
            p["_prioridad_hecha"] = True

        # ── Constantes ────────────────────────────────────────────────────────
        dt = float(p["FR5_PERIODO_S"])
        signo = np.asarray(p["FR5_SIGNO"], float)
        offset = np.asarray(p["FR5_OFFSET_DEG"], float)
        lim_inf, lim_sup = limites_envio_deg(p, lim_blandos)
        a_freno = acel_frenada(p)
        servoj = _LlamadaServoJ(robot, p)

        q_cmd = np.asarray(q_real[:6], float)
        v_cmd = np.zeros(6)
        enviando, acercando, cmd_id, errores_seg = False, False, 0, 0
        zonas, avisado_zona = p.get("FR5_ZONAS_PROHIBIDAS_DEG"), False
        n_ciclos = n_retrasos = 0
        per_med = sj_med = 0.0
        per_max = sj_max = 0.0
        t_ult = None
        t_dead = time.perf_counter() + dt
        t_ult_lectura = 0.0
        leer_real = _LectorPoseReal(robot)
        t_ult_codigos = 0.0
        sucio = False            # alguna llamada al SDK se quedó colgada → reconectar al reiniciar
        limpio = 0               # lecturas seguidas sin error estando en ERROR (borrado desde fuera)

        def _publicar_real(ahora_):
            q_ = leer_real(ahora_)
            if q_ is not None:
                est[_E_QREAL:_E_QREAL + 6] = q_
                if leer_real.par is not None and len(leer_real.par) == 6:
                    est[_E_TOR:_E_TOR + 6] = leer_real.par
                est[_E_HAB] = leer_real.hab
                if leer_real.par_tgt is not None and len(leer_real.par_tgt) == 6:
                    est[_E_TOR_TGT:_E_TOR_TGT + 6] = leer_real.par_tgt
                est[_E_TREAL] = time.monotonic()

        # ── Bucle a 8 ms ──────────────────────────────────────────────────────
        while not salir.is_set():
            if os.getppid() != ppid:                     # el programa principal murió
                print("⚠ fr5_servo: el proceso principal ha desaparecido → paro")
                motivo = "padre"
                break
            # ¿sigue ahí la controladora? (latido) / ¿se cayó la conexión de estado?
            if reconectar:
                _sin_resp = time.monotonic() - vivo[0]
                if _sin_resp > float(p.get("FR5_PERDIDA_S", 2.0)) or _cnde_caido(robot):
                    print("✗ fr5_servo: conexión con el FR5 PERDIDA ("
                          + (f"{_sin_resp:.1f} s sin respuesta" if _sin_resp > float(p.get("FR5_PERDIDA_S", 2.0))
                             else "se cayó la conexión de estado del SDK")
                          + ")" + (" → dejo de enviar" if enviando else "") + "; reconectaré solo")
                    enviando = False
                    habilitado.value = 0
                    est[_E_TREAL] = 0.0              # la última pose ya no es la real
                    est[_E_ESTADO] = RECONECTANDO
                    motivo = "perdida"
                    break
            ahora = time.perf_counter()

            # códigos de fallo / colisión (paquete de estado, sin RPC) cada 0,1 s
            if ahora - t_ult_codigos >= 0.1:
                t_ult_codigos = ahora
                c_ = _leer_codigos(robot)
                if c_ is not None:
                    est[_E_MAIN], est[_E_SUB], est[_E_COLIS], est[_E_RSTATE] = c_
                    # si el error se borra desde fuera (Clear en la WebApp), volver a «en espera»
                    if est[_E_ESTADO] == ERROR and not enviando and c_[0] == 0 and not c_[2]:
                        limpio += 1
                        if limpio >= 5:                  # 0,5 s seguidos sin error
                            est[_E_ESTADO] = ESPERA
                            limpio = 0
                            print("🔄 fr5_servo: la controladora ya no marca error → en espera; vuelve a armar")
                    else:
                        limpio = 0
                    if enviando and p.get("FR5_PARAR_SI_COLISION", True) and (c_[2] or c_[0]):
                        print(f"✗ fr5_servo: la controladora marca "
                              f"{'COLISIÓN' if c_[2] else 'FALLO'} (código {c_[0]}/{c_[1]}) → dejo de "
                              "enviar. [X] / RESET para borrar el error y volver a armar")
                        # aquí NO se llama a ServoMoveEnd: tras una colisión la controladora
                        # no contesta y el SDK se queda esperando para siempre. La controladora ya ha
                        # parado el brazo; el ServoMoveEnd se manda al borrar el error.
                        enviando = False
                        habilitado.value = 0
                        est[_E_ESTADO] = ERROR
                        sucio = True                     # → ServoMoveEnd directo antes de volver a armar

            # recuperación rápida a petición del programa ([X], botón de la web, calibración).
            # Clear → disable → enable (lo mismo que en la WebApp) por XML-RPC DIRECTO con
            # tiempo máximo, para que nada se pueda quedar colgado. No mueve el robot.
            if reset is not None and reset.value:
                reset.value = 0
                habilitado.value = 0
                enviando = False
                px = _proxy_directo(p["FR5_IP"], timeout=3.0)
                rc = _directo(px, "ResetAllError")
                time.sleep(0.3)
                pasos = []
                if p.get("FR5_RESET_REHABILITAR", True):
                    for nombre_, estado_ in (("disable", 0), ("enable", 1)):
                        r_ = _directo(px, "RobotEnable", estado_)
                        pasos.append(f"{nombre_} → {'✓' if r_ == 0 else r_}")
                        time.sleep(0.5)
                r_end = _directo(px, "ServoMoveEnd")     # cerrar el modo servo que dejó la colisión
                pasos.append(f"ServoMoveEnd → {'✓' if r_end == 0 else r_end}")
                _renovar_xmlrpc(robot, p["FR5_IP"], p)    # por si la conexión del SDK quedó colgada
                servoj = _LlamadaServoJ(robot, p)
                sucio = False
                print("🔄 fr5_servo: ResetAllError → " + ("✓" if rc == 0 else str(rc)) + " · " + " · ".join(pasos))
                time.sleep(0.3)
                c_ = _leer_codigos(robot)
                if c_ is not None:
                    est[_E_MAIN], est[_E_SUB], est[_E_COLIS], est[_E_RSTATE] = c_
                errores_seg = 0
                if rc == 0 and (c_ is None or (c_[0] == 0 and not c_[2])):
                    est[_E_ESTADO] = ESPERA
                    print("🔄 fr5_servo: errores borrados → en espera; vuelve a armar")
                else:
                    print(f"⚠ fr5_servo: ResetAllError → {rc}; código {c_[:2] if c_ else '?'}. Si sigue, "
                          "bórralo en la WebApp (Clear → Disable → Enable): el programa lo notará solo")
                    est[_E_ESTADO] = ERROR if (c_ and (c_[0] or c_[2])) else ESPERA
                t_dead, t_ult = time.perf_counter() + dt, None
                continue

            if not habilitado.value:
                if enviando:
                    if not p["FR5_SIMULACRO"] and _rpc(robot.ServoMoveEnd, timeout=1.0) == _TIMEOUT:
                        sucio = True
                        print("  fr5_servo: la controladora no contesta a ServoMoveEnd")
                    enviando = False
                    print("⏸  fr5_servo: ServoMoveEnd (en espera)")
                if est[_E_ESTADO] != ERROR:
                    est[_E_ESTADO] = ESPERA
                if carga is not None and int(carga[0]) > int(est[_E_CARGA_HECHA]):
                    _aplicar_carga(robot, p, carga, est)    # carga de la brida pedida por la tarea (brazo parado)
                if ahora - t_ult_lectura >= PERIODO_LECTURA_S:   # pose real (sincroniza MuJoCo)
                    t_ult_lectura = ahora
                    _publicar_real(ahora)
                    est[_E_QCMD:_E_QCMD + 6] = est[_E_QREAL:_E_QREAL + 6]
                time.sleep(dt)
                t_dead, t_ult = time.perf_counter() + dt, None
                continue

            if not enviando:                              # ── arranque del streaming ──
                if sucio:                                # p. ej. el error se borró en la WebApp
                    _directo(_proxy_directo(p["FR5_IP"], 2.0), "ServoMoveEnd")
                    _renovar_xmlrpc(robot, p["FR5_IP"], p)
                    servoj, sucio = _LlamadaServoJ(robot, p), False
                    print("🔌 fr5_servo: conexión XML-RPC renovada")
                r = _rpc(robot.GetActualJointPosDegree, 0, timeout=2.0)
                if r == _TIMEOUT or isinstance(r, str) or _ret(r) != 0:
                    print(f"✗ fr5_servo: no puedo leer la pose real ({r if isinstance(r, str) else _ret(r)}); no envío")
                    sucio = sucio or r == _TIMEOUT
                    habilitado.value = 0
                    est[_E_ESTADO] = ERROR
                    continue
                q_cmd = np.asarray(list(r[1])[:6], float)
                v_cmd[:] = 0.0
                cmd_id += 1
                if not p["FR5_SIMULACRO"]:
                    ret = _ret(_rpc(robot.ServoMoveStart, timeout=2.0))
                    if ret == _TIMEOUT:
                        sucio = True
                    if ret != 0:
                        print(f"✗ fr5_servo: ServoMoveStart → {ret} (¿modo automático y "
                              f"robot habilitado?)")
                        habilitado.value = 0
                        est[_E_ESTADO] = ERROR
                        continue
                enviando, acercando, errores_seg = True, True, 0
                print("▶  fr5_servo: ServoMoveStart — enviando ServoJ cada "
                      f"{dt * 1000:.0f} ms" + (" (SIMULACRO)" if p["FR5_SIMULACRO"] else ""))

            # 1) objetivo (o mantener si el principal no publica)
            with obj.get_lock():
                q_obj_rad = np.array(obj[0:6])
                t_pub, seq = obj[6], obj[7]
            fresco = seq > 0 and (time.monotonic() - t_pub) <= p["FR5_WATCHDOG_S"]
            if fresco:
                q_obj = np.clip(signo * np.degrees(q_obj_rad) + offset, lim_inf, lim_sup)
            else:
                # sin objetivos nuevos: se para y mantiene la pose. FRENANDO con a_freno: antes v = 0 de
                # golpe (a 60 °/s, 7500 °/s² en un ciclo); parado, el punto de parada es la propia pose
                q_obj = np.clip(punto_parada(q_cmd, v_cmd, a_freno), lim_inf, lim_sup)

            # 2) acercamiento lento si el simulador está lejos del robot real
            desfase = float(np.max(np.abs(q_obj - q_cmd)))
            if acercando and fresco and desfase <= p["FR5_DESFASE_MAX_DEG"]:
                acercando = False
                print("✓ fr5_servo: sincronizado con el simulador → velocidad normal")
            v_max = p["FR5_VEL_APROX_DEG_S"] if acercando else p["FR5_VEL_MAX_DEG_S"]
            q_antes = q_cmd.copy()
            q_cmd, v_cmd = paso_limitado(q_cmd, v_cmd, q_obj, float(v_max),
                                         float(p["FR5_ACEL_MAX_DEG_S2"]), dt, a_freno)
            q_cmd = np.clip(q_cmd, lim_inf, lim_sup)
            if zonas and en_zona_prohibida(q_cmd, zonas) and not en_zona_prohibida(q_antes, zonas):
                # NUNCA entrar (la mano da con el giro del J4 y se rompe una pieza): se queda donde estaba, parado.
                # (Si ya estuviera dentro, p. ej. al arrancar, se le deja moverse para que pueda salir)
                q_cmd, v_cmd = q_antes, np.zeros(6)
                if not avisado_zona:
                    print(f"⛔ fr5_servo: la postura pedida entra en una zona prohibida (J5/J6 = {q_obj[4]:.0f}°/"
                          f"{q_obj[5]:.0f}°, FR5_ZONAS_PROHIBIDAS_DEG): el brazo se queda donde está")
                    avisado_zona = True
            else:
                avisado_zona = False

            # 3) ServoJ
            t_sj = time.perf_counter()
            if p["FR5_SIMULACRO"]:
                ret = 0
            else:
                try:
                    ret = _ret(servoj(q_cmd, cmd_id))
                except Exception as e:
                    ret = f"excepción: {e}"
            d_sj = time.perf_counter() - t_sj
            if ret != 0:
                errores_seg += 1
                est[_E_ERR] += 1
                if errores_seg >= p["FR5_ERRORES_MAX"]:
                    print(f"✗ fr5_servo: {errores_seg} ServoJ fallidos seguidos (último: {ret})"
                          " → dejo de enviar")
                    enviando = False
                    habilitado.value = 0
                    est[_E_ESTADO] = ERROR
                    if _rpc(robot.ServoMoveEnd, timeout=1.0) == _TIMEOUT:
                        sucio = True
                    continue
            else:
                errores_seg = 0

            # 4) estadísticas para el principal
            n_ciclos += 1
            if t_ult is not None:
                per = ahora - t_ult
                per_med += 0.02 * (per - per_med) if per_med else per
                per_max = max(per_max * 0.999, per)
            t_ult = ahora
            sj_med += 0.02 * (d_sj - sj_med) if sj_med else d_sj
            sj_max = max(sj_max * 0.999, d_sj)
            est[_E_CICLOS], est[_E_RETRASOS] = n_ciclos, n_retrasos
            est[_E_PER_MED], est[_E_PER_MAX] = per_med * 1e3, per_max * 1e3
            est[_E_SJ_MED], est[_E_SJ_MAX] = sj_med * 1e3, sj_max * 1e3
            est[_E_QCMD:_E_QCMD + 6] = list(q_cmd)
            est[_E_ESTADO] = ACERCANDO if acercando else ENVIANDO
            if ahora - t_ult_lectura >= PERIODO_LECTURA_S:          # pose real
                t_ult_lectura = ahora
                _publicar_real(ahora)

            # 5) esperar al siguiente tick (plazos absolutos: el error no se acumula)
            t_dead += dt
            resto = t_dead - time.perf_counter()
            if resto < 0:                                 # nos hemos pasado del plazo
                n_retrasos += 1
                if resto < -dt:                           # más de un ciclo: se resincroniza
                    t_dead = time.perf_counter() + dt
                continue
            if resto > 0.0015:
                time.sleep(resto - 0.001)
            while time.perf_counter() < t_dead:           # último ms en espera activa
                pass

        if enviando and not p["FR5_SIMULACRO"]:
            _rpc(robot.ServoMoveEnd, timeout=1.0)
            print("⏹  fr5_servo: ServoMoveEnd")
    except KeyboardInterrupt:
        motivo = "salir"
    finally:
        parar_latido.set()
        listo.set()
        if robot is not None:
            if motivo != "perdida":                  # (perdida: no hay nadie que conteste)
                try:
                    if est[_E_ESTADO] in (ACERCANDO, ENVIANDO) and not p["FR5_SIMULACRO"]:
                        _rpc(robot.ServoMoveEnd, timeout=1.0)
                except Exception:
                    pass
            try:
                _rpc(robot.CloseRPC, timeout=1.0)   # (si se cuelga, el hilo se abandona)
            except Exception:
                pass
    return motivo


# ══════════════════════════════════════════════════════════════════════════════
# PRUEBA AISLADA:  python -m skill_shield.hardware.fr5_servo [--real] [--oscilar GRADOS]
# ══════════════════════════════════════════════════════════════════════════════

def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Prueba del proceso fr5_servo (ServoJ cada 8 ms)")
    ap.add_argument("--ip", default=None)
    ap.add_argument("--real", action="store_true", help="manda ServoJ de verdad (sin esto: simulacro)")
    ap.add_argument("--segundos", type=float, default=5.0)
    ap.add_argument("--oscilar", type=float, default=0.0,
                    help="amplitud (°) de una oscilación lenta de joint6 alrededor de la pose actual")
    a = ap.parse_args()

    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        import config as cfg
        par = {k: getattr(cfg, k) for k in PARAMETROS_POR_DEFECTO if hasattr(cfg, k)}
    except Exception:
        par = {}
    if a.ip:
        par["FR5_IP"] = a.ip
    par["FR5_SIMULACRO"] = not a.real

    fr5 = FR5Servo(**par)
    if not fr5.iniciar():
        sys.exit(1)
    # pose real (°) → convenio del MJCF (rad): inversa de signo·deg(q) + offset
    q0 = fr5.q_real_rad(max_edad_s=5.0)
    fr5.publicar(q0)
    fr5.habilitar(True)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.segundos:
            q = q0.copy()
            if a.oscilar:
                q[5] += math.radians(a.oscilar) * math.sin(2 * math.pi * 0.2 * (time.monotonic() - t0))
            fr5.publicar(q)
            time.sleep(0.01)
            e = fr5.estado()
            if e["estado"] == ERROR:
                break
    finally:
        e = fr5.estado()
        fr5.habilitar(False)
        time.sleep(0.05)
        fr5.parar()
    print(f"ciclos={e['ciclos']}  periodo medio={e['periodo_medio_ms']:.2f} ms "
          f"(máx {e['periodo_max_ms']:.2f})  ServoJ medio={e['servoj_medio_ms']:.2f} ms "
          f"(máx {e['servoj_max_ms']:.2f})  retrasos={e['retrasos']}  "
          f"errores ServoJ={e['errores_servoj']}")


if __name__ == "__main__":
    _main()
