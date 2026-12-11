"""

Tarea de la herramienta (paso 10, 1ª versión): COGER → USAR → DEJAR → VOLVER, con el
FR5 y la OrcaHand reales y SIEMPRE con el pedal de la web (hombre muerto).

Todavía no hay herramienta de verdad, solo los marcadores ArUco del catálogo, así que el robot
«finge»:
  · COGER: pone la palma delante del marcador de la herramienta, mirándolo, a
    AUTONOMO_TAREA_DIST_AGARRE; cierra la mano (postura AUTONOMO_TAREA_MANO_AGARRE) y se retira.
  · USAR: un destornillador virtual sale del puño por el lado del índice (AUTONOMO_TAREA_PUNTA y
    AUTONOMO_TAREA_EJE, marco de mano_mount). La punta se lleva delante del marcador del punto de
    uso, apuntando hacia él, y AUTONOMO_TAREA_USO_VECES veces: acerca → gira la mano alrededor de
    la varilla → aleja → deshace el giro (como una persona atornillando). Al girar, la punta no
    se mueve.
  · DEJAR: palma delante del marcador del punto de dejada, abre la mano y se retira.
  · VOLVER: a la postura en la que estaba al planificar.

EJECUCIÓN (Ejecutor + Tarea.paso, llamado desde el bucle de modo.py): cada tramo con perfil
trapezoidal a AUTONOMO_TAREA_VEL_DEG_S (el joint más rápido). Solo avanza con el pedal pisado
y el FR5 enviando; al soltarlo, fr5_servo hace ServoMoveEnd y la tarea espera donde está. Se
aborta si la controladora da error o si el robot real se separa más de
AUTONOMO_TAREA_DESVIO_MAX_DEG de lo mandado. La mano (ManoActiva) se conecta con par la primera
vez que se pisa el pedal tras «Ejecutar» y, desde entonces, se reconecta sola si se cae; si se cae
con una tarea en marcha, la tarea se aborta (el brazo se para).

SOLO EN EL GEMELO: en simulacro, o si el FR5 no da su pose (apagado, sin conexión o
AUTONOMO_CON_FR5 = False), se planifica desde la pose del gemelo y la tarea se hace solo en el
gemelo: el FR5 real nunca se arma. Si el FR5 aparece después, ese plan sigue siendo del gemelo.

"""
import math
import os
import threading
import time
from collections import deque

import numpy as np

# Ejecutor (tiempos de cada tramo, cierre con los táctiles) y ManoActiva: en ejecucion.py.
# Se importan aquí también para que el código de fuera (agarre_asistido, calibración, pruebas) siga igual.
from skill_shield.autonomo.ejecucion import (DEDOS_CTRL, Ejecutor, ManoActiva, _minjerk, _trapecio,  # noqa: F401
                                             tiempos_crucero)

from skill_shield.autonomo.catalogo_agarre import datos_clase, punto_en_el_mango
from skill_shield.autonomo.planificador_base import (
    ErrorPlan, Fase, MANO_ABIERTA, MANO_AGARRE, MANO_PELOTA_ABIERTA, MANO_PELOTA_APRETAR, MANO_PELOTA_CERRADA,
    MANO_PREAGARRE, Plan, _acepta, _g, _postura_cfg, zona_excluida
)
# El planificador estaba en este archivo: lo que usan de aquí otros módulos y las pruebas (TA.Planificador,
# TA.MANO_PINZA_ABIERTA…) se sigue pudiendo importar desde tarea.
from skill_shield.autonomo.planificador import Planificador  # noqa: F401
from skill_shield.autonomo.planificador_base import (  # noqa: F401
    EJE, MANO_PINZA_ABIERTA, MANO_PINZA_CERRADA, NOMBRES, PESOS_IK, PUNTA, RADIO_PUNTO_MANO, PlanificadorBase,
)

# ══════════════════════════════════════════════════════════════════════════════
# LA TAREA (estados, órdenes de la web y FR5)
# ══════════════════════════════════════════════════════════════════════════════

ESTADOS = ("libre", "planificando", "lista", "ejecutando", "pausada", "terminada", "error")


def _geo_json(geo):
    """La forma de la herramienta (lo que recibe el planificador) en JSON, para diagnosticos/: banco_planes la vuelve
    a usar igual (las claves numéricas de las posturas del catálogo salen como texto; banco_planes las devuelve)."""
    def j(v):
        if isinstance(v, dict):
            return {str(k): j(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [j(x) for x in v]
        return v.item() if isinstance(v, np.generic) else v
    out = {k: j(geo.get(k)) for k in ("caja", "T_caja", "radio", "eje_mango", "clase", "agarre")}
    out.update(punta=bool(geo.get("punta")), de_pie=bool(geo.get("de_pie")))
    return out


class Tarea:
    """La lleva modo.py: orden(mando) con cada mando de la web y paso(...) en cada vuelta."""

    def __init__(self, cfg, raiz, fr5, simulacro, monitor_mano=None, fabrica_planificador=None,
                 fabrica_mano=None, tactil=None, carga=None):
        self.cfg = dict(cfg)
        self.raiz = raiz
        self.fr5 = fr5
        # carga de la brida MEDIDA por el FR5 (EstimadorCarga de modo.py, o None): se escribe en la controladora la
        # mano al empezar, mano + herramienta al cogerla y otra vez la mano al soltarla (nada de pesos a mano)
        self.carga = carga
        self.carga_dinamica = bool(_g(self.cfg, "AUTONOMO_FR5_CARGA_DINAMICA", True))
        self.carga_tol_kg = float(_g(self.cfg, "AUTONOMO_FR5_CARGA_TOL_KG", 0.05))
        self.carga_tol_mm = float(_g(self.cfg, "AUTONOMO_FR5_CARGA_TOL_MM", 10.0))
        self.carga_kg_lim = tuple(float(v) for v in _g(self.cfg, "AUTONOMO_FR5_CARGA_LIMITES_KG", (0.3, 5.0)))
        self.carga_cdm_max_m = float(_g(self.cfg, "AUTONOMO_FR5_CARGA_CDM_MAX_M", 0.30))
        self.carga_espera_s = float(_g(self.cfg, "AUTONOMO_FR5_CARGA_ESPERA_S", 3.0))
        self._carga_pendiente, self._carga_al_empezar, self._t_carga_empezar = None, False, None
        self._carga_base_kg, self._carga_sin_herr = None, None
        # ¿la tiene? (herramientas): táctiles, carga del FR5 y cámara
        self.agarre_carga_min_kg = float(_g(self.cfg, "AUTONOMO_TAREA_AGARRE_CARGA_MIN_KG", 0.10))
        self.herr_tactil_dedos = int(_g(self.cfg, "AUTONOMO_TAREA_HERR_TACTIL_DEDOS", 2))
        r_p = str(_g(self.cfg, "AUTONOMO_TAREA_PESOS_HERRAMIENTAS", "calibraciones/datos/pesos_herramientas.json"))
        self.ruta_pesos = r_p if os.path.isabs(r_p) else os.path.join(raiz or ".", r_p)
        # servos de la mano con una herramienta cogida: a esta temperatura (o con un error de hardware) se deja donde
        # la cogió y se suelta
        self.servo_temp_max = float(_g(self.cfg, "AUTONOMO_TAREA_SERVO_TEMP_MAX_C", 60.0))
        self._t_servos, self._soltando = 0.0, False
        # caja negra de los intentos fallidos (con las cámaras: ver caja_negra.py)
        self.caja_negra = None
        if bool(_g(self.cfg, "AUTONOMO_CAJA_NEGRA", True)) and os.environ.get("SKILL_SHIELD_REGISTRO_INTENTOS") != "0":
            from skill_shield.autonomo.caja_negra import CajaNegraRobot
            self.caja_negra = CajaNegraRobot(raiz, float(_g(self.cfg, "AUTONOMO_CAJA_NEGRA_S", 10.0)),
                                             max_carpetas=int(_g(self.cfg, "AUTONOMO_CAJA_NEGRA_MAX", 20)))
        self.simulacro = bool(simulacro)
        self.monitor = monitor_mano
        self.mover_mano = bool(_g(self.cfg, "AUTONOMO_TAREA_MOVER_MANO", True))
        self.posturas = dict(
            abierta=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_ABIERTA", MANO_ABIERTA),
            agarre=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_AGARRE", MANO_AGARRE),
            pelota_abierta=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_PELOTA_ABIERTA", MANO_PELOTA_ABIERTA),
            pelota_cerrada=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_PELOTA_CERRADA", MANO_PELOTA_CERRADA),
            pelota_apretar=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_PELOTA_APRETAR", MANO_PELOTA_APRETAR),
            preagarre=_postura_cfg(self.cfg, "AUTONOMO_TAREA_MANO_PREAGARRE", MANO_PREAGARRE))
        self.tactil = tactil                    # función → estado_tactil() (dedos con su fuerza), o None
        self.tactil_n = float(_g(self.cfg, "AUTONOMO_TAREA_PELOTA_TACTIL_N", 0.3))
        self.tactil_dedos = int(_g(self.cfg, "AUTONOMO_TAREA_PELOTA_TACTIL_DEDOS", 2))
        self._comprobada = None
        self.vel = math.radians(float(_g(self.cfg, "AUTONOMO_TAREA_VEL_DEG_S", 15.0)))
        self.acel = math.radians(float(_g(self.cfg, "AUTONOMO_TAREA_ACEL_DEG_S2", 30.0)))
        # desvío del robot real respecto a lo mandado: en joints y en la PALMA (lo que importa con 2-3
        # cm de margen), comparando con lo mandado en la última ventana (el robot va algo por detrás)
        self.desvio_max = math.radians(float(_g(self.cfg, "AUTONOMO_TAREA_DESVIO_MAX_DEG", 4.0)))
        self.desvio_max_m = float(_g(self.cfg, "AUTONOMO_TAREA_DESVIO_MAX_M", 0.02))
        self.desvio_ventana_s = float(_g(self.cfg, "AUTONOMO_TAREA_DESVIO_VENTANA_S", 0.5))
        self.desvio_tiempo_s = float(_g(self.cfg, "AUTONOMO_TAREA_DESVIO_TIEMPO_S", 0.3))
        self._hist_cmd, self._t_hist = deque(), 0.0
        # reintentos del agarre (no la notan los táctiles, o un dedo toca algo al bajar)
        self.reintentos_max = int(_g(self.cfg, "AUTONOMO_TAREA_REINTENTOS", 2))
        self._reintentos = 0
        self._conservar_inicio = False
        # ¿se ha movido la pelota desde el plan? (al pulsar «Ejecutar») → se vuelve a planificar sola
        self.movida_max = float(_g(self.cfg, "AUTONOMO_TAREA_MOVIDA_REPLANIFICAR_M", 0.02))
        self._c_plan_medida, self._pelota_id_plan = None, None
        # ¿se ha caído la pelota al llevarla? (táctiles) → se vuelve a planificar para cogerla donde esté
        self.caida_n = float(_g(self.cfg, "AUTONOMO_TAREA_CAIDA_N", 0.1))
        self.caida_s = float(_g(self.cfg, "AUTONOMO_TAREA_CAIDA_S", 0.4))
        self._agarre_notado, self._t_sin_pelota = False, 0.0
        self._ctx_paso = None
        from skill_shield.autonomo.catalogo_agarre import cargar as _cargar_catalogo
        r_c = _g(self.cfg, "AUTONOMO_HERRAMIENTAS_CATALOGO_AGARRE", None)
        try:
            self.catalogo = _cargar_catalogo(r_c if r_c is None or os.path.isabs(r_c) else os.path.join(raiz or ".", r_c))
        except Exception as e:
            print(f"⚠️  Tarea: no puedo leer el catálogo de agarre ({e}): uso lo de config.")
            self.catalogo = {}
        # escena fija automática: se borra al arrancar (modo.py), se planifica sin ella y, si el plan no
        # sale, se escanea sola y se vuelve a planificar
        self.fija_auto = bool(_g(self.cfg, "AUTONOMO_ESCENA_FIJA_AUTO", True)) and \
            bool(_g(self.cfg, "AUTONOMO_ESCENA_FIJA", True))
        self.fija_escaneo_s = float(_g(self.cfg, "AUTONOMO_ESCENA_FIJA_ESCANEO_S", 10.0))
        self.peticion_escaneo = None                    # dict(id, t, excluir): la lee modo.py y se la pasa a la cámara
        self._escaneo_n, self._escaneo_hecho, self._escaneo_hasta = 0, False, None
        self._escaneo_version, self._escaneo_motivo, self._datos_plan = None, "", None
        self.bajada_tactil_n = float(_g(self.cfg, "AUTONOMO_TAREA_BAJADA_TACTIL_N", 0.5))
        self._fase_vigilada, self._base_bajada = None, None
        self.cierre_tactil = bool(_g(self.cfg, "AUTONOMO_TAREA_CIERRE_TACTIL", True))
        # tramos articulares con TOPP-RA (si está instalado: lo instala ./arrancar_nivel6.sh)
        self.toppra = bool(_g(self.cfg, "AUTONOMO_TAREA_TOPPRA", True))
        self.toppra_tol = math.radians(float(_g(self.cfg, "AUTONOMO_TAREA_TOPPRA_TOL_DEG", 0.5)))
        # el afinado (rehacer la bajada) en un hilo: el bucle de 60 Hz no se queda parado
        self.afinar_en_hilo = bool(_g(self.cfg, "AUTONOMO_TAREA_AFINAR_EN_HILO", True))
        self._hilo_afinar, self._res_afinar = None, None
        # la autocorrección de la calibración, congelada mientras hay una tarea (modo.py la avisa)
        self.congelar_autocalib_cfg = bool(_g(self.cfg, "AUTONOMO_AUTOCALIB_CONGELAR_EN_TAREA", True))
        # corrección fija de dónde se coge la pelota (derecha, lejos, arriba) vista desde la cámara
        self.corr_pelota = np.asarray(_g(self.cfg, "AUTONOMO_TAREA_PELOTA_CORRECCION_M", (0.0, 0.0, 0.0)), float)
        # cámara A: OAK-D fija mirando la mesa de cerca (camara_a.py). Si ve la misma pelota que la cabeza,
        # se planifica y se afina con ella
        self.cam_a = bool(_g(self.cfg, "AUTONOMO_CAM_A", False))
        self.cam_a_plan = bool(_g(self.cfg, "AUTONOMO_CAM_A_PARA_PLANIFICAR", True))
        self.cam_a_afinar = bool(_g(self.cfg, "AUTONOMO_CAM_A_PARA_AFINAR", True))
        self.cam_a_max_dif = float(_g(self.cfg, "AUTONOMO_CAM_A_MAX_DIF_M", 0.06))
        self.cam_a_edad = float(_g(self.cfg, "AUTONOMO_CAM_A_EDAD_MAX_S", 0.5))
        # la pelota se coge solo con la medida de la A (la cabeza, a ~0,9 m, se equivoca más de lo que aguanta
        # la pinza): sin la A no se planifica, y si al afinar no la ve, se sigue con lo que midió al planificar
        self.cam_a_obligatoria = bool(_g(self.cfg, "AUTONOMO_CAM_A_OBLIGATORIA", False))
        self.corr_pelota_a = np.asarray(_g(self.cfg, "AUTONOMO_CAM_A_PELOTA_CORRECCION_M", (0.0, 0.0, 0.0)), float)
        self._fuente_plan = None                        # "cabeza" o "a": con qué cámara se midió la pelota del plan
        self._pelota_id_a = None
        # las herramientas del YOLO, medidas con la A si la A ve la misma (clase y sitio): está más cerca
        self.cam_a_herr = bool(_g(self.cfg, "AUTONOMO_CAM_A_PARA_HERRAMIENTAS", True))
        # las dos cámaras ven la misma herramienta: sus nubes de puntos juntas para medirla (si no, la de la A)
        self.cam_a_fundir = bool(_g(self.cfg, "AUTONOMO_CAM_A_FUSIONAR_HERRAMIENTAS", True))
        self.cam_a_herr_max_dif = float(_g(self.cfg, "AUTONOMO_CAM_A_HERR_MAX_DIF_M", 0.10))
        # 10-dic: la A va en la MUÑECA (AUTONOMO_CAM_A_MONTAJE = "muneca"). Mide solo con el brazo quieto, así que antes
        # de coger se acerca a MIRAR lo que va a coger (a AUTONOMO_TAREA_MIRAR_MUNECA_DIST_M, quieta
        # AUTONOMO_TAREA_MIRAR_MUNECA_S s) y vuelve a planificar con lo que mide (planificador.plan_mirar_muneca).
        # Lo que mide la A desde ahí (a ~30 cm) manda: la cabeza no lo «corrige» al afinar ni se mezclan sus puntos.
        self.cam_a_muneca = self.cam_a and str(_g(self.cfg, "AUTONOMO_CAM_A_MONTAJE", "muneca")) == "muneca"
        self.mirar_muneca = bool(_g(self.cfg, "AUTONOMO_TAREA_MIRAR_MUNECA", True))
        self.mirar_muneca_dist = float(_g(self.cfg, "AUTONOMO_TAREA_MIRAR_MUNECA_DIST_M", 0.32))
        self.mirar_muneca_s = float(_g(self.cfg, "AUTONOMO_TAREA_MIRAR_MUNECA_S", 1.5))
        self._mirado_muneca = set()                     # objetivos ya mirados de cerca en este intento
        self._aviso_muneca_sin_calibrar = False
        # la pelota de la A tiene que estar apoyada en la mesa que ve la cabeza (a ± esto en altura): si no, la
        # A está descalibrada (el 2-dic la ponía 6,6 cm por debajo de la mesa → «no encuentro cómo llegar»)
        self.cam_a_max_dz = float(_g(self.cfg, "AUTONOMO_CAM_A_MAX_DIF_Z_M", 0.025))
        self._fuente_herr = None                        # "cabeza" o "a": con qué cámara se midió la herramienta
        self.afinado_fuente = None
        self.usar_mapa = bool(_g(self.cfg, "AUTONOMO_TAREA_USAR_MAPA", True))
        self.mirar = bool(_g(self.cfg, "AUTONOMO_TAREA_MIRAR", True))
        self._fabrica_plan = fabrica_planificador
        self._fabrica_mano = fabrica_mano
        self._planificador = None
        # registro de cada intento (diagnosticos/intentos.jsonl; resumen: herramientas_diagnostico/resumen_intentos.py)
        self._intento, self._intento_info = None, {}
        self.estado, self.texto = "libre", "Elige la herramienta y pulsa «Planificar»."
        self.plan, self.ejec = None, None
        self._q_inicio = None
        self._hilo = None
        self._resultado = None
        self._gen = 0
        self._auto = False
        self._orden_vista = None
        self._enviando = False
        self._t_desvio = 0.0
        self.mano_activa = None
        self._hilo_mano = None
        self._mano_usada = False                        # la mano estuvo lista en esta ejecución
        self._gemelo = False                            # el plan actual es solo del gemelo
        self._q_inicio_gemelo = False
        self._pelota_id = None
        self.afinado_cm = None
        self.afinar_min = float(_g(self.cfg, "AUTONOMO_TAREA_AFINAR_MIN_M", 0.005))
        self.afinar_max = float(_g(self.cfg, "AUTONOMO_TAREA_AFINAR_MAX_M", 0.10))
        self.afinar_tapada_max = float(_g(self.cfg, "AUTONOMO_TAREA_AFINAR_TAPADA_MAX", 0.25))
        self.afinado_tapada = None                     # parte de la pelota tapada por el brazo al afinar
        self._T_cam_plan = None                         # cámara→mundo al planificar (ver _recolocar)
        self._T_cam_pelota = None                       # la de la cámara que midió la pelota (cabeza o A)
        self.afinado_recolocado_cm = None
        # el planificador (mallas de la mano, pinza, cuRobo en la GPU) se prepara al arrancar, en otro
        # hilo: así el primer «Planificar» no paga esos segundos
        self._lock_pl = threading.Lock()
        self._precalentando = False                     # para decirlo si se planifica mientras tanto
        if fabrica_planificador is None and _g(self.cfg, "AUTONOMO_TAREA_PRECALENTAR", True):
            self._precalentando = True
            threading.Thread(target=self._precalentar, daemon=True, name="Tarea-precalentar").start()

    def _precalentar(self):
        try:
            t0 = time.monotonic()
            with self._lock_pl:
                if self._planificador is None:
                    self._planificador = self._crear_planificador()
                pl = self._planificador
                for d in (0.065, 0.07):
                    pl.pinza(d)
                for k in ("pelota_abierta", "pelota_cerrada"):
                    pl._nube_postura(k)
                if pl._choque_lote():
                    pl.choque._rejillas()                # mapas de distancias de los eslabones (~1 s)
            gpu = [t for t, si in (("cuRobo", getattr(pl, "curobo", None) is not None),
                                   ("comprobaciones", getattr(pl, "_lote_torch", None) is not None)) if si]
            print(f"🔥 Tarea: planificador listo en {time.monotonic() - t0:.1f} s"
                  + (f" ({' y '.join(gpu)} en la GPU)" if gpu else " (todo en la CPU)"))
        except Exception as e:
            print(f"⚠️  Tarea: no se pudo preparar el planificador por adelantado ({e}): se hará al planificar.")
        finally:
            self._precalentando = False

    # ── órdenes de la web ──
    def orden(self, mando, contexto):
        """mando: el JSON de la web. contexto: dict(q_real, herramientas, objetivo_id, mapa) o una
        función que lo devuelve (solo se llama si hay una orden nueva)."""
        t = (mando or {}).get("tarea") or {}
        oid = t.get("id")
        if oid is None or oid == self._orden_vista:
            return
        self._orden_vista = oid
        contexto = contexto() if callable(contexto) else contexto
        a = t.get("accion")
        if a == "planificar":
            self._pedir_plan(contexto, volver=False)              # (un «Planificar» nuevo: sin reintentos)
        elif a == "ejecutar":
            self._ejecutar(contexto.get("q_real"), contexto)      # (con un plan del gemelo no hace falta)
        elif a == "cancelar":
            self._cancelar("Cancelada: el robot se queda donde está.")
        elif a == "volver":
            self._pedir_plan(contexto, volver=True)
        elif a == "probar_agarre":                               # coger, levantar 10 cm y dejarla (sin marcadores)
            self._pedir_plan(contexto, volver=False, solo_coger=True)

    # ── registro de intentos ──
    def _ruta_registro(self):
        import os
        if os.environ.get("SKILL_SHIELD_REGISTRO_INTENTOS") == "0":          # las pruebas
            return None
        r = str(_g(self.cfg, "AUTONOMO_TAREA_REGISTRO", "diagnosticos/intentos.jsonl") or "")
        return (r if os.path.isabs(r) else os.path.join(self.raiz, r)) if r else None

    def _registrar(self, evento, **campos):
        """Una línea JSON por evento del intento en curso. Nunca para la tarea si falla."""
        if self._intento is None:
            return
        ruta = self._ruta_registro()
        if ruta is None:
            return
        try:
            import json
            import os
            os.makedirs(os.path.dirname(ruta), exist_ok=True)
            fila = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), intento=self._intento, evento=evento,
                        simulacro=bool(self._sim()), **campos)
            if evento == "fin":
                fila.update(self._intento_info)
                fila["reintentos"] = int(self._reintentos)
            with open(ruta, "a", encoding="utf-8") as f:
                f.write(json.dumps(fila, ensure_ascii=False, default=lambda o: np.asarray(o).tolist()) + "\n")
        except Exception as e:
            print(f"⚠️  Tarea: no se pudo apuntar el intento ({e})")
        if evento == "fin":
            self._intento, self._intento_info = None, {}

    def _empezar_intento(self, h):
        if self._intento is not None:                    # el anterior se quedó a medias (otro «Planificar»)
            self._registrar("fin", ok=False, cancelada=True, motivo="otro «Planificar» antes de acabar")
        self._intento = time.strftime("%Y%m%d_%H%M%S") + f"_{id(self) % 1000:03d}"
        T = np.asarray(h["T_mundo"], float)
        info = dict(objetivo=h.get("nombre"), tipo=h.get("tipo"), centro_mundo=np.round(T[:3, 3], 4).tolist(),
                    distancia_camara_m=h.get("distancia_m"), temblor_mm=h.get("temblor_mm"),
                    diametro_m=h.get("diametro_m"), apoyo_z=h.get("apoyo_z"))
        if h.get("T_cam") is not None:                   # dónde está en la imagen (para ver si influye)
            c = np.asarray(h["T_cam"], float)[:3, 3]
            info["centro_camara"] = np.round(c, 4).tolist()
        self._intento_info = info

    def _registrar_plan(self, r, x, seg, n_vox):
        pl = self._planificador
        campos = dict(ok=r == "ok", segundos=round(float(seg), 2), reintento=int(self._reintentos))
        if r == "ok":
            campos.update(nombre=getattr(x, "nombre", None), cubos=int(n_vox),
                          apartarse=bool(getattr(x, "replanificar", False)),
                          modo=getattr(pl, "modo_pelota", None), inclinaciones=getattr(pl, "inclinaciones", None),
                          rodeos=getattr(pl, "rodeos", 0), tramos_curobo=getattr(pl, "tramos_curobo", 0),
                          curobo_rechazos=getattr(pl, "curobo_rechazos", 0))
        else:
            campos["motivo"] = str(x)
        # en qué se ha ido el tiempo (llegadas, caminos, rodeos, cuRobo) y qué ha hecho cuRobo
        if pl is not None and hasattr(pl, "resumen_tiempos"):
            try:
                rt = pl.resumen_tiempos()
                campos.update(rt)
                t = rt["tiempos"]
                print(f"⏱️  Tarea: plan en {float(seg):.1f} s · " + " · ".join(f"{k} {v:.1f} s" for k, v in sorted(
                    t.items(), key=lambda kv: -kv[1])) + (f" · cuRobo: {rt['curobo_intentos']} intentos, "
                                                           f"{rt['curobo_fallos']} sin camino bueno"
                                                           + (" (apartado)" if rt["curobo_apartado"] else "")
                                                           if rt["curobo_intentos"] else ""))
            except Exception as e:
                print(f"⚠️  Tarea: no pude resumir los tiempos del plan ({e})")
        self._registrar("plan", **campos)

    def _puede_planificar(self):
        return self.estado in ("libre", "lista", "terminada", "error", "pausada")

    def _pedir_plan(self, ctx, volver, mirar=True, reintento=False, nuevo_intento=True, q_desde=None, auto=False,
                    solo_coger=None):
        """reintento: lo pide la propia tarea tras subir para reintentar el agarre (o tras apartarse
        a mirar durante un reintento): se ejecuta solo (con el pedal) y conserva la postura de inicio.
        nuevo_intento=False: es la continuación del mismo intento (tras apartarse a mirar) para el registro.
        q_desde: postura de partida en la continuación de una tarea hecha en el gemelo (donde
        acabó el gemelo, no la pose del robot real, que no se ha movido).
        solo_coger: «probar agarre» (cogerla, levantarla y dejarla en su sitio; sin marcadores). None = lo mismo que
        la última vez (los reintentos siguen con lo que se pidió)."""
        if not self._puede_planificar():
            return
        if solo_coger is None:
            solo_coger = bool(getattr(self, "_solo_coger", False)) and (reintento or not nuevo_intento)
        self._solo_coger = bool(solo_coger)
        if self.estado == "pausada":
            self._cancelar("")
        if not reintento:
            self._reintentos, self._conservar_inicio = 0, False
        if nuevo_intento and not reintento:
            self._escaneo_hecho = False                  # un escaneo automático por intento como mucho
            self._mirado_muneca = set()                  # mirar de cerca con la cámara de la muñeca: una vez por intento
        # ¿FR5 real o solo el gemelo? La continuación de una tarea sigue donde empezó.
        continuacion = reintento or not nuevo_intento
        if continuacion:
            q = q_desde if q_desde is not None else ctx.get("q_gemelo" if self._gemelo else "q_real")
        elif ctx.get("q_real") is not None:
            q, self._gemelo = ctx.get("q_real"), False
        else:
            q, self._gemelo = ctx.get("q_gemelo"), True
        if q is None:
            return self._error("No hay pose real del FR5: hace falta para planificar." if not self._gemelo
                               else "No hay pose del FR5 ni del gemelo: hace falta para planificar.")
        if volver:
            if self._q_inicio is None:
                return self._error("No hay postura de inicio: primero planifica la tarea.")
            if self._q_inicio_gemelo != self._gemelo:
                self._q_inicio = None
                return self._error("La postura de inicio es de una tarea hecha "
                                   + ("en el gemelo: no se vuelve a ella con el FR5 real." if self._q_inicio_gemelo
                                      else "con el FR5 real y ahora no hay FR5: planifica de nuevo."))
            datos = dict(volver=True, q=np.asarray(q, float), q_inicio=self._q_inicio.copy())
            self._c_plan_medida = None                   # volver: no hay pelota que vigilar
        else:
            lista = [h for h in (ctx.get("herramientas") or []) if h.get("T_mundo") is not None]
            elegida = ctx.get("objetivo_id")
            herrs = [h for h in lista if h.get("tipo") in ("herramienta", "pelota")]
            herr = next((h for h in herrs if h.get("id") == elegida), None)
            if herr is None and len(herrs) == 1 and elegida is None:
                herr = herrs[0]
            uso = next((h for h in lista if h.get("tipo") == "punto_uso"), None)
            dej = next((h for h in lista if h.get("tipo") == "punto_dejada"), None)
            # un marcador que la cabeza no ve (tapado, en el borde de la imagen…), si lo ve la cámara A
            uso_a = dej_a = False
            if self.cam_a and (uso is None or dej is None) and ctx.get("T_mundo_cam_a") is not None:
                lista_a = [h for h in (ctx.get("herramientas_a") or []) if h.get("T_mundo") is not None
                           and float(h.get("edad_s") or 0.0) <= max(self.cam_a_edad, 1.0)]
                if uso is None:
                    uso = next((h for h in lista_a if h.get("tipo") == "punto_uso"), None)
                    uso_a = uso is not None
                if dej is None:
                    dej = next((h for h in lista_a if h.get("tipo") == "punto_dejada"), None)
                    dej_a = dej is not None
                for n_, si in (("de uso", uso_a), ("de dejada", dej_a)):
                    if si:
                        print(f"📷 Tarea: el punto {n_} no lo ve la cabeza; uso el de la cámara A.")
            pelota = herr is not None and herr.get("tipo") == "pelota"
            self._pelota_id = herr.get("id") if pelota else None
            if not reintento and nuevo_intento and herr is not None:
                self._empezar_intento(herr)
            # cámara→mundo con la que se midió la pelota (con la autocorrección de ese momento): al
            # afinar, si no se ve, se recoloca con la de entonces (ver _recolocar)
            tc = ctx.get("T_mundo_cam")
            self._T_cam_plan = np.asarray(tc, float) if tc is not None else None
            if solo_coger and pelota:
                return self._error("«Probar agarre» es para las herramientas (la pelota se prueba con «Planificar»).")
            necesarios = [("la herramienta o la pelota (elígela en la lista)", herr)] + \
                ([] if pelota or solo_coger else [("el punto de uso", uso)]) + \
                ([] if solo_coger else [("el punto de dejada", dej)])
            falta = [n for n, h in necesarios if h is None]
            if falta:
                # qué hacer: los marcadores se tienen que ver ENTEROS (ArUco 21 uso, 22 dejada)
                donde = "ni la cámara de cabeza ni la A" if self.cam_a and ctx.get("T_mundo_cam_a") is not None \
                    else "la cámara de cabeza"
                return self._error("No veo " + ", ".join(falta) + f": {donde} lo ve" + ("n" if len(falta) > 1 else "")
                                   + " (con su calibración cámara→robot). Si es un marcador, que se vea entero, sin "
                                   "reflejos y dentro de la imagen; si es la herramienta, elígela en la lista.")
            sitios = [h for _, h in necesarios]
            T_sitios = [np.asarray(h["T_mundo"], float) for h in sitios]
            # la pelota, medida con la cámara A si la ve (más cerca y desde otro lado); si no, con la cabeza
            medida, tc_pelota, excluir_extra = herr, tc, []
            self._fuente_plan, self._pelota_id_a = ("cabeza" if pelota else None), None
            if pelota:
                ha, T_a = self._pelota_a(ctx, np.asarray(herr["T_mundo"], float)[:3, 3]) if self.cam_a_plan \
                    else (None, None)
                no_cuadra = self._a_no_cuadra(ha, herr) if ha is not None else None
                if no_cuadra:
                    print(f"⚠️  Tarea: no uso la medida de la cámara A: {no_cuadra}.")
                    ha, T_a = None, None
                if ha is not None:
                    dif = float(np.linalg.norm(np.asarray(ha["T_mundo"], float)[:3, 3]
                                               - np.asarray(herr["T_mundo"], float)[:3, 3]))
                    medida, tc_pelota, self._fuente_plan, self._pelota_id_a = ha, T_a, "a", ha.get("id")
                    T_sitios[0] = self._corregir_pelota(np.asarray(ha["T_mundo"], float), T_a, self.corr_pelota_a)
                    # en el mapa (de la cabeza) la pelota está donde la ve la cabeza; y donde la ve la A, tampoco
                    # hay obstáculo
                    excluir_extra = zona_excluida(ha, tc, self.cfg)
                    print(f"📷 Tarea: pelota medida con la cámara A (la cabeza la veía a {dif * 100:.1f} cm de ahí).")
                    self._registrar("medida_pelota", fuente="a", dif_cabeza_cm=round(dif * 100, 1),
                                    dif_cabeza_xyz_cm=np.round(100 * (np.asarray(ha["T_mundo"], float)[:3, 3]
                                                                     - np.asarray(herr["T_mundo"], float)[:3, 3]), 1).tolist(),
                                    centro_mundo=np.round(np.asarray(ha["T_mundo"], float)[:3, 3], 4).tolist())
                else:
                    motivo_a = no_cuadra or self._por_que_no_a(ctx, np.asarray(herr["T_mundo"], float)[:3, 3])
                    if self.cam_a and self.cam_a_plan and self.cam_a_obligatoria:
                        self._intento_info["motivo_cam_a"] = motivo_a        # (sale en la línea «fin»)
                        return self._error(f"No cojo la pelota sin la cámara A: {motivo_a}. (Con la de cabeza no, se "
                                           "equivoca más de lo que aguanta la pinza; AUTONOMO_CAM_A_OBLIGATORIA = False "
                                           "para cogerla igual.)")
                    T_sitios[0] = self._corregir_pelota(T_sitios[0], tc)
                    if self.cam_a and self.cam_a_plan:
                        print(f"📷 Tarea: sin la cámara A ({motivo_a}): uso la de cabeza.")
            # la herramienta del YOLO, medida con la cámara A si la A ve la misma (clase y sitio)
            self._fuente_herr = None
            if not pelota and herr.get("fuente") == "yolo":
                self._fuente_herr = "cabeza"
                herr_cabeza = herr
                ha, T_a = self._herramienta_a(ctx, herr) if self.cam_a_herr else (None, None)
                if ha is not None:
                    from skill_shield.autonomo.camara_a import centro_caja
                    dif = float(np.linalg.norm(centro_caja(ha) - centro_caja(herr)))
                    # donde la ve la cabeza tampoco hay obstáculo (el mapa lo hace la cabeza)
                    excluir_extra = excluir_extra + zona_excluida(herr, tc, self.cfg)
                    herr = dict(herr, T_mundo=ha["T_mundo"], T_caja_mundo=ha.get("T_caja_mundo"),
                                caja=ha.get("caja") if ha.get("caja") is not None else herr.get("caja"),
                                con_mango=ha.get("con_mango"), id_a=ha.get("id"),
                                **{k: ha[k] for k in ("radio_mango_m", "largo_mango_m", "eje_mango", "de_pie")
                                   if ha.get(k) is not None})
                    # (con la A en la muñeca, sus puntos a ~30 cm solos: los de la cabeza, a ~0,9 m, los empeoran)
                    fundida = (self._fundir_camaras(herr_cabeza, ha) if self.cam_a_fundir and not self.cam_a_muneca
                               else None)
                    if fundida is not None:              # las dos nubes de puntos juntas: la medida con las dos
                        herr = dict(herr, **fundida)
                    sitios[0] = herr
                    T_sitios[0] = np.asarray(herr["T_mundo"], float)
                    self._fuente_herr = "a"
                    print(f"📷 Tarea: {herr.get('nombre', 'herramienta')} medida con la cámara A (la cabeza la veía a "
                          f"{dif * 100:.1f} cm de ahí).")
                    self._registrar("medida_herramienta", fuente="a", clase=herr.get("clase"),
                                    dif_cabeza_cm=round(dif * 100, 1),
                                    agarre_mundo=np.round(T_sitios[0][:3, 3], 4).tolist())
                elif self.cam_a and self.cam_a_herr and ctx.get("T_mundo_cam_a") is not None:
                    print("📷 Tarea: la cámara A no ve esta herramienta (o no cuadra con la cabeza): uso la de cabeza.")
            self._T_cam_pelota = None if tc_pelota is None else np.asarray(tc_pelota, float)
            # la A en la muñeca no lo ha medido (no lo veía): primero acercarse a mirarlo de cerca con ella
            mirar_m = self._mirar_con_la_muneca(herr, pelota)
            # la medida tal cual (sin correcciones) y de qué cámara: para ver luego si se ha movido
            self._c_plan_medida = np.asarray(medida["T_mundo"], float)[:3, 3].copy() if pelota else None
            self._pelota_id_plan = medida.get("id") if pelota else None
            inestable = [h["nombre"] for h in sitios if not h.get("estable")]
            if inestable:
                return self._error("Todavía no son estables: " + ", ".join(inestable) + ". Espera un momento.")
            # la forma de la herramienta (YOLO: caja centrada en ella y la punta en +x; marcadores: la caja del
            # catálogo): la mano cruza el mango y la herramienta cogida cuenta en las comprobaciones
            geo = None
            if not pelota and herr.get("caja") is not None:
                T_caja = herr.get("T_caja_mundo") if herr.get("T_caja_mundo") is not None else herr.get("T_mundo")
                # cómo cogerla (catálogo por clase) y lo que mide la cámara del mango: radio, eje y si está de pie
                cat = datos_clase(self.catalogo, herr.get("clase"))
                geo = dict(caja=[float(v) for v in herr["caja"]], T_caja=np.asarray(T_caja, float),
                           punta=herr.get("fuente") == "yolo", clase=herr.get("clase"), agarre=cat,
                           radio=herr.get("radio_mango_m"), de_pie=bool(herr.get("de_pie")),
                           eje_mango=herr.get("eje_mango") if herr.get("eje_mango_mundo", True) else None)
                if cat.get("zona_agarre") is not None and herr.get("eje_mango") is not None:
                    T_sitios[0] = T_sitios[0].copy()      # dónde cogerla a lo largo del mango (catálogo)
                    T_sitios[0][:3, 3] = punto_en_el_mango(T_sitios[0][:3, 3], herr["eje_mango"],
                                                           herr.get("largo_mango_m"), cat["zona_agarre"])
            elif solo_coger:
                return self._error("Para probar el agarre hace falta la forma de la herramienta (las del YOLO la "
                                   "tienen; las de marcadores, no).")
            datos = dict(volver=False, q=np.asarray(q, float), pelota=pelota, solo_coger=bool(solo_coger),
                         T=T_sitios, geo=geo,
                         nombres=[h["nombre"] for h in sitios],
                         # lo que NO cuenta como obstáculo: solo el objeto (zona_excluida)
                         excluir=[z for h in sitios for z in zona_excluida(h, tc, self.cfg)] + excluir_extra,
                         diametro=float(medida.get("diametro_m") or herr.get("diametro_m") or 0.07) if pelota else None,
                         # altura de la mesa medida con un plano alrededor de la pelota (pelotas.py)
                         # con la cámara que la ha medido
                         apoyo_z=medida.get("apoyo_z") if pelota else None,
                         apoyo_poligono=medida.get("apoyo_poligono") if pelota else None,
                         fuente=self._fuente_plan,
                         # con la cámara A, que el brazo no se la tape al pararse encima a afinar
                         # (la de la muñeca no: va con el brazo, no hay «que no se la tape»)
                         T_cam_afinar=self._T_cam_pelota if (self._fuente_plan == "a" and self.cam_a_afinar
                                                             and not self.cam_a_muneca) else None,
                         mirar_muneca=mirar_m,
                         # si el brazo tapa el objetivo, primero apartarse y mirar (no en simulacro:
                         # ahí el robot real no se mueve y la cámara seguiría viendo lo mismo)
                         mirar=bool(mirar and not self._sim() and self.mirar))
        datos["mapa"] = ctx.get("mapa") if self.usar_mapa else None
        datos["visto"] = ctx.get("visto") if self.usar_mapa else None
        if not volver:
            # la cámara con la que se midió la pelota (para deslizarla por SU rayo): cabeza o A
            datos["T_mundo_cam"] = self._T_cam_pelota if datos.get("pelota") else self._T_cam_plan
        self.estado, self.texto = "planificando", "Planificando…" + (" (solo en el gemelo)" if self._gemelo else "")
        if self._precalentando:                          # el 1er plan esperó 1,5 min: que no parezca colgado
            self.texto += (" Antes espero a que acabe de preparar el planificador (con cuRobo en la GPU tarda 1-2 min, "
                           "solo al arrancar el modo autónomo).")
            print(f"⏳ Tarea: {self.texto}")
        self.plan, self.ejec, self._resultado = None, None, None
        self._auto = volver or reintento or auto
        self._gen += 1
        datos["gen"] = self._gen
        self._datos_plan = datos
        self._hilo = threading.Thread(target=self._planificar, args=(datos,), daemon=True, name="Tarea-plan")
        self._hilo.start()

    def _planificar(self, d):
        t0 = time.monotonic()
        try:
            with self._lock_pl:                         # (si se está preparando al arrancar, se espera)
                if self._planificador is None:
                    self._planificador = (self._fabrica_plan() if self._fabrica_plan is not None
                                          else self._crear_planificador())
            pl = self._planificador
            res, centros = d["mapa"] if d.get("mapa") else (0.02, None)
            n_vox = pl.poner_mapa(centros, res, d.get("excluir", ()))
            pl.T_cam_afinar = d.get("T_cam_afinar")      # None = se afina con la cabeza
            if hasattr(pl, "poner_visto"):
                pl.poner_visto(d.get("visto"))
            plan = (pl.plan_mirar(d["q"], d["T"][0][:3, 3])
                    if d.get("mirar") and not d["volver"] and hasattr(pl, "plan_mirar") else None)
            mm = d.get("mirar_muneca")
            if plan is None and mm and not d["volver"] and hasattr(pl, "plan_mirar_muneca"):
                try:                                    # la cámara de la muñeca, a mirarlo de cerca
                    plan = pl.plan_mirar_muneca(d["q"], mm["c"], mm["T_brida_cam"], dist=mm["dist"], radio=mm["r"],
                                                dur=mm["dur"])
                except ErrorPlan as e:
                    print(f"📷 Tarea: no puedo ir a mirarlo con la cámara de la muñeca ({e}): planifico con la de "
                          "cabeza.")
                    plan = None
            if plan is not None:
                pass                                    # primero apartarse/mirar; al acabar se vuelve a planificar
            elif d["volver"]:
                plan = pl.plan_volver(d["q"], d["q_inicio"])
            elif d.get("pelota"):
                kw = ({"apoyo_z": d["apoyo_z"], "apoyo_poligono": d.get("apoyo_poligono")}
                      if d.get("apoyo_z") is not None else {})
                if d.get("T_mundo_cam") is not None and _acepta(pl.planificar_pelota, "T_mundo_cam"):
                    # para deslizarla por el rayo de esa cámara
                    kw["T_mundo_cam"] = d["T_mundo_cam"]
                plan = pl.planificar_pelota(d["q"], d["T"][0], d["diametro"], d["T"][1], **kw)
            elif d.get("solo_coger"):
                plan = pl.planificar_solo_coger(d["q"], d["T"][0], d.get("geo"))
            else:
                geo = d.get("geo")
                plan = pl.planificar(d["q"], *d["T"], **({"geo": geo} if geo is not None and _acepta(pl.planificar, "geo")
                                                         else {}))
            res = ("ok", plan, time.monotonic() - t0, n_vox)
            if _g(self.cfg, "AUTONOMO_TAREA_GUARDAR_PLANES", True):    # para revisar un plan raro
                self._guardar_fallo(d, "", plan=plan)
        except ErrorPlan as e:
            res = ("error", str(e) + self._guardar_fallo(d, str(e)), time.monotonic() - t0, 0)
        except Exception as e:                          # fallo de programa: que se vea
            import traceback
            traceback.print_exc()
            res = ("error", f"fallo al planificar: {e}" + self._guardar_fallo(d, repr(e)), time.monotonic() - t0, 0)
        if d["gen"] == self._gen:                       # si entretanto se canceló o se pidió otro, no vale
            self._resultado = res

    def _guardar_fallo(self, d, error, plan=None):
        """Guarda lo que se usó para planificar (pose, sitios, mapa) en diagnosticos/, para poder
        reproducir el fallo fuera del robot. Devuelve el texto a añadir al mensaje.
        plan: un plan que SÍ ha salido → plan_ok_*.npz, con sus posturas (se guardan los
        AUTONOMO_TAREA_PLANES_GUARDADOS últimos), para revisar uno que no convence."""
        if plan is None and not _g(self.cfg, "AUTONOMO_TAREA_GUARDAR_FALLOS", True):
            return ""
        import os
        if os.environ.get("SKILL_SHIELD_GUARDAR_PLANES") == "0":
            return ""                                    # las pruebas: no tocar diagnosticos/ del laboratorio
        try:
            import json
            import os
            carpeta = os.path.join(self.raiz, "diagnosticos")
            os.makedirs(carpeta, exist_ok=True)
            ruta = os.path.join(carpeta, time.strftime(("plan_ok" if plan is not None else "plan_fallido")
                                                       + "_%Y%m%d_%H%M%S.npz"))
            res, centros = d["mapa"] if d.get("mapa") else (0.02, None)
            extra = {}
            if plan is not None:
                fs = [f for f in plan.fases if f.qs is not None]
                extra = dict(plan_qs=np.vstack([f.qs for f in fs]) if fs else np.zeros((0, 6)),
                             plan_n=np.array([len(f.qs) for f in fs], int),
                             plan_fases=np.array([f.nombre for f in fs]))
            np.savez_compressed(
                ruta, q=d["q"], T=np.array(d.get("T", []), float).reshape(-1, 4, 4),
                q_inicio=d.get("q_inicio", np.full(6, np.nan)),
                mapa=np.zeros((0, 3)) if centros is None else np.asarray(centros, float), res=float(res),
                excluir=np.array([[*np.asarray(c, float), r] for c, r in d.get("excluir", ())]).reshape(-1, 4),
                info=json.dumps(dict(error=error, nombres=d.get("nombres"), pelota=bool(d.get("pelota")),
                                     diametro=d.get("diametro"), volver=bool(d.get("volver")),
                                     # para reproducirlo igual en herramientas_diagnostico/banco_planes.py
                                     apoyo_z=d.get("apoyo_z"), apoyo_poligono=d.get("apoyo_poligono"),
                                     fuente_pelota=d.get("fuente"),
                                     # la forma de la herramienta (con lo que mide la cámara del mango y el
                                     # catálogo: sin el radio no se sabe dónde se puso la palma) y si era «probar agarre»
                                     geo=None if d.get("geo") is None else _geo_json(d["geo"]),
                                     solo_coger=bool(d.get("solo_coger")),
                                     T_mundo_cam=None if d.get("T_mundo_cam") is None
                                     else np.asarray(d["T_mundo_cam"], float).tolist())), **extra)
            if plan is not None:
                import glob
                viejos = sorted(glob.glob(os.path.join(carpeta, "plan_ok_*.npz")))
                for v in viejos[:-int(_g(self.cfg, "AUTONOMO_TAREA_PLANES_GUARDADOS", 10))]:
                    os.remove(v)
                print(f"💾 Tarea: plan guardado en {ruta}")
                return ""
            print(f"💾 Tarea: datos del plan fallido en {ruta}")
            return f" (guardado en diagnosticos/{os.path.basename(ruta)})"
        except Exception as e:
            print(f"⚠️  Tarea: no se pudo guardar el plan fallido ({e})")
            return ""

    def _crear_planificador(self):
        import os
        from skill_shield.teleop_fr5.cinematica import cargar_cadena
        T = None
        ruta = self.cfg.get("CALIB_ROBOT_ARCHIVO", "calibraciones/datos/camara_robot.json")
        ruta = ruta if os.path.isabs(ruta) else os.path.join(self.raiz, ruta)
        if os.path.exists(ruta):
            from skill_shield.autonomo.calibracion import cargar
            T = cargar(ruta)["T_mundo_cam"]
        return Planificador(cargar_cadena(self.cfg.get("RUTA_XML"), verbose=False), self.cfg, T)

    def _fk_palma(self):
        """q → centro de la palma (mundo), del planificador de verdad (None con planificadores de prueba)."""
        return getattr(self._planificador, "_palma", None)

    def palma_mundo(self, q):
        """Centro de la palma (mundo, lista) en la postura q, o None (sin planificador todavía o sin q)."""
        fk = self._fk_palma()
        if fk is None or q is None:
            return None
        try:
            return [round(float(v), 4) for v in fk(np.asarray(q, float))]
        except Exception:
            return None

    def _fuerzas_dedos(self):
        """{dedo: fuerza normal (N) o None} de los táctiles, o None si no hay (o en simulacro)."""
        if self.tactil is None or self._sim():
            return None
        try:
            e = self.tactil() or {}
        except Exception:
            return None
        if e.get("estado") != "ok" or not e.get("dedos"):
            return None
        return {d.get("dedo"): d.get("fz") for d in e["dedos"]}

    def _nuevo_ejecutor(self, plan, mano0=None):
        self._carga_al_empezar, self._t_carga_empezar = True, None   # antes de moverse: la carga que mide el FR5
        return Ejecutor(plan, self.posturas, self.vel, self.acel, mano0,
                        (float(_g(self.cfg, "AUTONOMO_TAREA_T_ABRIR_S", 1.0)),
                         float(_g(self.cfg, "AUTONOMO_TAREA_T_CERRAR_S", 1.5))),
                        fk_palma=self._fk_palma(),
                        contactos=self._fuerzas_dedos if self.cierre_tactil else None,
                        toppra=self.toppra, toppra_tol_rad=self.toppra_tol)

    def _pelota_ahora(self, ctx):
        """Dónde ve AHORA la pelota del plan la misma cámara que la midió (sin correcciones), o None."""
        if not ctx or self._c_plan_medida is None:
            return None
        if self._fuente_plan == "a":
            h, _ = self._pelota_a(ctx, self._c_plan_medida, id_pref=self._pelota_id_plan, max_dif=0.30)
        else:
            ps = [h for h in (ctx.get("herramientas") or []) if h.get("tipo") == "pelota" and h.get("T_mundo")
                  is not None and (h.get("edad_s") or 0.0) <= 0.5]
            h = next((h for h in ps if h.get("id") == self._pelota_id_plan), None)
            if h is None and ps:
                h = min(ps, key=lambda h: np.linalg.norm(np.asarray(h["T_mundo"])[:3, 3] - self._c_plan_medida))
                if np.linalg.norm(np.asarray(h["T_mundo"])[:3, 3] - self._c_plan_medida) > 0.30:
                    h = None
        return None if h is None else np.asarray(h["T_mundo"], float)[:3, 3]

    def _ejecutar(self, q_real, ctx=None):
        if self.estado == "pausada":
            return                                      # ya está en marcha: solo falta el pedal
        if self.estado != "lista" or self.plan is None:
            return self._error("No hay plan listo: pulsa «Planificar».") if self.estado != "planificando" else None
        if self._gemelo:
            q_real = self.plan.q0                       # solo el gemelo: parte de donde se planificó
        if q_real is None:
            return self._error("No hay pose real del FR5.")
        desv = float(np.max(np.abs(np.asarray(q_real) - self.plan.q0)))
        if desv > math.radians(3.0):
            return self._error(f"El robot se ha movido {math.degrees(desv):.0f}° desde que se planificó: "
                               "vuelve a planificar.")
        # ¿se ha movido la pelota desde que se planificó? → se vuelve a planificar sola (y sigue sola con
        # el pedal). Con el ruido de la cámara (unos mm) no salta: AUTONOMO_TAREA_MOVIDA_REPLANIFICAR_M
        if (self._c_plan_medida is not None and ctx and self.movida_max > 0
                and self.plan.nombre != "volver al inicio" and not getattr(self.plan, "replanificar", False)):
            c_ahora = self._pelota_ahora(ctx)
            if c_ahora is not None:
                n = float(np.linalg.norm(c_ahora - self._c_plan_medida))
                if n > self.movida_max:
                    print(f"🔄 Tarea: la pelota se ha movido {n * 100:.1f} cm desde el plan: vuelvo a planificar.")
                    self._registrar("pelota_movida", cm=round(n * 100, 1), cuando="al ejecutar")
                    self._pedir_plan(ctx, volver=False, nuevo_intento=False, auto=True)
                    if self.estado == "planificando":
                        self.texto = (f"La pelota se ha movido {n * 100:.1f} cm desde el plan: vuelvo a planificar "
                                      "(después sigue sola con el pedal)…")
                    return None
        mano0 = None
        fuente = self.mano_activa if self.mano_activa is not None and self.mano_activa.lista else self.monitor
        if fuente is not None and hasattr(fuente, "postura"):
            p = fuente.postura()
            if p:
                from skill_shield.hardware.orca_hardware import OrcaHardwareWrapper
                mano0 = {OrcaHardwareWrapper.JOINT_A_CTRL[j]: v for j, v in p.items()
                         if j in OrcaHardwareWrapper.JOINT_A_CTRL}
        self._comprobada = None
        self._fase_vigilada = None
        self._agarre_notado, self._t_sin_pelota = False, 0.0
        self._hist_cmd.clear()
        self.ejec = self._nuevo_ejecutor(self.plan, mano0)
        self._mano_usada = False
        self.estado, self.texto = "pausada", "Pisa el pedal para empezar." + (
            " (solo en el gemelo: el FR5 real no se mueve)" if self._gemelo and not self.simulacro else "")
        self._t_desvio = 0.0

    def _cancelar(self, texto):
        if self.ejec is not None or self.estado in ("planificando", "lista"):
            self._registrar("fin", ok=False, cancelada=True, motivo=texto or "cancelada")
        self._parar_fr5()
        self.ejec = None
        self.plan = None
        self._gen += 1                                  # un plan que esté calculándose ya no vale
        self._resultado = None
        self._auto = False
        self._hilo_afinar = None
        self._conservar_inicio = False
        self.estado, self.texto = "libre", texto or "Elige la herramienta y pulsa «Planificar»."

    def _guardar_caja_negra(self, motivo):
        if self.caja_negra is not None and self.plan is not None:
            try:
                self.caja_negra.guardar(motivo, self.plan, dict(estado=self.estado, reintentos=self._reintentos,
                                                                gemelo=self._gemelo, simulacro=self.simulacro))
            except Exception as e:                       # nunca debe parar la tarea
                print(f"⚠️  Caja negra: {e}")

    def _error(self, texto):
        self._guardar_caja_negra(texto)
        self._parar_fr5()
        self.ejec = None
        self._hilo_afinar = None
        self._conservar_inicio = False
        self.estado, self.texto = "error", texto
        print(f"⚠️  Tarea: {texto}")
        self._registrar("fin", ok=False, motivo=texto)

    def _parar_fr5(self):
        if self._enviando and self.fr5 is not None:
            self.fr5.habilitar(False)
        self._enviando = False

    def _sim(self):
        """¿Lo que se ejecuta ahora va solo al gemelo? (simulacro, o plan hecho sin FR5)"""
        return self.simulacro or self._gemelo

    def solo_gemelo(self):
        """Para modo.py y la web: ¿la tarea (la de ahora o, si no hay, la próxima) se hace solo
        en el gemelo? Sin plan, depende de si el FR5 da su pose ahora mismo."""
        if self.simulacro:
            return True
        if self.plan is not None or self.ejec is not None or self.estado == "planificando":
            return self._gemelo
        fr5 = self.fr5
        if fr5 is None or not fr5.conectado:
            return True
        leer = getattr(fr5, "q_real_rad", None)
        return leer is not None and leer() is None

    @property
    def afinando(self):
        """True mientras se rehace la bajada en su hilo (el robot espera quieto)."""
        return self._hilo_afinar is not None

    @property
    def congelar_autocalib(self):
        """Lo mira modo.py: mientras hay una tarea (de planificar a terminar), la cámara no aplica
        la autocorrección de la calibración (la pelota y el robot no se «mueven» a mitad de tarea)."""
        return self.congelar_autocalib_cfg and self.estado in ("planificando", "lista", "ejecutando", "pausada")

    # ── cada vuelta del bucle ──
    def paso(self, dt, q_real, pedal, contexto=None):
        """Devuelve la q que debe enseñar el gemelo en simulacro (o None: la pose real).
        contexto: como en orden() (para afinar la pelota al llegar encima de ella)."""
        self._ctx_paso = contexto
        if self.caja_negra is not None:                   # lo del robot para la caja negra (10 s)
            self.caja_negra.apuntar(time.monotonic(), q_real=q_real, estado=self.estado,
                                    fase=None if self.ejec is None or self.ejec.fase is None else self.ejec.fase.nombre,
                                    q_cmd=None if self.ejec is None else self.ejec.q(), pedal=bool(pedal),
                                    enviando=self._enviando)
        if self.estado == "escaneando":                 # escena fija automática en marcha
            return self._esperar_escaneo(contexto)
        if self.estado == "planificando" and self._resultado is not None:
            r, x, seg, n_vox = self._resultado
            self._resultado = None
            self._registrar_plan(r, x, seg, n_vox)
            if r == "ok":
                self.plan = x
                apartarse = bool(getattr(x, "replanificar", False))
                if x.nombre != "volver al inicio" and not apartarse and not self._conservar_inicio:
                    self._q_inicio = x.q0.copy()
                    self._q_inicio_gemelo = self._gemelo
                dur = Ejecutor(x, self.posturas, self.vel, self.acel, fk_palma=self._fk_palma(),
                               toppra=self.toppra, toppra_tol_rad=self.toppra_tol).duracion
                self.estado = "lista"
                avisos = list(getattr(self._planificador, "avisos", None) or [])
                if apartarse and getattr(x, "mirar_muneca", None):
                    self.texto = (f"Primero me acerco a mirarlo de cerca con la cámara de la muñeca (unos {dur:.0f} s) "
                                  "y después planifico con lo que mida. Pulsa «Ejecutar».")
                    print(f"📷 Tarea: {self.texto}")
                    if self._auto:                      # durante un reintento, sigue solo
                        self._auto = False
                        self._ejecutar(q_real)
                    return None
                if apartarse:
                    self.texto = (f"El brazo le tapa a la cámara la mesa alrededor del objetivo: primero me aparto "
                                  f"para mirar (unos {dur:.0f} s) y después planifico la tarea con el mapa al día. "
                                  "Pulsa «Ejecutar».")
                    print(f"🗺️  Tarea: {self.texto}")
                    if self._auto:                      # durante un reintento, sigue solo
                        self._auto = False
                        self._ejecutar(q_real)
                    return None
                inc = [i for i in (getattr(self._planificador, "inclinaciones", None) or []) if i]
                self.texto = (f"Plan listo: {len(x.fases)} tramos, unos {dur:.0f} s "
                              f"(calculado en {seg:.1f} s, {n_vox} cubos del mapa)"
                              + (f"; llega de lado, hasta {max(inc):.0f}° de la perpendicular" if inc else "")
                              + (f"; rodea obstáculos en {nr} tramo{'s' if nr > 1 else ''}"
                                 if (nr := getattr(self._planificador, "rodeos", 0)) else "")
                              + (f"; cuRobo (GPU) en {nc} tramo{'s' if nc > 1 else ''}"
                                 if (nc := getattr(self._planificador, "tramos_curobo", 0)) else "")
                              + (f" ({ng} eligiendo la mejor de varias poses a la vez)"
                                 if (ng := getattr(self._planificador, "goalsets_curobo", 0)) else "")
                              + (f" ({nrc} propuesto{'s' if nrc > 1 else ''} por cuRobo no pasaron las comprobaciones)"
                                 if (nrc := getattr(self._planificador, "curobo_rechazos", 0)) else "")
                              + (f"; la coge {self._planificador.modo_pelota}"
                                 if getattr(self._planificador, "modo_pelota", None) and x.pelota is not None else "")
                              + ("; el punto de dejada está de pie: la soltará delante del marcador"
                                 if x.nombre.endswith("pelota") and getattr(self._planificador, "dejar_de_pie", False)
                                 else "")
                              + (f"; reintento {self._reintentos} de {self.reintentos_max}"
                                 if self._conservar_inicio and self._reintentos else "")
                              + ". " + ("" if not avisos else "⚠️ " + " · ".join(avisos) + ". ")
                              + ("Sigo (pisa el pedal)." if self._auto else "Pulsa «Ejecutar»."))
                print(f"🗺️  Tarea: {self.texto}")
                if self._auto:
                    self._auto = False
                    self._ejecutar(q_real)
            elif self._puede_escanear():
                self._lanzar_escaneo(x)                 # sin escena fija no sale: escanearla y reintentar
            else:
                self._error(x + (" — Ojo: la pelota la midió la cámara A; si la A está descalibrada (píldora "
                                 "«Calibración» de la web), sale en otro sitio y no hay plan."
                                 if self._fuente_plan == "a" else ""))
        if self.estado not in ("ejecutando", "pausada") or self.ejec is None:
            return None
        sim = self._sim()                               # solo el gemelo: el FR5 ni se toca
        fr5 = None if sim else self.fr5
        if not sim:
            if fr5 is None or not fr5.conectado:
                self._error("El FR5 no está conectado o tiene un error: tarea abortada.")
                return None
            if fr5.en_error:
                self._error("La controladora del FR5 dio error (¿colisión?): tarea abortada. "
                            "Reinicia desde la web y vuelve a planificar.")
                return None
        # la mano con par se ha caído a mitad de tarea: se aborta (no se sabe qué tiene cogido)
        if self._mano_usada and self.mano_activa is not None and not self.mano_activa.lista:
            self._error("Se ha perdido la OrcaHand (¿cable USB o alimentación?): tarea abortada. "
                        "Se reconecta sola; cuando vuelva, planifica de nuevo.")
            return None
        # ¿ha terminado el afinado que iba en su hilo? Se aplica aquí, en el bucle principal
        if self._hilo_afinar is not None and not self._hilo_afinar.is_alive():
            hilo, res = self._hilo_afinar, self._res_afinar
            self._hilo_afinar, self._res_afinar = None, None
            if getattr(hilo, "ejec", None) is self.ejec:
                fallo = self._aplicar_afinado(res)
                if fallo:
                    self._error(fallo)
                    return None
                if self.ejec is None:                   # se ha movido: replanificando
                    return None
        if pedal:
            if self.mover_mano and not self._mano_lista():
                m = self.mano_activa
                self.estado, self.texto = "ejecutando", ("Conectando la mano con par…" if m is None or not m.error
                                                         else f"La mano con par no responde ({m.error}): reintentando…")
                return self._q_gemelo()
            self._mano_usada = self.mover_mano
            espera = None if sim or self._enviando else self._carga_antes_de_mover()
            if espera:                                  # la controladora aún no tiene la carga: quieto
                self.estado, self.texto = "ejecutando", espera
                return self._q_gemelo()
            if not sim and not self._enviando:
                fr5.publicar(self.ejec.q())
                fr5.habilitar(True)                     # ServoMoveStart desde la pose real
                self._enviando = True
                self._hist_cmd.clear()
                self._t_desvio = 0.0
            from skill_shield.hardware.fr5_servo import ENVIANDO
            listo = sim or fr5.estado()["estado"] == ENVIANDO
            f_act = self.ejec.fase
            if listo and f_act is not None and f_act.comprobar and self._comprobada != self.ejec.i:
                self._comprobada = self.ejec.i
                fallo = self._comprobar(f_act.comprobar)
                if fallo:
                    if f_act.comprobar in ("agarre", "agarre_herr"):     # no la tiene: abrir, subir y reintentar
                        return self._reintentar(fallo)
                    self._error(fallo)
                    return None
            if listo and f_act is not None and getattr(f_act, "vigilar_tactil", False):
                toque = self._toque_al_bajar()          # bajada vigilada con los táctiles
                if toque:
                    return self._reintentar(toque)
            if listo and f_act is not None and getattr(f_act, "parar_al_tocar", False):
                toque = self._toque_al_bajar()          # acercándose al mango: si lo toca, cierra ahí
                if toque:
                    self._cortar_acercamiento(toque)
            if listo and self._agarre_notado and not self._soltando:
                calor = self._vigilar_servos()          # con la herramienta cogida: ¿se calientan los servos?
                if calor:
                    return self._dejar_donde_estaba(calor)
            if listo and f_act is not None and getattr(f_act, "vigilar_carga", False) and self._agarre_notado:
                caida = self._caida_pelota(dt)          # llevándola: ¿se ha caído?
                if caida:
                    return self._replanificar(caida, contexto)
            if listo and self._hilo_afinar is None:
                i0 = self.ejec.i
                self.ejec.avanzar(dt)
                if (self.ejec.i > i0 and self.plan.fases[i0].comprobar == "afinar"):
                    fallo = self._lanzar_afinar(contexto)
                    if fallo:
                        self._error(fallo)
                        return None
                    if self.ejec is None:               # se ha movido: replanificando
                        return None
                if not sim and q_real is not None:
                    fallo = self._desvio(q_real, dt)
                    if fallo:
                        self._error(fallo)
                        return None
            if not sim:
                fr5.publicar(self.ejec.q())
            self.estado = "ejecutando"
            f = self.ejec.fase
            if self._hilo_afinar is not None:
                self.texto = "Afinando con la cámara (el robot espera quieto)…"
            else:
                self.texto = (f.nombre if f is not None else "Terminando…") if listo else "Arrancando el FR5…"
        else:
            self._parar_fr5()                           # ServoMoveEnd: se para donde está
            self.estado = "pausada"
            f = self.ejec.fase
            self.texto = "Pedal suelto: en pausa" + (f" · {f.nombre}" if f is not None else "")
        if self.mano_activa is not None and self.mano_activa.lista:
            self.mano_activa.enviar(self.ejec.mano())
        if self.ejec.terminado and getattr(self.plan, "replanificar", False):
            # ya se ha apartado y ha mirado: ahora sí, el plan de la tarea con el mapa al día.
            # también al acabar de subir para reintentar el agarre
            reintento = bool(getattr(self.plan, "reintento", False))
            mirado = getattr(self.plan, "mirar_muneca", None) is not None
            self._parar_fr5()
            q = self.ejec.q()
            self.ejec, self.plan = None, None
            self.estado, self.texto = "terminada", ("Ya lo he mirado de cerca: planificando la tarea…" if mirado
                                                    else "Ya veo la mesa: planificando la tarea…")
            try:
                ctx = contexto() if callable(contexto) else contexto
            except Exception:
                ctx = None
            if ctx:
                self._pedir_plan(ctx, volver=False, mirar=reintento, reintento=self._conservar_inicio,
                                 nuevo_intento=False, q_desde=q if sim else None)
            else:
                self.texto = "Ya veo la mesa: pulsa «Planificar»."
            return q if sim else None
        if self.ejec.terminado and getattr(self.plan, "motivo_seguridad", None):
            motivo = self.plan.motivo_seguridad
            self._soltando, self._agarre_notado = False, False
            self.ejec = None
            self._error(f"Seguridad: {motivo}. La herramienta está donde la cogí y la mano, abierta: deja enfriar la "
                        "mano antes de seguir.")
            return None
        if self.ejec.terminado:
            self._parar_fr5()
            nombre = self.plan.nombre
            info = getattr(self.ejec, "cierre_info", None)
            self.estado, self.texto = "terminada", f"Hecho: {nombre}." + (
                f" Cerró con los táctiles ({', '.join(info['tocados']) or 'ningún dedo notó la pelota'})." if info else "")
            self._conservar_inicio = False
            if nombre != "volver al inicio":
                self._registrar("fin", ok=True, texto=self.texto)
            print(f"✅ Tarea: {self.texto}")
            q = self.ejec.q()
            self.ejec = None
            return q if sim else None
        return self._q_gemelo()

    def _desvio(self, q_real, dt):
        """Texto si el robot real no sigue lo mandado; None si va bien. Se compara con lo mandado en
        la última ventana (desvio_ventana_s: el robot va algo por detrás) en joints y en la palma."""
        self._t_hist += dt
        qc = self.ejec.q()
        fk = self._fk_palma()
        self._hist_cmd.append((self._t_hist, qc, None if fk is None else fk(qc)))
        while self._hist_cmd and self._t_hist - self._hist_cmd[0][0] > self.desvio_ventana_s:
            self._hist_cmd.popleft()
        qr = np.asarray(q_real, float)
        Q = np.array([h[1] for h in self._hist_cmd])
        dj = float(np.min(np.max(np.abs(Q - qr), axis=1)))
        dm = 0.0
        if fk is not None:
            P = np.array([h[2] for h in self._hist_cmd])
            dm = float(np.min(np.linalg.norm(P - fk(qr), axis=1)))
        if dj > self.desvio_max or dm > self.desvio_max_m:
            self._t_desvio += dt
            if self._t_desvio > self.desvio_tiempo_s:
                return (f"El robot no sigue lo mandado ({math.degrees(dj):.1f}° en joints, {100 * dm:.1f} cm en la "
                        f"palma; máx. {math.degrees(self.desvio_max):.0f}° y {100 * self.desvio_max_m:.0f} cm): "
                        "tarea abortada.")
        else:
            self._t_desvio = 0.0
        return None

    def _toque_al_bajar(self):
        """Bajando a coger: si algún dedo nota más de bajada_tactil_n que al empezar la bajada, ha tocado
        algo (la pelota descolocada, la mesa): texto, o None."""
        fz = self._fuerzas_dedos()
        if not fz:
            return None
        if self._fase_vigilada != self.ejec.i:
            self._fase_vigilada, self._base_bajada = self.ejec.i, dict(fz)
            return None
        toque = [d for d, v in fz.items() if v is not None and self._base_bajada.get(d) is not None
                 and float(v) - float(self._base_bajada[d]) >= self.bajada_tactil_n]
        return f"Al bajar, {' y '.join(toque)} ha tocado algo" if toque else None

    def _reintentar(self, motivo):
        """El agarre no ha salido (los táctiles no notan la pelota, o un dedo tocó algo al bajar): en vez
        de parar, se abre la mano, se sube por donde bajó y se vuelve a planificar con lo que ve ahora la cámara
        (hasta reintentos_max veces). Sigue haciendo falta el pedal en todo momento."""
        pz = getattr(self.plan, "pelota", None) or getattr(self.plan, "agarre", None)     # pelota o herramienta
        if pz is None or "i_bajar" not in pz or self._reintentos >= self.reintentos_max:
            self._error(motivo + (": tarea parada." if self._reintentos == 0 else
                                  f" (tras {self._reintentos} reintentos): tarea parada.") + " La mano se queda como está.")
            return None
        self._reintentos += 1
        self._registrar("reintento", n=self._reintentos, motivo=motivo)
        self._guardar_caja_negra(f"reintento {self._reintentos}: {motivo}")
        q = self.ejec.q()
        bajada = np.asarray(self.plan.fases[pz["i_bajar"]].qs, float)
        if not pz.get("subir_es_vuelta", True) and self.ejec.i > pz.get("i_subir", len(self.plan.fases)):
            # herramienta de pie: la levantó en vertical; se baja por donde subió y se retira por donde llegó
            lev = np.asarray(self.plan.fases[pz["i_subir"]].qs, float)
            subida = np.vstack([q[None], lev[::-1], bajada[::-1]])
        else:
            k = int(np.argmin(np.max(np.abs(bajada - q), axis=1)))
            subida = np.vstack([q[None], bajada[:k + 1][::-1]])
        if len(subida) < 2:
            subida = np.vstack([q, q])
        f_subir = Fase("Subir para reintentar", subida)
        if hasattr(self._planificador, "_recta_lenta"):
            self._planificador._recta_lenta(f_subir, llegada=False)
        plan = Plan(q, [Fase("Abrir la mano", mano=pz.get("k_abierta", "abierta")), f_subir],
                    nombre="subir para reintentar")
        plan.posturas = dict(getattr(self.plan, "posturas", None) or {})
        plan.replanificar, plan.reintento = True, True
        mano0 = self.ejec.mano()
        self.plan = plan
        self.ejec = self._nuevo_ejecutor(plan, mano0)
        self._comprobada, self._fase_vigilada = None, None
        self._hist_cmd.clear()
        self._conservar_inicio = True
        self.texto = f"{motivo}: abro, subo y lo vuelvo a intentar ({self._reintentos}/{self.reintentos_max})."
        print(f"🔁 Tarea: {self.texto}")
        return self._q_gemelo()

    # ── carga de la brida medida por el FR5 ──
    def _carga_activa(self):
        return (self.carga_dinamica and self.fr5 is not None and not self._sim()
                and hasattr(self.fr5, "poner_carga") and self.carga is not None)

    def _pedir_carga(self, kg, cdm_mm, motivo):
        """Escribir en la controladora la carga que mide el FR5 (kg y centro de masas en mm, brida). Solo con el brazo
        parado: si está mandando ServoJ se para (se queda donde está) y paso() lo vuelve a arrancar cuando la
        controladora la tiene. Fuera de límites (AUTONOMO_FR5_CARGA_LIMITES_KG, centro a más de CDM_MAX_M) no se
        escribe; si ya la tiene (tolerancias), tampoco."""
        if not self._carga_activa() or kg is None:
            return
        lo, hi = self.carga_kg_lim
        cdm = None if cdm_mm is None else [float(v) for v in cdm_mm]
        if not (lo <= kg <= hi) or (cdm is not None and float(np.linalg.norm(cdm)) / 1000.0 > self.carga_cdm_max_m):
            print(f"⚠️  Tarea: la carga medida ({kg:.2f} kg, centro {cdm} mm) no es razonable: no la escribo ({motivo}).")
            self._registrar("carga", ok=False, kg=round(float(kg), 3), cdm_mm=cdm, motivo=motivo, fuera_de_rango=True)
            return
        act = self.fr5.carga_ctrl()
        if act is not None and abs(act[0] - kg) < self.carga_tol_kg and (
                cdm is None or (act[1] is not None and max(abs(a - b) for a, b in zip(act[1], cdm)) < self.carga_tol_mm)):
            return                                       # ya la tiene
        self._parar_fr5()
        n = self.fr5.poner_carga(kg, cdm if cdm is not None else (act[1] if act and act[1] else (0.0, 0.0, 0.0)))
        self._carga_pendiente = dict(n=n, kg=float(kg), cdm=cdm, motivo=motivo, t=time.monotonic())

    def _esperar_carga(self):
        """Texto mientras la controladora no tiene la carga pedida; None cuando ya (o al pasar AUTONOMO_FR5_CARGA_ESPERA_S)."""
        p = self._carga_pendiente
        r = self.fr5.carga_hecha(p["n"])
        if r is None and time.monotonic() - p["t"] < self.carga_espera_s:
            return f"Poniendo en el FR5 la carga que mide ({p['kg']:.2f} kg, {p['motivo']})…"
        self._carga_pendiente = None
        ok = r == 0
        self._registrar("carga", ok=ok, kg=round(p["kg"], 3), cdm_mm=p["cdm"], motivo=p["motivo"], codigo=r)
        print(("⚖️  Tarea: " if ok else "⚠️  Tarea: no se pudo poner ") + f"carga de la brida {p['kg']:.2f} kg"
              + (f", centro ({', '.join(f'{v:.0f}' for v in p['cdm'])}) mm" if p["cdm"] else "") + f" ({p['motivo']})"
              + ("" if ok else f": código {r} (sigue con la de antes)"))
        return None

    def _carga_antes_de_mover(self):
        """Con el brazo parado, antes de mandarle ServoJ: espera a la carga pedida y, al empezar un plan, pone la que
        mide el FR5 (lo que cuelgue de la brida). Texto mientras espera; None = puede moverse."""
        if not self._carga_activa():
            return None
        if self._carga_pendiente is not None:
            return self._esperar_carga()
        if not self._carga_al_empezar:
            return None
        ahora = time.monotonic()
        self._t_carga_empezar = self._t_carga_empezar or ahora
        kg = self.carga.mediana(0.5)
        if kg is None:                                   # aún no hay lectura quieta: espera un poco (o sigue sin ella)
            if ahora - self._t_carga_empezar < self.carga_espera_s:
                return "Midiendo la carga con el brazo quieto…"
            self._carga_al_empezar = False
            return None
        self._carga_al_empezar = False
        act = self.fr5.carga_ctrl()
        m = self.carga.medida(cdm_previo_mm=act[1] if act else None)
        cdm = m["cdm_brida_mm"] if m and m["completo"] else (act[1] if act else None)
        if m and abs(m["kg"] - kg) < 0.3:                # con varias posturas, la masa también es mejor
            kg = m["kg"]
        self._pedir_carga(kg, cdm, "al empezar")
        return self._esperar_carga() if self._carga_pendiente is not None else None

    # ── ¿tengo la herramienta? ──
    def _vision_agarre(self):
        """La cámara: False si ve la herramienta (misma clase) todavía donde estaba (se ha quedado en la mesa), True si
        la ve junto a la palma, None si no se sabe (lo normal: la tapa la mano y no se publica)."""
        ph = getattr(self.plan, "herramienta", None) or {}
        p0, clase = ph.get("agarre_mundo"), ph.get("clase")
        if p0 is None or not callable(self._ctx_paso):
            return None
        try:
            ctx = self._ctx_paso() or {}
        except Exception:
            return None
        palma = self.palma_mundo(self.ejec.q()) if self.ejec is not None else None
        for h in ctx.get("herramientas") or []:
            if h.get("tipo") != "herramienta" or h.get("T_mundo") is None or (h.get("edad_s") or 0.0) > 0.3:
                continue
            if clase is not None and h.get("clase") != clase:
                continue
            p = np.asarray(h["T_mundo"], float)[:3, 3]
            if float(np.linalg.norm(p - p0)) < 0.03:
                return False
            if palma is not None and float(np.linalg.norm(p - np.asarray(palma))) < 0.08:
                return True
        return None

    def _comprobar_herramienta(self):
        """¿La tiene? Con lo que haya: táctiles (dedos que notan el mango), carga que mide el FR5 (lo que ha subido desde
        «Medir la carga sin la herramienta», en la misma postura) y cámara. Cada uno dice sí, no o no se sabe; falla si
        la cámara la ve donde estaba o si alguno dice que no y ninguno que sí. Si la tiene, el FR5 se queda con la
        carga nueva (mano + herramienta) y su peso se guarda (pesos aprendidos, para la próxima)."""
        if self._sim():
            self._agarre_notado = True
            return None
        votos, info = {}, {}
        fz = self._fuerzas_dedos()
        if fz:
            n = sum(1 for v in fz.values() if v is not None and float(v) >= self.tactil_n)
            votos["táctiles"] = True if n >= self.herr_tactil_dedos else (False if n == 0 else None)
            info["dedos"] = n
        clase = (getattr(self.plan, "herramienta", None) or {}).get("clase")
        m = self.carga.mediana(0.5) if self.carga is not None else None
        dm = None
        if m is not None and self._carga_base_kg is not None:
            dm = m - self._carga_base_kg
            info["carga_kg"] = round(dm, 3)
            from skill_shield.autonomo.catalogo_agarre import peso_aprendido
            ref = peso_aprendido(self.ruta_pesos, clase) if clase else None
            if dm >= self.agarre_carga_min_kg:
                votos["carga"] = True
            elif ref is not None and ref >= 2 * self.agarre_carga_min_kg and dm < 0.4 * ref:
                votos["carga"] = False                   # pesa (lo ha medido otras veces) y ahora no sube
        v = self._vision_agarre()
        if v is not None:
            votos["cámara"] = v
        si = [k for k, x in votos.items() if x is True]
        no = [k for k, x in votos.items() if x is False]
        ok = votos.get("cámara") is not False and not (no and not si)
        self._registrar("agarre", ok=ok, herramienta=True, clase=clase, votos=votos, **info)
        if not ok:
            return "No la tengo (" + ", ".join(f"{k}: {'sí' if x else 'no'}" for k, x in votos.items()
                                               if x is not None) + ")"
        print(f"✋ Tarea: la tengo ({', '.join(si) or 'sin forma de comprobarlo'}"
              + (f"; pesa {dm:.2f} kg según el FR5" if dm is not None else "") + ").")
        self._agarre_notado, self._t_sin_pelota = True, 0.0
        if dm is not None and dm >= self.agarre_carga_min_kg:
            if clase:
                from skill_shield.autonomo.catalogo_agarre import guardar_peso
                guardar_peso(self.ruta_pesos, clase, dm)
            self._poner_carga_herramienta(m, dm)
        return None

    def _poner_carga_herramienta(self, kg_total, dm):
        """La carga con la herramienta cogida: la masa, la que mide el FR5; el centro de masas, el de la mano y el de
        la herramienta (de su forma, en la mano) pesados con lo que mide el FR5 de cada una."""
        from skill_shield.hardware.carga_fr5 import D6_BRIDA_M
        c_t = (getattr(self.plan, "herramienta", None) or {}).get("cdm_w3")
        sin = self._carga_sin_herr
        cdm = None
        if c_t is not None and sin is not None and sin[1] is not None:
            c_t_mm = (np.asarray(c_t, float) - np.array([0.0, 0.0, D6_BRIDA_M])) * 1000.0
            m_h = max(float(kg_total) - float(dm), 0.0)
            cdm = ((m_h * np.asarray(sin[1], float) + float(dm) * c_t_mm) / max(float(kg_total), 1e-6)).tolist()
        self._pedir_carga(float(kg_total), cdm, "con la herramienta")

    def _cortar_acercamiento(self, motivo):
        """Acercándose al mango, un dedo (o la palma) lo ha tocado: se acaba el acercamiento AHÍ (cierra donde está) y
        la subida/retirada sale de ese mismo sitio."""
        pz = getattr(self.plan, "agarre", None)
        hechas = self.ejec.cortar_aqui()
        if hechas is None or pz is None:
            return
        if pz.get("subir_es_vuelta"):
            self.ejec.cambiar_tramo(pz["i_subir"], hechas[::-1])
            if pz.get("i_dejarla") is not None:
                self.ejec.cambiar_tramo(pz["i_dejarla"], hechas)
        self._fase_vigilada = None
        self._registrar("toque_al_acercarse", motivo=motivo)
        print(f"✋ Tarea: {motivo}: cierro aquí.")

    # ── servos de la mano con la herramienta cogida ──
    def _vigilar_servos(self):
        """Texto si algún servo de la mano llega a servo_temp_max (°C) o tiene un error de hardware; None si bien.
        Se lee como mucho cada segundo."""
        m = self.mano_activa
        ahora = time.monotonic()
        if m is None or not hasattr(m, "salud") or ahora - self._t_servos < 1.0:
            return None
        self._t_servos = ahora
        s = m.salud()
        if not s:
            return None
        if s.get("temp_max") is not None and s["temp_max"] >= self.servo_temp_max:
            return f"un servo de la mano está a {s['temp_max']:.0f} °C (máx. {self.servo_temp_max:.0f} °C)"
        if s.get("errores_hw"):
            return f"error de hardware en los servos {s['errores_hw']} de la mano"
        return None

    def _dejar_donde_estaba(self, motivo):
        """Seguridad: con la herramienta cogida, los servos se calientan (o fallan). Se vuelve por donde ha venido hasta
        donde la cogió (todo lo recorrido desde que la cogió, al revés: ya se comprobó con ella en la mano), se suelta y
        se retira. La tarea acaba en error."""
        pz = getattr(self.plan, "agarre", None)
        if pz is None or self.ejec is None:
            self._error(f"Seguridad: {motivo}. No sé dónde dejarla: suéltala a mano.")
            return None
        q = self.ejec.q()
        recorrido = [f.qs for f in self.plan.fases[pz["i_cerrar"] + 1:self.ejec.i + 1] if f.qs is not None]
        camino = np.vstack(recorrido) if recorrido else q[None]
        k = int(np.argmin(np.max(np.abs(camino - q), axis=1)))
        vuelta = np.vstack([q[None], camino[:k + 1][::-1]])
        if len(vuelta) < 2:
            vuelta = np.vstack([q, q])
        bajada = np.asarray(self.plan.fases[pz["i_bajar"]].qs, float)
        fases = [Fase("Volver a donde la cogí", vuelta), Fase("Soltarla", mano=pz.get("k_abierta", "abierta")),
                 Fase("Carga sin la herramienta", dur=0.05, comprobar="carga_soltada"), Fase("Retirarse", bajada[::-1])]
        for f in fases:
            if f.qs is not None and hasattr(self._planificador, "_recta_lenta"):
                self._planificador._recta_lenta(f, llegada=False)
        plan = Plan(q, fases, nombre="dejarla donde estaba")
        plan.posturas = dict(getattr(self.plan, "posturas", None) or {})
        plan.motivo_seguridad = motivo
        mano0 = self.ejec.mano()
        self.plan, self.ejec = plan, self._nuevo_ejecutor(plan, mano0)
        self._carga_al_empezar = False                   # no se para a medir: se suelta ya
        self._soltando, self._comprobada, self._fase_vigilada = True, None, None
        self._hist_cmd.clear()
        self.texto = f"Seguridad: {motivo}. La dejo donde la cogí y la suelto."
        self._registrar("seguridad_servos", motivo=motivo)
        print(f"🌡️  Tarea: {self.texto}")
        return self._q_gemelo()

    def _caida_pelota(self, dt):
        """Llevando la pelota (los táctiles la notaron al cogerla): si ningún dedo nota más de caida_n
        durante caida_s, se ha caído. Texto o None. Sin táctiles no se mira."""
        if self.tactil is None or self._sim():
            return None
        try:
            e = self.tactil() or {}
        except Exception:
            e = {}
        if e.get("estado") != "ok" or not e.get("dedos"):
            self._t_sin_pelota = 0.0
            return None
        if any((d.get("fz") or 0.0) >= self.caida_n for d in e["dedos"]):
            self._t_sin_pelota = 0.0
            return None
        self._t_sin_pelota += float(dt)
        if self._t_sin_pelota < self.caida_s:
            return None
        self._agarre_notado = False
        self._registrar("caida", fase=self.ejec.fase.nombre if self.ejec is not None and self.ejec.fase else None)
        return "Se me ha caído la pelota (los táctiles ya no la notan)"

    def _replanificar(self, motivo, contexto):
        """Parar donde está y volver a planificar con lo que ve AHORA la cámara (la pelota se ha movido o
        se ha caído): cuenta como reintento (hasta reintentos_max) y sigue sola con el pedal. Si el brazo le tapa la
        mesa a la cámara, primero se aparta a mirar (como en los reintentos del agarre)."""
        if self._reintentos >= self.reintentos_max:
            self._error(motivo + (": tarea parada." if self._reintentos == 0 else
                                  f" (tras {self._reintentos} reintentos): tarea parada."))
            return None
        self._reintentos += 1
        self._registrar("reintento", n=self._reintentos, motivo=motivo)
        self._guardar_caja_negra(f"reintento {self._reintentos}: {motivo}")
        self._parar_fr5()
        q = self.ejec.q() if self.ejec is not None else None
        sim = self._sim()
        self.ejec, self.plan, self._hilo_afinar = None, None, None
        self._conservar_inicio = True
        self.estado = "terminada"
        try:
            ctx = contexto() if callable(contexto) else contexto
        except Exception:
            ctx = None
        if not ctx:
            self._error(motivo + ": no puedo volver a mirar la mesa: tarea parada.")
            return None
        print(f"🔁 Tarea: {motivo}: vuelvo a planificar ({self._reintentos}/{self.reintentos_max}).")
        self._pedir_plan(ctx, volver=False, mirar=True, reintento=True, nuevo_intento=False,
                         q_desde=q if sim else None)
        if self.estado == "planificando":
            self.texto = f"{motivo}: vuelvo a planificar ({self._reintentos}/{self.reintentos_max})…"
        return q if sim else None

    # ── escena fija automática ──
    def _puede_escanear(self):
        """¿Escanear la escena fija sola tras un plan fallido? Solo para la tarea (no «volver»), una vez por intento y
        si ahora no hay escena fija (si la hay y aun así no sale, escanear otra vez no arregla nada)."""
        d = self._datos_plan or {}
        if not self.fija_auto or self._escaneo_hecho or d.get("volver") or not d.get("T"):
            return False
        pl = self._planificador
        esc = getattr(pl, "escena", None)
        if esc is None:
            return False
        try:
            esc.actualizar()
        except Exception:
            pass
        return not (esc.cajas or len(esc.voxeles))

    def _lanzar_escaneo(self, motivo):
        d = self._datos_plan or {}
        self._escaneo_hecho = True
        self._escaneo_n += 1
        # lo que NO es escena fija: el objetivo y los sitios (pelota, marcadores), con margen
        excl = [[round(float(v), 3) for v in np.asarray(c, float)] + [round(float(rr) + 0.03, 3)]
                for c, rr in (d.get("excluir") or ())][:60]
        excl += [[round(float(v), 3) for v in np.asarray(T, float)[:3, 3]] + [0.10] for T in (d.get("T") or ())]
        if _g(self.cfg, "AUTONOMO_ESCENA_FIJA_AUTO_EXCLUIR_TODO", True):
            excl += self._zonas_objetos_vistos()         # y todo lo que ven ahora las dos cámaras
        self.peticion_escaneo = dict(id=f"tarea-{id(self) % 1000}-{self._escaneo_n}", t=time.monotonic(), excluir=excl)
        esc = self._planificador.escena
        self._escaneo_version = esc.version
        self._escaneo_hasta = time.monotonic() + self.fija_escaneo_s + 20.0
        self._escaneo_motivo = str(motivo)
        self.estado = "escaneando"
        self.texto = (f"Sin escena fija no sale el plan: la escaneo yo (~{self.fija_escaneo_s:.0f} s, que no se mueva "
                      "nada delante de la cámara) y vuelvo a planificar…")
        print(f"🧱 Tarea: {self.texto} (motivo: {str(motivo)[:160]})")
        self._registrar("escena_fija", accion="escanear", motivo=str(motivo)[:300])

    def _zonas_objetos_vistos(self, max_n=90):
        """[[x, y, z, radio]] de TODO lo que ven ahora las dos cámaras (pelotas, herramientas del YOLO y de
        marcadores, marcadores), con 3 cm de margen, para que el escaneo automático de la escena fija no se lo quede.
        Antes solo se quitaban el objetivo y los marcadores de la tarea: lo demás que hubiera en la mesa (una
        herramienta al lado de la pelota) podía quedarse como un mueble, un obstáculo fijo hasta reiniciar. Las
        herramientas, con su caja entera (no solo alrededor del agarre)."""
        ctx = self._ctx_paso
        try:
            ctx = ctx() if callable(ctx) else ctx
        except Exception:
            ctx = None
        if not isinstance(ctx, dict):
            return []
        out = []
        for lista, tc in ((ctx.get("herramientas"), ctx.get("T_mundo_cam")),
                          (ctx.get("herramientas_a"), ctx.get("T_mundo_cam_a"))):
            for h in lista or ():
                try:
                    if not isinstance(h, dict) or h.get("T_mundo") is None:
                        continue
                    if h.get("tipo") != "pelota" and h.get("caja") is not None:
                        T = h.get("T_caja_mundo") if h.get("T_caja_mundo") is not None else h["T_mundo"]
                        zonas = [(np.asarray(T, float)[:3, 3],
                                  float(np.linalg.norm(np.asarray(h["caja"], float).reshape(3))))]
                    else:
                        zonas = zona_excluida(h, None if tc is None else np.asarray(tc, float), self.cfg)
                    out += [[round(float(v), 3) for v in np.asarray(c, float)[:3]] + [round(float(rr) + 0.03, 3)]
                            for c, rr in zonas]
                except (TypeError, ValueError, KeyError, IndexError):
                    continue
        return out[:max_n]

    def _esperar_escaneo(self, contexto):
        esc = self._planificador.escena if self._planificador is not None else None
        hecho = False
        if esc is not None:
            try:
                esc.actualizar()
            except Exception:
                pass
            hecho = esc.version != self._escaneo_version and bool(esc.cajas or len(esc.voxeles))
        if hecho:
            print(f"🧱 Tarea: escena fija escaneada ({len(esc.cajas)} cajas): vuelvo a planificar.")
            self._registrar("escena_fija", accion="escaneada", cajas=len(esc.cajas))
            self.estado = "terminada"
            try:
                ctx = contexto() if callable(contexto) else contexto
            except Exception:
                ctx = None
            if not ctx:
                return self._error("Escena fija escaneada, pero no puedo volver a mirar la mesa: pulsa «Planificar».")
            self._pedir_plan(ctx, volver=False, nuevo_intento=False)
            if self.estado == "planificando":
                self.texto = "Escena fija escaneada: vuelvo a planificar…"
            return None
        if time.monotonic() > (self._escaneo_hasta or 0.0):
            return self._error("El escaneo automático de la escena fija no ha guardado nada (¿la cámara de cabeza "
                               "funciona?). Sin ella: " + self._escaneo_motivo)
        quedan = max(0.0, (self._escaneo_hasta or 0.0) - 20.0 - time.monotonic())
        self.texto = (f"Sin escena fija no sale el plan: la escaneo yo ({quedan:.0f} s; que no se mueva nada delante "
                      "de la cámara) y vuelvo a planificar…" if quedan > 0 else
                      "Ajustando la escena fija escaneada…")
        return None

    def _comprobar(self, que):
        """None si todo bien; texto del fallo si no. Sin táctiles (o en simulacro) no se para.
        Herramientas: carga_base (quieto, sin ella: lo que mide el FR5), carga_reiniciar (ya la lleva: que el FR5
        vuelva a medir), agarre_herr (¿la tiene?) y carga_soltada (la ha dejado)."""
        if que == "carga_base":
            self._carga_base_kg = self.carga.mediana(0.5) if self.carga is not None and not self._sim() else None
            c = self.fr5.carga_ctrl() if self.fr5 is not None and hasattr(self.fr5, "carga_ctrl") else None
            if self._carga_base_kg is not None:
                self._carga_sin_herr = (self._carga_base_kg, c[1] if c else None)
            return None
        if que == "carga_reiniciar":
            if self.carga is not None:
                self.carga.reiniciar()
            return None
        if que == "agarre_herr":
            return self._comprobar_herramienta()
        if que == "carga_soltada":
            self._agarre_notado = False
            if self.carga is not None:
                self.carga.reiniciar()
            if self._carga_sin_herr is not None:
                self._pedir_carga(*self._carga_sin_herr, "al soltarla")
            return None
        if que != "agarre" or self._sim() or self.tactil is None:
            return None
        try:
            e = self.tactil() or {}
        except Exception:
            e = {}
        if e.get("estado") != "ok" or not e.get("dedos"):
            print("⚠️  Tarea: sin táctiles, no se comprueba si se ha cogido la pelota.")
            self._registrar("agarre", ok=None, motivo="sin táctiles")
            return None
        n = sum(1 for d in e["dedos"] if (d.get("fz") or 0.0) >= self.tactil_n)
        self._registrar("agarre", ok=n >= self.tactil_dedos, dedos=n,
                        fuerzas=[round(float(d.get("fz") or 0.0), 2) for d in e["dedos"]])
        if n < self.tactil_dedos:
            return f"No noto la pelota en los dedos (solo {n} con más de {self.tactil_n:g} N)"
        print(f"✋ Tarea: pelota cogida ({n} dedos la notan).")
        self._agarre_notado, self._t_sin_pelota = True, 0.0
        return None

    # ── afinar (en un hilo) ──
    def _lanzar_afinar(self, contexto):
        """Al acabar la parada de «Afinar con la cámara». Con afinar_en_hilo, el cálculo va en otro hilo y el
        robot espera quieto (paso() lo aplica al acabar); si no, aquí mismo. Texto si hay que parar."""
        if not self.afinar_en_hilo:
            return self._aplicar_afinado(self._calcular_afinado(contexto))
        self._res_afinar = None

        def _hilo():
            try:
                self._res_afinar = self._calcular_afinado(contexto)
            except Exception as e:                       # un fallo al afinar no para la tarea: sigue con el plan
                import traceback
                traceback.print_exc()
                print(f"⚠️  Tarea: fallo al afinar ({e}): sigo con el plan.")
                self._res_afinar = None
        h = threading.Thread(target=_hilo, daemon=True, name="Tarea-afinar")
        h.ejec = self.ejec                               # si entretanto se cancela, el resultado no vale
        self._hilo_afinar = h
        h.start()
        return None

    def _aplicar_afinado(self, res):
        """res de _calcular_afinado: None (sigue con el plan), ("error", texto) o ("bajada", qs, c2, n, recolocado)."""
        if res is None or self.ejec is None or self.plan is None:
            return None
        if res[0] == "error":
            return res[1]
        if res[0] == "replanificar":                     # se ha movido de verdad: plan nuevo
            self._registrar("pelota_movida", cuando="al afinar", motivo=res[1])
            self._replanificar(res[1], self._ctx_paso)
            return None
        _, qs, c2, n, recolocado = res
        pz = self.plan.pelota
        self.ejec.cambiar_tramo(pz["i_bajar"], qs)
        self.ejec.cambiar_tramo(pz["i_subir"], qs[::-1])
        dc = np.asarray(c2, float) - pz["c"]
        pz["c"] = np.asarray(c2, float)
        self.afinado_cm = round(n * 100, 1)
        self._registrar("afinado", cm=self.afinado_cm, recolocado=bool(recolocado), fuente=self.afinado_fuente,
                        desplazamiento_cm=[round(100 * float(v), 1) for v in dc])
        if recolocado:
            print(f"🎯 Tarea: afinado sin verla: con la corrección de la cámara junto al brazo, la pelota está "
                  f"{n * 100:.1f} cm desplazada (x, y, z: {', '.join(f'{100 * v:+.1f}' for v in dc)} cm) → bajada corregida.")
        else:
            print(f"🎯 Tarea: afinado con la {'cámara A' if self.afinado_fuente == 'a' else 'cámara de cabeza'}: la "
                  f"pelota estaba {n * 100:.1f} cm desplazada → bajada corregida.")
        return None

    def _calcular_afinado(self, contexto):
        """Encima de la pelota y con el brazo quieto: la cámara ha vuelto a medir la pelota. Si está
        en otro sitio que al planificar, se rehace la bajada hacia donde está de verdad.
        Devuelve None (sigue con el plan), ("error", texto) o ("bajada", qs, c2, n, recolocado). No toca el
        Ejecutor (puede ir en otro hilo)."""
        pz = getattr(self.plan, "pelota", None)
        if pz is None or self._planificador is None:
            return None
        # si el propio brazo tapa la pelota a la cámara (con la cámara detrás del robot, el antebrazo
        # suele quedar justo delante al pararse encima), lo que mide ahora no vale: se sigue con el plan
        self.afinado_tapada = None
        self.afinado_recolocado_cm = None
        try:
            ctx = contexto() if callable(contexto) else (contexto or {})
        except Exception:
            ctx = {}
        ctx = ctx or {}
        q_aqui = self.ejec.q() if self.ejec is not None else None
        self.afinado_fuente = None
        # primero, la cámara A: está cerca y mira desde otro lado (el antebrazo no suele taparle la pelota)
        if self.cam_a and self.cam_a_afinar:
            res_a = self._afinar_con_a(pz, ctx, q_aqui)
            if res_a != "sin_a":
                self.afinado_fuente = "a"
                return res_a
            if (self.cam_a_obligatoria or self.cam_a_muneca) and self._fuente_plan == "a":
                return None                 # la cabeza no recoloca una pelota medida con la A (de cerca, en la muñeca)
        f = None
        if q_aqui is not None and hasattr(self._planificador, "fraccion_tapada"):
            try:
                f = self._planificador.fraccion_tapada(q_aqui, pz["c"], pz["r"])
            except Exception as e:
                print(f"⚠️  Tarea: no puedo mirar si el brazo tapa la pelota: {e}")
        if f is not None:
            self.afinado_tapada = round(f, 2)
            if f > self.afinar_tapada_max:
                print(f"⚠️  Tarea: al afinar, el brazo tapa el {100 * f:.0f} % de la pelota a la cámara: no me fío "
                      "de lo que mide ahora.")
                return self._recolocar(pz, ctx)
        pelotas = [h for h in (ctx.get("herramientas") or []) if h.get("tipo") == "pelota" and h.get("T_mundo")
                   is not None and (h.get("edad_s") or 0.0) <= 0.5]
        h = next((h for h in pelotas if h.get("id") == self._pelota_id), None)
        if h is None and pelotas:                       # perdió el seguimiento: la más cercana…
            h = min(pelotas, key=lambda h: np.linalg.norm(np.asarray(h["T_mundo"])[:3, 3] - pz["c"]))
            if np.linalg.norm(np.asarray(h["T_mundo"])[:3, 3] - pz["c"]) > self.afinar_max:
                h = None                                # …si está cerca: lejos es OTRA cosa roja
        if h is None:
            print("⚠️  Tarea: al afinar no veo la pelota (¿la tapa la mano?).")
            return self._recolocar(pz, ctx)
        self.afinado_fuente = "cabeza"
        T_h = self._corregir_pelota(np.asarray(h["T_mundo"], float), ctx.get("T_mundo_cam"))
        return self._bajada_afinada(pz, T_h, h.get("apoyo_z"), ctx.get("T_mundo_cam"))

    def _bajada_afinada(self, pz, T_h, apoyo_z, T_mundo_cam, quien="la cámara"):
        """(sale de _calcular_afinado) La pelota medida ahora (T_h, ya corregida) apoyada en la mesa por el
        rayo de la cámara que la midió → None (está donde se planificó), ("error", …) o ("bajada", …)."""
        with self._lock_pl:
            c2 = self._planificador.apoyar(T_h, 2 * pz["r"], apoyo_z,
                                           **({"T_mundo_cam": T_mundo_cam} if T_mundo_cam is not None
                                              and _acepta(self._planificador.apoyar, "T_mundo_cam") else {}))[:3, 3]
        n = float(np.linalg.norm(c2 - pz["c"]))
        if n < self.afinar_min:
            print(f"🎯 Tarea: afinado con {quien}: la pelota está donde se planificó ({n * 100:.1f} cm).")
            return None
        if n > self.afinar_max:
            # antes se paraba la tarea: ahora se vuelve a planificar sola (cuenta como reintento)
            return ("replanificar", f"La pelota está a {n * 100:.0f} cm de donde estaba al planificar (se ha movido)")
        try:
            with self._lock_pl:
                qs = self._planificador.rehacer_bajada(self.plan, c2)
        except ErrorPlan as e:
            return ("error", f"Al afinar (la pelota está {n * 100:.1f} cm desplazada) no puedo rehacer la bajada: {e}")
        return ("bajada", qs, c2, n, False)

    def _mirar_con_la_muneca(self, herr, pelota):
        """Si hay que acercarse a mirar 'herr' con la cámara de la muñeca antes de planificar: dict(c, r, T_brida_cam,
        dist, dur) para el planificador (plan_mirar_muneca) o None. Solo si la A va en la muñeca, está calibrada y no
        lo ha medido ya (pelotas y herramientas del YOLO: lo que la tarea mide con la A), con el FR5 real (en el
        simulacro el robot no se mueve y la cámara seguiría viendo lo mismo) y una vez por objetivo e intento."""
        if herr is None or not (self.cam_a_muneca and self.mirar_muneca) or self._sim():
            return None
        if pelota:
            if self._fuente_plan == "a":
                return None
        elif herr.get("fuente") != "yolo" or self._fuente_herr == "a" or not self.cam_a_herr:
            return None
        clave = (herr.get("tipo"), herr.get("id"))
        if clave in self._mirado_muneca:
            return None
        Tbc = self._T_brida_cam_muneca()
        if Tbc is None:
            if not self._aviso_muneca_sin_calibrar:
                self._aviso_muneca_sin_calibrar = True
                print("📷 Tarea: la cámara de la muñeca no está calibrada (calibraciones/calibrar_camara_robot.py "
                      "--camara muneca): no me acerco a mirar, planifico con la de cabeza.")
            return None
        self._mirado_muneca.add(clave)
        if pelota:
            c = np.asarray(herr["T_mundo"], float)[:3, 3]
            r = float(herr.get("diametro_m") or 0.07) / 2.0
        else:
            T_c = herr.get("T_caja_mundo") if herr.get("T_caja_mundo") is not None else herr.get("T_mundo")
            c = np.asarray(T_c, float)[:3, 3]
            r = min(float(max(herr.get("caja") or [0.04])), 0.10)
        self._registrar("mirar_muneca", tipo=herr.get("tipo"), centro_mundo=np.round(c, 4).tolist())
        return dict(c=c, r=r, T_brida_cam=Tbc, dist=self.mirar_muneca_dist, dur=self.mirar_muneca_s)

    def _T_brida_cam_muneca(self):
        """T_brida_cam de la cámara de la muñeca (AUTONOMO_CAM_A_MUNECA_ARCHIVO) o None si no está calibrada."""
        from skill_shield.autonomo.camara_muneca import cargar_T_brida_cam
        r = _g(self.cfg, "AUTONOMO_CAM_A_MUNECA_ARCHIVO", "calibraciones/datos/camara_muneca.json")
        r = r if os.path.isabs(r) else os.path.join(self.raiz or ".", r)
        try:
            return cargar_T_brida_cam(r, None, con_modelo=False)[0]
        except Exception:
            return None

    def _pelota_a(self, ctx, c_ref, id_pref=None, max_dif=None):
        """(pelota de la cámara A que corresponde a la que está en c_ref, T_mundo_cam de la A) o (None, None)."""
        if not self.cam_a or not ctx:
            return None, None
        T_a = ctx.get("T_mundo_cam_a")
        if T_a is None:
            return None, None
        if (ctx.get("alineacion_a") or {}).get("estado") == "desalineada":
            return None, None                            # desplazada respecto a la cabeza: no vale
        from skill_shield.autonomo.camara_a import pelota_de_a
        h = pelota_de_a(ctx.get("herramientas_a"), c_ref, self.cam_a_max_dif if max_dif is None else max_dif,
                        self.cam_a_edad, id_pref=id_pref)
        return (h, np.asarray(T_a, float)) if h is not None else (None, None)

    def _a_no_cuadra(self, ha, herr):
        """None si la pelota que mide la A puede ser la de verdad; si no, por qué. Comprueba que esté APOYADA en
        la mesa que ve la cabeza: la cabeza está en la peana del robot y se corrige sola con el brazo; la A está fija en
        la mesa y, si algo se mueve, todo lo que mide sale desplazado (el 2-dic, 6,6 cm por debajo de la mesa)."""
        apoyo = herr.get("apoyo_z")
        if apoyo is None or ha.get("T_mundo") is None:
            return None
        diam = float(ha.get("diametro_m") or herr.get("diametro_m") or 0.065)
        dz = float(np.asarray(ha["T_mundo"], float)[2, 3]) - (float(apoyo) + diam / 2.0)
        if abs(dz) <= self.cam_a_max_dz:
            return None
        return (f"la A la ve {100 * abs(dz):.1f} cm {'por debajo' if dz < 0 else 'por encima'} de donde estaría "
                f"apoyada en la mesa que ve la cabeza: la cámara A está descalibrada (¿se ha movido la peana, la mesa o "
                f"la cámara A?). Compruébala: python calibraciones/calibrar_camara_robot.py --camara a --verificar --sin")

    def _por_que_no_a(self, ctx, c_ref):
        """El motivo por el que la cámara A no vale para esta pelota (para el aviso y el registro)."""
        if not self.cam_a:
            return "la cámara A está desactivada (AUTONOMO_CAM_A)"
        if not ctx or ctx.get("T_mundo_cam_a") is None:
            return "la cámara A no está funcionando o no está calibrada"
        al = ctx.get("alineacion_a") or {}
        if al.get("estado") == "desalineada":
            return (f"la cámara A está {al['texto']}: recalíbrala (python calibraciones/calibrar_camara_robot.py "
                    "--camara a --verificar --sin, y si da error de cm, --repetir)")
        from skill_shield.autonomo.camara_a import por_que_no_pelota
        return por_que_no_pelota(ctx.get("herramientas_a"), c_ref, self.cam_a_max_dif, self.cam_a_edad)

    def _fundir_camaras(self, h_cab, h_a):
        """La herramienta medida con los puntos de LAS DOS cámaras juntos (cada una publica unos pocos en el mundo):
        dict con T_mundo, T_caja_mundo, caja, radio_mango_m, eje_mango, de_pie… o None si alguna no trae puntos."""
        P1, P2 = h_cab.get("puntos"), h_a.get("puntos")
        if not P1 or not P2:
            return None
        from skill_shield.autonomo.herramientas_yolo import ARRIBA, circulo_mango, ejes_caja, geometria
        P = np.vstack([np.asarray(P1, float), np.asarray(P2, float)]) / 1000.0
        Pm = [np.asarray(x, float) / 1000.0 for x in (h_cab.get("puntos_mango"), h_a.get("puntos_mango")) if x]
        Pm = np.vstack(Pm) if Pm else None
        try:
            g = geometria(P, Pm, np.eye(3), float(_g(self.cfg, "AUTONOMO_YOLO_DE_PIE_DEG", 35.0)))
            # con puntos de los dos lados, el corte del mango es una circunferencia: su centro y su radio
            e = np.asarray(g["eje_mango"], float)
            p_eje, g["radio"] = circulo_mango(Pm if Pm is not None and len(Pm) >= 15 else P, e)
            g["agarre"] = p_eje + float((np.asarray(g["agarre"], float) - p_eje) @ e) * e
        except Exception:
            return None
        R = ejes_caja(g["eje"], ARRIBA)
        Tw, Tc = np.eye(4), np.eye(4)
        Tw[:3, :3] = Tc[:3, :3] = R
        Tw[:3, 3], Tc[:3, 3] = g["agarre"], g["centro"]
        self._registrar("medida_herramienta", fuente="cabeza+a", n_puntos=int(len(P)),
                        n_mango=0 if Pm is None else int(len(Pm)), radio_mm=round(1000 * g["radio"], 1))
        print(f"📷 Tarea: herramienta medida con las dos cámaras juntas ({len(P)} puntos).")
        return dict(T_mundo=Tw.tolist(), T_caja_mundo=Tc.tolist(), caja=[float(v) for v in g["semi"]],
                    radio_mango_m=float(g["radio"]), largo_mango_m=float(g["largo_mango"]),
                    eje_mango=[float(v) for v in g["eje_mango"]], eje_mango_mundo=True, de_pie=bool(g["de_pie"]),
                    con_mango=bool(g["con_mango"] or h_cab.get("con_mango") or h_a.get("con_mango")))

    def _herramienta_a(self, ctx, herr):
        """(herramienta del YOLO de la cámara A que es la misma que herr, T_mundo_cam de la A) o (None, None).
        Si la cabeza ve el mango y la A no, se queda la de la cabeza (sin mango, el agarre es el centro)."""
        if not self.cam_a or not ctx:
            return None, None
        T_a = ctx.get("T_mundo_cam_a")
        if T_a is None:
            return None, None
        if (ctx.get("alineacion_a") or {}).get("estado") == "desalineada":
            return None, None                            # desplazada respecto a la cabeza: no vale
        from skill_shield.autonomo.camara_a import herramienta_de_a
        h = herramienta_de_a(ctx.get("herramientas_a"), herr, self.cam_a_herr_max_dif, self.cam_a_edad)
        if h is None or (herr.get("con_mango") and not h.get("con_mango")):
            return None, None
        return h, np.asarray(T_a, float)

    def _afinar_con_a(self, pz, ctx, q_aqui):
        """Afinar con la cámara A: "sin_a" si no la ve o el brazo se la tapa (entonces se afina con la cabeza,
        como siempre); si no, lo mismo que _calcular_afinado."""
        # (si se ha movido algo, hasta afinar_max: más lejos, _bajada_afinada para la tarea)
        h, T_a = self._pelota_a(ctx, pz["c"], id_pref=self._pelota_id_a, max_dif=self.afinar_max)
        # con la A obligatoria y la pelota medida con ella, sin la A no se afina con la cabeza
        luego = ("sigo con lo que midió al planificar" if self.cam_a_obligatoria and self._fuente_plan == "a"
                 else "afino con la de cabeza")
        if h is None:
            if ctx.get("T_mundo_cam_a") is not None:
                print(f"📷 Tarea: al afinar, la cámara A no ve la pelota: {luego}.")
            return "sin_a"
        if q_aqui is not None and _acepta(getattr(self._planificador, "fraccion_tapada", None), "T_cam"):
            try:
                f = self._planificador.fraccion_tapada(q_aqui, pz["c"], pz["r"], T_cam=T_a)
            except Exception as e:
                print(f"⚠️  Tarea: no puedo mirar si el brazo le tapa la pelota a la cámara A: {e}")
                f = None
            if f is not None and f > self.afinar_tapada_max:
                print(f"📷 Tarea: al afinar, el brazo le tapa el {100 * f:.0f} % de la pelota a la cámara A: {luego}.")
                return "sin_a"
        T_h = self._corregir_pelota(np.asarray(h["T_mundo"], float), T_a, self.corr_pelota_a)
        return self._bajada_afinada(pz, T_h, h.get("apoyo_z"), T_a, quien="la cámara A")

    def _corregir_pelota(self, T, T_mundo_cam=None, corr=None):
        """Corrección FIJA de dónde se coge la pelota, AUTONOMO_TAREA_PELOTA_CORRECCION_M = (derecha, lejos,
        arriba) en m, tal como se ve en la imagen de la cámara de cabeza (la de la web): «derecha» = hacia la
        derecha de la imagen, en horizontal; «lejos» = alejándose de la cámara, en horizontal; «arriba» = vertical.
        Si la mano la coge 1,5 cm a la DERECHA (vista en la cámara), pon derecha = -0.015.
        corr: la de otra cámara (AUTONOMO_CAM_A_PELOTA_CORRECCION_M con T_mundo_cam = la A)."""
        T = np.array(T, float)
        corr = self.corr_pelota if corr is None else np.asarray(corr, float)
        if not np.any(corr):
            return T
        Tc = T_mundo_cam if T_mundo_cam is not None else (
            getattr(self._planificador, "T_cam", None))
        if Tc is None:
            print("⚠️  Tarea: sin calibración de la cámara no puedo aplicar AUTONOMO_TAREA_PELOTA_CORRECCION_M.")
            return T
        R = np.asarray(Tc, float)[:3, :3]
        der = np.array([R[0, 0], R[1, 0], 0.0])           # x de la cámara (derecha de la imagen), en horizontal
        der /= max(float(np.linalg.norm(der)), 1e-9)
        lej = np.array([R[0, 2], R[1, 2], 0.0])           # z de la cámara (hacia donde mira), en horizontal
        lej -= der * float(lej @ der)
        lej /= max(float(np.linalg.norm(lej)), 1e-9)
        d, l, a = (float(v) for v in corr)
        T[:3, 3] += d * der + l * lej + np.array([0.0, 0.0, a])
        return T

    def _recolocar(self, pz, ctx):
        """La pelota no se ve bien ahora (la tapa el brazo): no se puede volver a medir, pero SÍ volver a
        situar lo que se midió al planificar. Con el brazo parado al lado de la pelota, la cámara corrige su
        calibración alineando la profundidad del brazo con su modelo (autocalib): esa corrección, hecha a la
        distancia de la pelota, recoge tanto el error de la calibración en esa zona como el de la profundidad del
        estéreo (que a ~0,9 m mide algún cm de más). La pelota medida al planificar, pasada a la cámara con la
        transformación de ENTONCES y vuelta al mundo con la de AHORA, queda donde está de verdad.
        (Con la autocorrección congelada durante la tarea, AUTONOMO_AUTOCALIB_CONGELAR_EN_TAREA, no cambia: se
        sigue con el plan.)
        Devuelve None (se sigue con la bajada del plan) o ("bajada", qs, c2, n, True); nunca para la tarea."""
        T_ant, T_now = self._T_cam_plan, ctx.get("T_mundo_cam") if ctx else None
        if self._fuente_plan == "a":
            # la pelota del plan la midió la cámara A: la corrección de la cabeza no tiene nada que ver
            print("   Sigo con el plan (la pelota, donde la midió la cámara A al planificar).")
            return None
        if T_ant is None or T_now is None:
            print("   Sigo con el plan (la pelota, donde se vio al planificar).")
            return None
        D = np.asarray(T_now, float) @ np.linalg.inv(T_ant)     # lo que ha cambiado la corrección desde el plan
        c2 = D[:3, :3] @ pz["c"] + D[:3, 3]
        n = float(np.linalg.norm(c2 - pz["c"]))
        self.afinado_recolocado_cm = round(n * 100, 1)
        if n < self.afinar_min:
            print(f"   La corrección de la cámara apenas ha cambiado desde el plan ({n * 100:.1f} cm): sigo con el plan.")
            return None
        if n > self.afinar_max:
            print(f"⚠️  La corrección de la cámara ha cambiado {n * 100:.0f} cm desde el plan (demasiado: no me fío): "
                  "sigo con el plan.")
            return None
        try:
            with self._lock_pl:
                qs = self._planificador.rehacer_bajada(self.plan, c2)
        except ErrorPlan as e:
            print(f"⚠️  Con la corrección de la cámara la pelota estaría {n * 100:.1f} cm desplazada, pero no puedo "
                  f"rehacer la bajada ({e}): sigo con el plan.")
            return None
        return ("bajada", qs, c2, n, True)

    def _q_gemelo(self):
        return self.ejec.q() if (self._sim() and self.ejec is not None) else None

    def _mano_lista(self):
        m = self.mano_activa
        if m is not None and m.lista:
            return True
        if m is not None:
            # ManoActiva se reconecta sola (iniciar): se espera, el brazo sigue quieto. Las manos sin
            # reconexión (p. ej. las de las pruebas) abortan la tarea con su error, como antes.
            if m.error and not getattr(m, "reconecta", False):
                self._error(m.error)
            return False
        if self.monitor is not None:
            self.monitor.cerrar()                       # suelta el puerto de la mano
        puerto = getattr(self.monitor, "puerto", None) or self.cfg.get("PUERTO_HARDWARE", "/dev/ttyUSB0")
        m = self.mano_activa = (self._fabrica_mano() if self._fabrica_mano is not None
                                else ManoActiva(puerto, reintento_s=float(_g(self.cfg, "AUTONOMO_MANO_REINTENTO_S", 2.0))))
        print("🖐️  Tarea: conectando la OrcaHand con par (se queda donde está y arranca despacio)…")
        if hasattr(m, "iniciar"):
            m.iniciar()                                 # conecta y, si se cae, se reconecta sola
        else:
            self._hilo_mano = threading.Thread(target=m.conectar, daemon=True, name="Tarea-mano")
            self._hilo_mano.start()
        return False

    # ── para la web ──
    def estado_web(self):
        e = self.ejec
        f = e.fase if e is not None else None
        avisos = list(getattr(self._planificador, "avisos", None) or []) if self.estado != "libre" else []
        return dict(estado=self.estado, texto=self.texto, simulacro=self.solo_gemelo(), avisos=avisos,
                    simulacro_config=self.simulacro, solo_gemelo=self.solo_gemelo() and not self.simulacro,
                    fuente_pelota=self._fuente_plan, afinado_fuente=self.afinado_fuente,      # cabeza / a
                    fuente_herramienta=self._fuente_herr,                                    # cabeza / a
                    reintentos=self._reintentos if self._conservar_inicio else 0,
                    fase=f.nombre if f is not None else None,
                    i=(e.i + 1) if e is not None and not e.terminado else None,
                    n=len(self.plan.fases) if self.plan is not None else None,
                    progreso=round(e.progreso(), 3) if e is not None else (1.0 if self.estado == "terminada" else 0.0),
                    vel_deg_s=round(math.degrees(self.vel), 1),
                    puede=dict(planificar=self._puede_planificar(),
                               ejecutar=self.estado == "lista",
                               cancelar=self.estado in ("planificando", "lista", "ejecutando", "pausada", "escaneando"),
                               volver=self._q_inicio is not None and self._puede_planificar()))

    @property
    def mueve(self):
        return self.estado == "ejecutando" and self._enviando

    def cerrar(self):
        self._parar_fr5()
        if self.mano_activa is not None:
            self.mano_activa.cerrar()
