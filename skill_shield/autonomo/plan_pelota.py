"""
Planificador: coger y dejar una PELOTA.

PELOTAS (planificar_pelota): «coger, apretar un poco y dejar». La mano llega desde arriba
(o algo inclinada), baja hasta rodear la pelota, cierra, aprieta un poco, afloja y comprueba con
los táctiles que la tiene (si los táctiles no funcionan, se avisa y sigue); sube, la lleva al punto
de dejada, la deja apoyada sobre el marcador, sube y vuelve. Sin punto de uso.

Mezcla de Planificador (planificador.py): usa lo común de PlanificadorBase.
"""
import math

import numpy as np

from skill_shield.teleop_fr5.cinematica import OFFSET_PALMA_ORCA, T_de

from skill_shield.autonomo.planificador_base import (
    ErrorPlan, Fase, Plan, _base_perp, _dist_poligono, _rot_eje, _unit
)


class PlanPelota:
    """Planes de las pelotas (coger desde arriba o en pinza, dejar, afinar la bajada)."""

    def _marco_arriba(self, p):
        """Marco con origen en p y z hacia arriba (la mano llega desde arriba)."""
        T = np.eye(4)
        u, w = _base_perp(np.array([0.0, 0.0, 1.0]))
        T[:3, :3] = np.column_stack([u, w, [0.0, 0.0, 1.0]])
        T[:3, 3] = p
        return T

    def _que_estorba(self, c, r):
        """Describe lo del mapa con lo que ha chocado la mano cerca de la pelota (a < 35 cm):
        a qué distancia está y cuánto se levanta sobre la mesa. Vacío si no ha chocado con nada."""
        if not self._choques:
            return ""
        V = np.asarray(self._choques, float)
        V = V[np.linalg.norm(V[:, :2] - c[:2], axis=1) < 0.35]
        if not len(V):
            return ""
        dh = np.linalg.norm(V[:, :2] - c[:2], axis=1)
        # lo alto del objeto: los vóxeles del mapa en las columnas de los choques
        C = self._C
        cerca = np.zeros(len(C), bool)
        for v in np.unique(np.round(V[:, :2] / self._res).astype(int), axis=0) * self._res:
            cerca |= np.linalg.norm(C[:, :2] - v, axis=1) < 1.5 * self._res
        alto = (float(C[cerca, 2].max()) if cerca.any() else float(V[:, 2].max())) + 0.5 * self._res - (c[2] - r)
        return (f" · lo que estorba (el mapa lo ve a unos {100 * float(np.median(dh)):.0f} cm de la pelota, "
                f"de unos {100 * max(alto, 0.0):.0f} cm de alto) no deja sitio a la mano abierta: "
                f"separa la pelota de eso o quítalo")

    def _pelota_en_mano(self, r, extra=0.0, centro=None):
        """Puntos de la pelota cogida, en el marco de wrist3 (centro a r + holgura (+ extra, si se
        coge con los dedos) delante de la palma; o en 'centro', en mano_mount: la pinza)."""
        m = self.c.fk_marcos(np.zeros(6))
        T_w_mm = np.linalg.inv(m[5]) @ m[6]                     # wrist3 → mano_mount (fijo)
        c = (OFFSET_PALMA_ORCA + np.array([-(r + self.pel_holgura + extra), 0.0, 0.0]) if centro is None
             else np.asarray(centro, float))                     # la palma mira a −X
        k = np.arange(120) + 0.5                                # puntos repartidos por la esfera
        phi, th = np.arccos(1 - 2 * k / 120), math.pi * (1 + 5 ** 0.5) * k
        S = c + r * np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
        return S @ T_w_mm[:3, :3].T + T_w_mm[:3, 3]

    def poner_mesa(self, apoyo_z, apoyo_poligono):
        """La mesa medida con un plano (altura y envolvente en planta) o None."""
        self._mesa = (None if apoyo_z is None or not apoyo_poligono or len(apoyo_poligono) < 3
                      else (float(apoyo_z), [list(map(float, v)) for v in apoyo_poligono]))

    def apoyar(self, T_pelota, diametro, apoyo_z, T_mundo_cam=None):
        """La pelota apoyada en su mesa (_apoyar_en_mesa) y,, sin otra mesa que la atraviese
        (_tapas_que_atraviesan)."""
        self._avisos_apoyo = []
        T = self._apoyar_en_mesa(T_pelota, diametro, apoyo_z, T_mundo_cam)
        if self._tapas_que_atraviesan(T[:3, 3], float(diametro) / 2.0) and (self._losas or self._zonas_actuales):
            self.zonas_apoyo(self._zonas_actuales)
        return T

    def _tapas_que_atraviesan(self, c, r):
        """Ninguna mesa puede ATRAVESAR la pelota apoyada. Si la cámara de cabeza y la A no coinciden en altura
        (el 2-dic, 3,3 cm), cada una pone su mesa (en el mapa y al escanear la escena fija) y salen dos tapas, una
        encima de otra. La pelota se apoya en la de la cámara que la midió (apoyar) y la otra la atravesaba: «bajar a
        la pelota: la mano tocaría la mesa», con la escena fija o sin ella (lo de 23-nov solo bajaba la tapa en la que
        se apoya). Una tapa con la pelota encima (dentro de su contorno o a menos de un radio) y a una altura entre
        la parte de abajo de la pelota y la de arriba no puede ser una mesa de verdad: es la misma mesa vista más
        alta. En este plan baja a la parte de abajo de la pelota; si la atraviesa más de mesa_atraviesa_max, algo está
        mal medido y no se toca. Devuelve las bajadas [(z de antes, z nueva)]."""
        if not self.mesa_no_atraviesa or not self._superficies:
            return []
        from skill_shield.autonomo.tsdf import dentro_poligono
        c, r = np.asarray(c, float), float(r)
        z_abajo, z_arriba = float(c[2]) - r, float(c[2]) + r
        ya = [float(zt) for _xy, _rb, zt, _zn in self._tapas_bajadas]       # la tapa en la que se apoya (o ya bajada)
        bajadas = []
        for z, poli in self._superficies:
            z, poli = float(z), np.asarray(poli, float).reshape(-1, 2)
            if not z_abajo + 0.005 < z < z_arriba or z - z_abajo > self.mesa_atraviesa_max or len(poli) < 3:
                continue
            if any(abs(z - zt) < 1e-6 for zt in ya):
                continue
            if not (dentro_poligono(poli, c[None, :2])[0] or _dist_poligono(poli, c[:2]) < r):
                continue
            self._tapas_bajadas.append((c[:2].copy(), r + 0.01, z, z_abajo))
            ya.append(z)
            bajadas.append((z, z_abajo))
        if bajadas:
            dz = max(z for z, _ in bajadas) - z_abajo
            print(f"🧱 Tarea: hay otra mesa {100 * dz:.1f} cm por encima de donde se apoya la pelota (z = "
                  f"{max(z for z, _ in bajadas):+.3f} frente a {z_abajo:+.3f}) que la atravesaría: es la misma mesa vista "
                  "por la otra cámara. En este plan baja a la pelota. Si pasa siempre, la cámara de cabeza y la A no "
                  "coinciden en altura: hay que arreglar la que esté mal.")
            self._avisos_apoyo.append(f"las dos cámaras ven la mesa a {100 * dz:.1f} cm de altura distinta (en este plan "
                                      "manda la que ha medido la pelota)")
        return bajadas

    def _apoyar_en_mesa(self, T_pelota, diametro, apoyo_z, T_mundo_cam=None):
        """La pelota está APOYADA en la mesa: si se ha medido la altura de la mesa (plano
        ajustado a la profundidad alrededor de la pelota, pelotas.py) y cuadra, su centro está a un radio
        por encima. Es más fiable que la altura que da el estéreo en la propia pelota (sus bordes).
        Se DESLIZA por el rayo de la cámara (no en vertical): el error del estéreo va a lo largo del
        rayo y, con la cámara mirando casi en horizontal, es sobre todo horizontal («la mano baja más lejos»).
        Subirla o bajarla dejaba ese error entero. T_mundo_cam: la cámara con la que se midió (por defecto, la
        de la última medida o la de la calibración)."""
        T = np.array(T_pelota, float)
        self._apoyo_ok = False
        r = float(diametro) / 2.0
        # si está sobre una tapa de la escena FIJA, su altura (escaneada con calma) manda
        self._cargar_fijo()
        z_fijo = self._apoyo_fijo(T[:3, 3], r) if self._tapas_fijas else None
        self._z_fijo_usado = z_fijo               # (la tapa fija ya es «suelo»: no hace falta la mesa medida)
        self._tapas_bajadas = []
        Tc = T_mundo_cam if T_mundo_cam is not None else self._T_cam_medida
        otra_camara = (Tc is not None and self.T_cam is not None
                       and not np.allclose(np.asarray(Tc, float), np.asarray(self.T_cam, float), atol=1e-6))
        if z_fijo is not None and otra_camara and self.altura_otra_camara and z_fijo + r - T[2, 3] > 0.005:
            # la pelota (cámara A) queda por DEBAJO de la tapa escaneada (cámara de cabeza): las dos cámaras
            # no coinciden en altura. La A está a ~0,5 m y la de cabeza a ~0,8-1 m: manda la A. Antes se subía la
            # pelota a la tapa: el plan salía (a veces) y la mano se quedaba ~2 cm por encima de la pelota; y si no,
            # la pelota quedaba «metida» en la tapa y no salía ningún plan.
            z_a = float(T[2, 3]) - r
            self._tapas_bajadas.append((T[:2, 3].copy(), r + 0.01, z_fijo, z_a))
            print(f"🧱 Tarea: la cámara A ve la pelota {100 * (z_fijo + r - T[2, 3]):.1f} cm más baja que la tapa fija "
                  f"(z = {z_fijo:+.3f}, de la cámara de cabeza): manda la cámara A, la tapa baja a z = {z_a:+.3f} en "
                  f"este plan. Si pasa siempre, recalibrad la cámara de cabeza y volved a escanear la escena fija.")
            self._avisos_apoyo.append(f"la cámara A ve la pelota {100 * (z_fijo + r - T[2, 3]):.1f} cm más baja que la "
                                      "tapa fija (cámara de cabeza): manda la A")
            self._apoyo_ok = True
            if self._losas or self._zonas_actuales:
                self.zonas_apoyo(self._zonas_actuales)
            return T
        if z_fijo is not None:
            if apoyo_z is None or abs(float(apoyo_z) - z_fijo) > 0.005:
                print(f"🧱 Tarea: la pelota está sobre una tapa de la escena fija: apoyo a z = {z_fijo:+.3f} m"
                      + ("" if apoyo_z is None else f" (la medida en vivo daba {float(apoyo_z):+.3f})"))
            apoyo_z = z_fijo
        if apoyo_z is None:
            return T
        dz = float(apoyo_z) + r - T[2, 3]
        if z_fijo is not None:                    # que la tapa llegue hasta debajo de la pelota
            q = self.por_rayo(T[:3, 3], float(apoyo_z) + r, T_mundo_cam)
            self._tapas_bajadas.append(((q if q is not None else T[:3, 3])[:2].copy(), r + 0.01, z_fijo, None))
        if abs(dz) <= (max(self.apoyo_tol, self.apoyo_fijo_tol) if z_fijo is not None else self.apoyo_tol):
            c = self.por_rayo(T[:3, 3], float(apoyo_z) + r, T_mundo_cam)
            T[:3, 3] = c if c is not None else T[:3, 3] + [0.0, 0.0, dz]
            self._apoyo_ok = True
        else:
            print(f"⚠️  Tarea: la mesa medida está {100 * dz:+.1f} cm de donde debería apoyar la pelota: no la uso.")
        return T

    def por_rayo(self, c, z, T_mundo_cam=None, max_desliz=0.12):
        """El punto del rayo cámara→c que está a la altura z (o None: sin cámara, rayo casi
        horizontal o haría falta deslizarlo más de max_desliz)."""
        if not self.pelota_por_rayo:
            return None
        Tc = T_mundo_cam if T_mundo_cam is not None else (
            self._T_cam_medida if self._T_cam_medida is not None else self.T_cam)
        if Tc is None:
            return None
        o, c = np.asarray(Tc, float)[:3, 3], np.asarray(c, float)
        d = c - o
        n = float(np.linalg.norm(d))
        if n < 1e-6 or abs(d[2]) / n < 0.1:               # casi horizontal: deslizar amplifica el error
            return None
        p = o + d * ((float(z) - o[2]) / d[2])
        return p if float(np.linalg.norm(p - c)) <= max_desliz else None

    def planificar_pelota(self, q0, T_pelota, diametro, T_dejada, apoyo_z=None, apoyo_poligono=None,
                          T_mundo_cam=None):
        """Coger una pelota, apretarla un poco y dejarla en el punto de dejada. Se prueban, por
        orden, varias formas de cogerla y, para cada una, de llegar:
          · rodeándola con la mano (la palma pegada a la pelota) y, si no se puede,
          · con los dedos (la palma AUTONOMO_TAREA_PELOTA_DEDOS_EXTRA más lejos: la cogen las
            yemas, deja más sitio alrededor);
          · desde arriba primero y, si no, cada vez más inclinada hasta de lado
            (AUTONOMO_TAREA_PELOTA_INCLINACION_MAX_DEG; 90 = la palma en horizontal).
        Cada tramo se comprueba con la mano en la postura que tiene en ese momento (abierta al ir
        y acercarse; cerrada y con la pelota al retirarse, llevarla y dejarla), y alrededor de la
        pelota y del sitio de dejada la mesa se trata aparte (zonas_apoyo)."""
        self._T_cam_medida = None if T_mundo_cam is None else np.asarray(T_mundo_cam, float)
        T_pelota = self.apoyar(T_pelota, diametro, apoyo_z)
        self.poner_mesa(apoyo_z if self._apoyo_ok and self._z_fijo_usado is None else None, apoyo_poligono)
        todos = {"pinza": ("en pinza", 0.0), "rodeándola": ("rodeándola", 0.0),
                 "con los dedos": ("con los dedos", self.pel_dedos)}
        modos = []
        for m in self.pel_modos:
            if m == "con los dedos" and self.pel_dedos <= 0:
                continue
            if m == "pinza" and self.pinza(diametro) is None:
                continue                                  # no cabe entre los dedos
            if m in todos:
                modos.append((m,) + todos[m])
        if not modos:
            modos = [("rodeándola", "rodeándola", 0.0)]
        errores = []
        inc_antes = self.inc_max
        self.inc_max = self.pel_inc_max
        try:
            for clave, nombre, extra in modos:
                self.inc_max = self.pinza_inc_max if (clave == "pinza" and self.pinza_arriba) else self.pel_inc_max
                try:
                    plan = self._plan_pelota(q0, T_pelota, diametro, T_dejada, extra,
                                             pinza=self.pinza(diametro) if clave == "pinza" else None)
                    plan.nombre = f"coger ({nombre}), apretar y dejar la pelota"
                    self.modo_pelota = nombre
                    return plan
                except ErrorPlan as e:
                    errores.append((nombre, str(e)))
        finally:
            self.inc_max = inc_antes
        if len(errores) == 1:
            raise ErrorPlan(errores[0][1])
        # el de la primera forma (la normal) y, resumido, que la otra tampoco
        raise ErrorPlan(errores[0][1] + " · tampoco " + " ni ".join(n for n, _ in errores[1:]))

    def pinza(self, diametro):
        """La pinza para una pelota de este diámetro, con el modelo de la mano: se cierra
        de MANO_PINZA_ABIERTA a MANO_PINZA_CERRADA (s de 0 a 1) hasta que las yemas de pulgar e
        índice quedan a 'diámetro'. Devuelve dict(s, punto (centro de la pelota en mano_mount,
        entre las dos yemas), contacto/cerrada/apretar (posturas)) o None si no cabe."""
        if self._ruta_xml is None:
            return None
        clave = round(float(diametro), 3)
        cache = self.__dict__.setdefault("_pinzas", {})
        if clave in cache:
            return cache[clave]
        from skill_shield.autonomo.choque_mano import yemas_mano
        m = self.c.fk_marcos(np.zeros(6))
        T_mm_w = np.linalg.inv(m[6]) @ m[5]                     # wrist3 → mano_mount

        def postura(s_):
            ks = set(self.pinza_ab) | set(self.pinza_ce)
            return {k: self.pinza_ab.get(k, 0.0) + s_ * (self.pinza_ce.get(k, 0.0) - self.pinza_ab.get(k, 0.0))
                    for k in ks}

        ss = np.linspace(0.0, 1.0, 21)
        gaps, mids, lineas = [], [], []
        for s_ in ss:
            y = yemas_mano(self._ruta_xml, tuple(sorted((k, round(v, 4)) for k, v in postura(s_).items())), 0.004)
            if "pulgar" not in y or "indice" not in y:
                cache[clave] = None
                return None
            t, i = (T_mm_w[:3, :3] @ y[d] + T_mm_w[:3, 3] for d in ("pulgar", "indice"))
            gaps.append(float(np.linalg.norm(t - i)))
            mids.append((t + i) / 2)
            lineas.append(i - t)
        gaps = np.array(gaps)
        objetivo = float(diametro)
        if objetivo > gaps[0] - 0.015 or objetivo < 0.02:      # más de lo que abre (con holgura) o diminuta
            cache[clave] = None
            return None
        k = int(np.nonzero(gaps <= objetivo)[0][0])              # primera s donde ya la toca
        u = (gaps[k - 1] - objetivo) / max(gaps[k - 1] - gaps[k], 1e-9)
        s_c = float(ss[k - 1] + u * (ss[k] - ss[k - 1]))
        punto = mids[k - 1] + u * (mids[k] - mids[k - 1])
        if getattr(self, "pinza_punto_brida", None) is not None:   # el medido en la mano real manda
            punto = T_mm_w[:3, :3] @ self.pinza_punto_brida + T_mm_w[:3, 3]
        linea = lineas[k - 1] + u * (lineas[k] - lineas[k - 1])    # pulgar → índice, en mano_mount
        res = dict(s=s_c, punto=punto, linea=linea, contacto=postura(s_c),
                   cerrada=postura(min(1.0, s_c + self.pinza_apriete[0])),
                   apretar=postura(min(1.0, s_c + self.pinza_apriete[1])))
        cache[clave] = res
        return res

    def T_pinza_arriba(self, T_m, ang, d, a, punto, linea):
        """Pinza DESDE ARRIBA: la mano como en T_palma (llegando por a, girada ang) y luego
        inclinada lo justo para que la línea pulgar-índice quede HORIZONTAL: los dos dedos cogen la
        pelota por los lados, a la altura de su centro (antes el pulgar iba por debajo, rozando la mesa)."""
        T = self.T_palma(T_m, ang, d, a, punto)
        R = T[:3, :3]
        lw = R @ np.asarray(linea, float)
        lw = lw / max(float(np.linalg.norm(lw)), 1e-9)
        k = np.cross(lw, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(k)) > 1e-6 and abs(lw[2]) > 1e-6:
            th = math.asin(max(-1.0, min(1.0, float(lw[2]))))
            Rk = min((_rot_eje(k, sg * th) for sg in (1.0, -1.0)), key=lambda M: abs(float((M @ lw)[2])))
            R = Rk @ R
        p_m = np.asarray(T_m, float)[:3, 3]
        return T_de(R, p_m + R[:, 0] * d - R @ np.asarray(punto, float))

    def _pose_pelota(self, T_m, d, punto, pinza):
        if pinza is not None and self.pinza_arriba and pinza.get("linea") is not None:
            return lambda a, ang: self.T_pinza_arriba(T_m, ang, d, a, punto, pinza["linea"])
        return lambda a, ang: self.T_palma(T_m, ang, d, a, punto)

    def _plan_pelota(self, q0, T_pelota, diametro, T_dejada, extra=0.0, pinza=None):
        q0 = self._empezar(q0)
        r = float(diametro) / 2.0
        d_palma = r + self.pel_holgura + extra         # centro de la pelota ↔ centro de la palma
        punto = OFFSET_PALMA_ORCA                      # el punto de la mano que va a la pelota
        if pinza is not None:                          # pinza: el centro entre las yemas, a la pelota
            d_palma, punto = 0.0, np.asarray(pinza["punto"], float)
            self._posturas["pinza_abierta"] = dict(self.pinza_ab)
            self._posturas["pinza_contacto"] = dict(pinza["contacto"])
            self._nubes = {k: v for k, v in self._nubes.items() if not str(k).startswith("pinza")}
        k_ab, k_ce, k_ap = (("pinza_abierta", "pinza_cerrada", "pinza_apretar") if pinza is not None
                            else ("pelota_abierta", "pelota_cerrada", "pelota_apretar"))
        c = np.asarray(T_pelota, float)[:3, 3]
        self._objetivo_curobo = dict(c=c.copy(), r=r)    # obstáculo para cuRobo al ir hacia ella
        # dejar: si el marcador está tumbado, la pelota encima; si está de pie (en una hoja), se
        # suelta delante de él y cae. Siempre llegando desde arriba.
        Tm_d = np.asarray(T_dejada, float)
        n_d = _unit(Tm_d[:3, 2])
        self.dejar_de_pie = bool(n_d[2] < math.cos(math.radians(45)))
        c_d = Tm_d[:3, 3] + (n_d * (r + 0.03) if self.dejar_de_pie else np.array([0.0, 0.0, r + 0.01]))
        T_p, T_d = self._marco_arriba(c), self._marco_arriba(c_d)
        # (la pelota se suelta 1 cm por encima del marcador de dejada: su «suelo» es el marcador)
        self.zonas_apoyo([(c, r + self.zona_apoyo, r), (c_d, r + self.zona_apoyo, r + 0.01, not self.dejar_de_pie)])
        elevar = self._elevar_pinza(pinza, r) if pinza is not None else 0.0
        subir = np.array([0.0, 0.0, elevar])
        if pinza is not None:
            abierta, cerrada = ("pinza_abierta", None), ("pinza_contacto",
                                                          self._pelota_en_mano(r, centro=self._bola_en_pinza(pinza, elevar)))
        else:
            abierta, cerrada = ("pelota_abierta", None), ("pelota_cerrada", self._pelota_en_mano(r, extra))

        def coger(q_l, a):
            centro = c + _unit(a) * d_palma + subir
            with self.con_mano(*abierta):
                qs = self.recta(q_l, punto, centro, "bajar a la pelota")
            with self.con_mano(*cerrada):                # al subir ya la lleva
                for q in qs[::-1]:
                    m = self.motivo(q)
                    if m:
                        raise ErrorPlan(f"subir con la pelota: {m}")
            return qs

        def dejar(q_l, a):
            centro = c_d + _unit(a) * d_palma + subir
            with self.con_mano(*cerrada):
                qs = self.recta(q_l, punto, centro, "bajar a dejarla")
            with self.con_mano(*abierta):                # ya la ha soltado
                for q in qs[::-1]:
                    m = self.motivo(q)
                    if m:
                        raise ErrorPlan(f"subir tras dejarla: {m}")
            return qs
        # encima de la pelota se para a afinar con la cámara: que el brazo no se la tape
        self._mirar_obj = (c, r) if self.afinar_s > 0 else None
        try:
            with self.con_mano(*abierta):
                ops_p, info = self._opciones(T_p, q0, self._pose_pelota(T_p, d_palma + self.pel_subida, punto, pinza),
                                             coger, todas=True)
        finally:
            self._mirar_obj = None
        if not ops_p:
            raise self._con_aviso(str(self._no_encuentro("llegar a la pelota (ni desde arriba ni de lado)", info))
                                  + self._que_estorba(c, r) + self._aviso_pinza(), c)
        inc_coger, self.inc_max = self.inc_max, self.pel_inc_max   # «desde arriba» es para COGERLA; para
        try:                                                       # soltarla (ya la lleva) vale cualquier inclinación
            with self.con_mano(*cerrada):
                ops_d, info = self._opciones(T_d, q0, self._pose_pelota(T_d, d_palma + self.pel_subida, punto, pinza),
                                             dejar, todas=True)
                if not ops_d and pinza is not None and self.pinza_arriba:
                    # soltarla con la pinza nivelada no se puede: con la mano en su orientación normal (la holgura
                    # de toda la mano con la mesa se sigue comprobando)
                    ops_d, info = self._opciones(T_d, q0, self._pose_pelota(T_d, d_palma + self.pel_subida, punto, None),
                                                 dejar, todas=True)
        finally:
            self.inc_max = inc_coger
        if not ops_d:
            raise self._con_aviso(self._no_encuentro("llevar la pelota al punto de dejada", info), c_d,
                                  "acerca el punto de dejada")
        self._choques = []                                # solo los del camino
        try:
            (p, d), (ir_p, ir_d), vuelta = self._combinar(
                q0, [("ir a la pelota", [(q, q, qs, inc) for q, qs, inc in ops_p], abierta),
                     ("ir al punto de dejada", [(q, q, qs, inc) for q, qs, inc in ops_d], cerrada)],
                mano_vuelta=abierta)
        except ErrorPlan as e:
            raise self._con_aviso(str(e) + self._que_estorba(c, r), c) from None
        self.inclinaciones = [p[3], d[3]]
        f_ir, f_bajar, f_subir = (Fase("Ir encima de la pelota", ir_p), Fase("Bajar a la pelota", p[2]),
                                  Fase("Subir con la pelota", p[2][::-1]))
        f_llevar, f_dejar, f_alejar, f_volver = (
            Fase("Ir al punto de dejada", ir_d),
            Fase("Bajar a dejarla" if not self.dejar_de_pie else "Bajar delante del marcador", d[2]),
            Fase("Subir", d[2][::-1]), Fase("Volver al inicio", vuelta))
        # los tramos rectos, a velocidad de la palma; las llegadas, despacio en los últimos cm
        for f in (f_bajar, f_dejar):
            self._recta_lenta(f, llegada=True)
        for f in (f_subir, f_alejar):
            self._recta_lenta(f, llegada=False)
        f_bajar.vigilar_tactil = True            # si un dedo toca algo al bajar: parar y reintentar
        f_subir.vigilar_carga = f_llevar.vigilar_carga = True   # si se cae al llevarla: replanificar
        # parada encima de la pelota para afinar con la cámara: con el brazo quieto y la
        # mano al lado de la pelota, la cámara corrige la calibración con el brazo y vuelve a medir
        # la pelota; si se ha movido, se rehace la bajada (Tarea._afinar)
        afinar = [Fase("Afinar con la cámara", dur=self.afinar_s, comprobar="afinar")] if self.afinar_s > 0 else []
        f_cerrar = Fase("Cerrar la mano", mano=k_ce)
        if self.cierre_tactil:
            # con táctiles: cada dedo se cierra hasta que su yema nota la pelota (como mucho hasta
            # k_max) y desde ahí se aprieta y se afloja; sin táctiles, a la postura del modelo (como antes)
            k_max = "pinza_max" if pinza is not None else k_ap
            ap = self.pinza_apriete if pinza is not None else (0.0, 0.15)
            f_cerrar.cierre_tactil = dict(destino=k_max, apretar=k_ap, aflojar=k_ce, apriete=ap[1], aflojado=ap[0],
                                          umbral_n=self.cierre_n, dur=self.cierre_s)
        fases = ([Fase("Abrir la mano", mano=k_ab), f_ir] + afinar +
                 [f_bajar,
                  f_cerrar,
                  Fase("Apretar un poco", mano=k_ap),
                  Fase("Aflojar", mano=k_ce),
                  Fase("Comprobar que la tengo", dur=0.3, comprobar="agarre"),
                  f_subir, f_llevar, f_dejar,
                  Fase("Abrir la mano (dejar)", mano=k_ab),
                  f_alejar, f_volver,
                  Fase("Mano en reposo", mano="abierta")])
        for f, chk in ((f_ir, abierta), (f_bajar, abierta), (f_subir, cerrada), (f_llevar, cerrada),
                       (f_dejar, cerrada), (f_alejar, abierta), (f_volver, abierta)):
            f.mano_chk = chk
        plan = Plan(q0, fases, nombre="coger, apretar y dejar la pelota")
        plan.pelota = dict(c=c.copy(), r=r, d_palma=d_palma, extra=extra, punto=np.asarray(punto, float).copy(),
                           i_bajar=fases.index(f_bajar), i_subir=fases.index(f_subir),
                           c_dejada=c_d.copy(), pinza=pinza is not None, elevar=float(elevar),
                           k_abierta=k_ab)
        if pinza is not None:                              # posturas que la Tarea manda a la mano
            plan.posturas = dict(pinza_abierta=dict(self.pinza_ab), pinza_cerrada=dict(pinza["cerrada"]),
                                 pinza_apretar=dict(pinza["apretar"]), pinza_max=dict(self.pinza_ce))
        return plan

    def _caida_pinza(self, pinza):
        """Cuánto baja la mano (abierta o en contacto) por debajo del punto de pinza con la mano
        llegando desde arriba (m)."""
        try:
            m = self.c.fk_marcos(np.zeros(6))
            T_mm_w = np.linalg.inv(m[6]) @ m[5]                 # wrist3 → mano_mount
            T = (self.T_pinza_arriba(np.eye(4), 0.0, 0.0, np.array([0.0, 0.0, 1.0]), pinza["punto"], pinza["linea"])
                 if self.pinza_arriba and pinza.get("linea") is not None
                 else self.T_palma(np.eye(4), 0.0, 0.0, np.array([0.0, 0.0, 1.0]), pinza["punto"]))
            R, punto = T[:3, :3], np.asarray(pinza["punto"], float)
            caida = 0.0
            for clave in ("pinza_abierta", "pinza_contacto"):
                P = self._nube_postura(clave)
                if P is None:
                    continue
                Pmm = P @ T_mm_w[:3, :3].T + T_mm_w[:3, 3]
                caida = max(caida, float(-(((Pmm - punto) @ R.T)[:, 2]).min()))
            return max(caida, 0.0)
        except Exception as e:
            print(f"⚠️  Tarea: no puedo medir cuánto bajan los dedos de la pinza ({e}).")
            return 0.0

    def _elevar_pinza(self, pinza, r):
        """La pinza coge la pelota a la altura de su centro; si la mano baja por debajo del punto de
        pinza más de lo que deja la holgura con la mesa (holgura_mesa_mano), se coge algo más arriba (como
        mucho pinza_elevar_max × r: más arriba, la pelota se escurre hacia abajo al levantarla)."""
        self._info_pinza = None
        caida = self._caida_pinza(pinza)
        hace_falta = caida + self.holgura_mesa_mano + 0.003 - r
        if hace_falta <= 0:
            return 0.0
        elevar = min(hace_falta, self.pinza_elevar_max * r)
        self._info_pinza = (caida, hace_falta, elevar)
        txt = (f"la pinza coge la pelota {100 * elevar:.1f} cm por encima de su centro (la mano baja "
               f"{100 * caida:.1f} cm por debajo del punto de pinza y hay que dejar {100 * self.holgura_mesa_mano:.0f} cm "
               f"con la mesa)")
        if hace_falta > elevar + 1e-4:
            txt += f"; harían falta {100 * hace_falta:.1f} cm (máx. {100 * elevar:.1f}): probablemente no salga"
        print(f"ℹ️  Tarea: {txt}.")
        self.avisos.append(txt)
        return elevar

    def _aviso_pinza(self):
        i = getattr(self, "_info_pinza", None)
        if not i or i[1] <= i[2] + 1e-4:
            return ""
        return (f" · la pelota es demasiado pequeña para esta pinza desde arriba: la mano baja {100 * i[0]:.1f} cm por "
                f"debajo del punto de pinza (ajustad AUTONOMO_TAREA_MANO_PINZA_* o AUTONOMO_TAREA_HOLGURA_MESA_MANO)")

    def _bola_en_pinza(self, pinza, elevar):
        """Centro de la pelota cogida en mano_mount: el punto de pinza, bajado 'elevar' en vertical
        (con la mano llegando desde arriba)."""
        punto = np.asarray(pinza["punto"], float)
        if elevar <= 0:
            return punto
        T = (self.T_pinza_arriba(np.eye(4), 0.0, 0.0, np.array([0.0, 0.0, 1.0]), punto, pinza["linea"])
             if self.pinza_arriba and pinza.get("linea") is not None
             else self.T_palma(np.eye(4), 0.0, 0.0, np.array([0.0, 0.0, 1.0]), punto))
        return punto + T[:3, :3].T @ np.array([0.0, 0.0, -float(elevar)])

    def rehacer_bajada(self, plan, c_nueva):
        """La bajada a la pelota rehecha hacia c_nueva (medida otra vez desde encima),
        desde la misma postura de encima y con la misma dirección de llegada. ErrorPlan si no se
        puede. La subida es la misma al revés."""
        pz = plan.pelota
        fb, fs = plan.fases[pz["i_bajar"]], plan.fases[pz["i_subir"]]
        Tt = self.c.fk_marcos(fb.qs[-1])[6]
        a = _unit(Tt[:3, 0])                                # dirección de llegada (+X de mano_mount)
        punto = np.asarray(pz.get("punto", OFFSET_PALMA_ORCA), float)
        centro = np.asarray(c_nueva, float) + a * pz["d_palma"] + [0.0, 0.0, float(pz.get("elevar", 0.0))]
        r = pz["r"]                                        # la zona de agarre, donde está ahora la pelota
        self.zonas_apoyo([(np.asarray(c_nueva, float), r + self.zona_apoyo, r),
                          (pz["c_dejada"], r + self.zona_apoyo, r + 0.01, not self.dejar_de_pie)])
        with self.con_mano(*fb.mano_chk):
            qs = self.recta(fb.qs[0], punto, centro, "bajar a la pelota")
        with self.con_mano(*fs.mano_chk):
            for q in qs[::-1]:
                m = self.motivo(q)
                if m:
                    raise ErrorPlan(f"subir con la pelota: {m}")
        return qs

    def _previa_pelota(self, q0, T_pelota, diametro, apoyo_z=None, apoyo_poligono=None, T_mundo_cam=None):
        """Como planificar_pelota (mismas formas de cogerla, en el mismo orden), hasta encima."""
        self._T_cam_medida = None if T_mundo_cam is None else np.asarray(T_mundo_cam, float)
        T_pelota = self.apoyar(T_pelota, diametro, apoyo_z)
        self.poner_mesa(apoyo_z if self._apoyo_ok and self._z_fijo_usado is None else None, apoyo_poligono)
        todos = {"pinza": ("en pinza", 0.0), "rodeándola": ("rodeándola", 0.0),
                 "con los dedos": ("con los dedos", self.pel_dedos)}
        modos = []
        for m in self.pel_modos:
            if m == "con los dedos" and self.pel_dedos <= 0:
                continue
            if m == "pinza" and self.pinza(diametro) is None:
                continue
            if m in todos:
                modos.append((m,) + todos[m])
        if not modos:
            modos = [("rodeándola", "rodeándola", 0.0)]
        errores = []
        inc_antes = self.inc_max
        self.inc_max = self.pel_inc_max
        try:
            for clave, nombre, extra in modos:
                self.inc_max = self.pinza_inc_max if (clave == "pinza" and self.pinza_arriba) else self.pel_inc_max
                try:
                    plan = self._previa_pelota_modo(q0, T_pelota, diametro, extra,
                                                    pinza=self.pinza(diametro) if clave == "pinza" else None)
                    plan.nombre = f"llevar la mano a la pelota ({nombre})"
                    self.modo_pelota = nombre
                    return plan
                except ErrorPlan as e:
                    errores.append((nombre, str(e)))
        finally:
            self.inc_max = inc_antes
        if len(errores) == 1:
            raise ErrorPlan(errores[0][1])
        raise ErrorPlan(errores[0][1] + " · tampoco " + " ni ".join(n for n, _ in errores[1:]))

    def _previa_pelota_modo(self, q0, T_pelota, diametro, extra=0.0, pinza=None):
        """La primera parte de _plan_pelota: ir encima, comprobando que desde ahí se puede bajar a
        cogerla y subir con ella (si no, esa postura de encima no vale)."""
        q0 = self._empezar(q0)
        r = float(diametro) / 2.0
        d_palma = r + self.pel_holgura + extra
        punto = OFFSET_PALMA_ORCA
        if pinza is not None:
            d_palma, punto = 0.0, np.asarray(pinza["punto"], float)
            self._posturas["pinza_abierta"] = dict(self.pinza_ab)
            self._posturas["pinza_contacto"] = dict(pinza["contacto"])
            self._nubes = {k: v for k, v in self._nubes.items() if not str(k).startswith("pinza")}
        k_ab = "pinza_abierta" if pinza is not None else "pelota_abierta"
        c = np.asarray(T_pelota, float)[:3, 3]
        T_p = self._marco_arriba(c)
        self.zonas_apoyo([(c, r + self.zona_apoyo, r)])
        elevar = self._elevar_pinza(pinza, r) if pinza is not None else 0.0
        if pinza is not None:
            abierta, cerrada = ("pinza_abierta", None), ("pinza_contacto",
                                                          self._pelota_en_mano(r, centro=self._bola_en_pinza(pinza, elevar)))
        else:
            abierta, cerrada = ("pelota_abierta", None), ("pelota_cerrada", self._pelota_en_mano(r, extra))

        def coger(q_l, a):
            centro = c + _unit(a) * d_palma + [0.0, 0.0, elevar]
            with self.con_mano(*abierta):
                qs = self.recta(q_l, punto, centro, "bajar a la pelota")
            with self.con_mano(*cerrada):
                for q in qs[::-1]:
                    m = self.motivo(q)
                    if m:
                        raise ErrorPlan(f"subir con la pelota: {m}")
            return qs

        self._mirar_obj = (c, r) if self.afinar_s > 0 else None
        try:
            with self.con_mano(*abierta):
                ops_p, info = self._opciones(T_p, q0, self._pose_pelota(T_p, d_palma + self.pel_subida, punto, pinza),
                                             coger, todas=True)
        finally:
            self._mirar_obj = None
        if not ops_p:
            raise self._con_aviso(str(self._no_encuentro("llegar a la pelota (ni desde arriba ni de lado)", info))
                                  + self._que_estorba(c, r), c)
        self._choques = []
        try:
            (p,), (ir_p,), _vuelta = self._combinar(
                q0, [("ir a la pelota", [(q, q, qs, inc) for q, qs, inc in ops_p], abierta)], mano_vuelta=abierta)
        except ErrorPlan as e:
            raise self._con_aviso(str(e) + self._que_estorba(c, r), c) from None
        self.inclinaciones = [p[3]]
        f_ir = Fase("Ir encima de la pelota", ir_p)
        f_ir.mano_chk = abierta
        plan = Plan(q0, [Fase("Abrir la mano", mano=k_ab), f_ir], nombre="llevar la mano a la pelota")
        plan.pelota = dict(c=c.copy(), r=r, d_palma=d_palma, extra=extra, punto=np.asarray(punto, float).copy(),
                           bajada=np.asarray(p[2], float).copy(), elevar=float(elevar))
        if pinza is not None:
            plan.posturas = dict(pinza_abierta=dict(self.pinza_ab))
        return plan
