"""
Planificador: coger, usar y dejar una HERRAMIENTA.

Mezcla de Planificador (planificador.py): usa lo común de PlanificadorBase.
"""
import math

import numpy as np

from skill_shield.teleop_fr5.cinematica import OFFSET_PALMA_ORCA

from skill_shield.autonomo.planificador_base import (
    ErrorPlan, Fase, Plan, _base_perp, _puntos_caja, _unit
)


class PlanHerramienta:
    """Planes de las herramientas (marcadores ArUco o YOLO)."""

    def planificar(self, q0, T_herr, T_uso, T_dejada, geo=None):
        """Coger, usar y dejar una herramienta. geo: su forma (dict(caja=semilados, T_caja=su centro en el
        mundo con x a lo largo de ella, punta=True si la punta es su extremo +x, como en las del YOLO)): ver
        _planificar_herramienta. Sin geo, como antes: la mano llega a T_herr con cualquier giro y la herramienta
        («destornillador virtual» de config) no cuenta en las comprobaciones."""
        if geo is not None and geo.get("caja") is not None and geo.get("T_caja") is not None:
            with self.con_limites_herramienta():
                return self._planificar_herramienta(q0, T_herr, T_uso, T_dejada, geo)
        return self._planificar_virtual(q0, T_herr, T_uso, T_dejada)

    def planificar_solo_coger(self, q0, T_herr, geo):
        """«Probar agarre»: cogerla, levantarla herr_levantar (10 cm), comprobar que la tiene y dejarla donde estaba;
        sin marcadores de uso ni de dejada. Hace falta su forma (geo, como en planificar)."""
        if geo is None or geo.get("caja") is None or geo.get("T_caja") is None:
            raise ErrorPlan("para probar el agarre hace falta la forma de la herramienta (las del YOLO la tienen)")
        with self.con_limites_herramienta():
            return self._planificar_herramienta(q0, T_herr, None, None, geo, solo_coger=True)

    def _T_de_lado(self, T_herr, q0):
        """El agarre de una herramienta DE PIE con z en horizontal, hacia el robot: la mano llega de lado (con la
        palma vertical) y no desde arriba, donde estorba la propia herramienta."""
        p = np.asarray(T_herr, float)[:3, 3]
        base = self.c.fk_marcos(np.asarray(q0, float))[0][:3, 3]
        z = np.array([base[0] - p[0], base[1] - p[1], 0.0])
        z = _unit(z) if np.linalg.norm(z) > 1e-6 else np.array([-1.0, 0.0, 0.0])
        x = np.array([0.0, 0.0, 1.0])
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = p
        return T

    @staticmethod
    def _radio_mango(geo, cat):
        """Radio del mango: el del catálogo o, si no, el que mide la cámara (None si ninguno)."""
        d_m = cat.get("diametro_mango_m")
        r = float(d_m) / 2.0 if d_m else geo.get("radio")
        return float(r) if r else None

    def _d_palma_herr(self, geo, cat):
        """Palma ↔ punto de agarre (en el eje del mango) al cogerla. Agarre de verdad: radio del mango (el del
        catálogo o el que mide la cámara) + del centro de la palma a su cara + holgura (1-2 cm). Sin radio, o con
        el agarre de antes, AUTONOMO_TAREA_DIST_AGARRE (10 cm: la mano no llega a rodear el mango)."""
        if self.herr_dist_palma is not None:
            return self.herr_dist_palma
        r = self._radio_mango(geo, cat)
        if not self.herr_agarre_real or not r:
            return self.d_agarre
        return float(r) + self.palma_cara + float(cat.get("holgura_m") if cat.get("holgura_m") is not None
                                                  else self.herr_holgura_palma)

    def _consejo_mango(self, p, eje):
        """Si el mango apunta casi hacia el robot (o hacia fuera), qué hacer: para cruzarlo, la mano tiene que ir de
        lado y, lejos del hombro, la muñeca no llega (9-dic: a 0,94 m, solo salía girando la herramienta 45-90°)."""
        h = self.c.fk_marcos(np.zeros(6))[1][:3, 3]
        r, e = np.asarray(p, float)[:2] - h[:2], np.asarray(eje, float)[:2]
        if np.linalg.norm(r) < 0.05 or np.linalg.norm(e) < 1e-6:
            return ""
        ang = math.degrees(math.acos(min(1.0, abs(float(r @ e)) / float(np.linalg.norm(r) * np.linalg.norm(e)))))
        if ang >= 30.0:
            return ""
        return (f" · El mango apunta casi hacia el robot ({ang:.0f}° de la línea hombro → herramienta, a "
                f"{np.linalg.norm(np.asarray(p, float) - h):.2f} m del hombro): para cruzarlo la mano tiene que ir de "
                "lado y la muñeca no llega. Gira la herramienta para que el mango quede de través al robot")

    def _holguras_agarre_real(self):
        """(mano cerrada, mano en preagarre): holgura de la mano con la mesa en los tramos rectos junto a la herramienta
        apoyada (acercarse, retirarse con ella, bajar a dejarla y retirarse tras soltarla). Con la palma a 1-2 cm del
        mango, el pulgar del preagarre y el borde de la palma quedan a ~radio + 0,8 cm de la mesa: ahí,
        HERRAMIENTA_HOLGURA_MESA_MANO en vez de los 2 cm de la pelota (con ellos no salía ninguna herramienta
        tumbada). Cerrada, los dedos rodean el mango hasta la mesa: pueden tocarla, como la herramienta apoyada."""
        return -2.0 * self.margen_suave, self.herr_holgura_mesa_mano

    def _planificar_virtual(self, q0, T_herr, T_uso, T_dejada):
        self._objetivo_curobo = None                       # herramientas: de momento, sin objetivo en cuRobo
        q0 = self._empezar(q0)
        ops_h = [(q, q, qs, inc) for q, qs, inc in self.opciones_palma(T_herr, q0, "la herramienta")]
        ops_u = [(q, ciclo[-1].qs[-1], ciclo, inc) for q, ciclo, inc in self.opciones_uso(T_uso, q0)]
        ops_d = [(q, q, qs, inc) for q, qs, inc in self.opciones_palma(T_dejada, q0, "el punto de dejada")]
        (h, u, d), (ir_h, ir_u, ir_d), vuelta = self._combinar(
            q0, [("ir a la herramienta", ops_h), ("ir al punto de uso", ops_u), ("ir al punto de dejada", ops_d)])
        self.inclinaciones = [h[3], u[3], d[3]]
        fases = [Fase("Abrir la mano", mano="abierta"),
                 Fase("Ir a la herramienta", ir_h),
                 Fase("Acercar la mano", h[2]),
                 Fase("Cerrar la mano (coger)", mano="agarre"),
                 Fase("Retirarse con la herramienta", h[2][::-1]),
                 Fase("Ir al punto de uso", ir_u)] + list(u[2]) + [
                 Fase("Ir al punto de dejada", ir_d),
                 Fase("Acercar la mano", d[2]),
                 Fase("Abrir la mano (dejar)", mano="abierta"),
                 Fase("Retirarse", d[2][::-1]),
                 Fase("Volver al inicio", vuelta)]
        for f in fases:                                   # tramos rectos a velocidad de la palma
            if f.qs is not None and f.nombre.startswith(("Acercar", "Retirarse", "Alejar")):
                self._recta_lenta(f, llegada=f.nombre.startswith("Acercar"))
        return Plan(q0, fases)

    # ── herramientas de forma conocida ──
    def _angulos_cruzando(self, eje, giro_max=None, giro_min=None):
        """Giros de la mano (alrededor de la dirección de llegada a, como en T_palma) con los dedos CRUZANDO el eje de
        la herramienta, que es como se coge un mango, hasta herr_giro_max a cada lado (de 10 en 10°), con la cabeza
        de la herramienta hacia el índice (+Z de mano_mount) y al revés. Si el eje va casi a lo largo de la llegada
        (la herramienta de pie y la mano desde arriba), todas las vueltas.
        giro_max: hasta dónde (rad; None: herr_giro_max). giro_min: solo los de más de esto (la pasada de reserva no
        repite los de la primera)."""
        x = _unit(eje)
        paso = math.radians(10.0)
        n = int((self.herr_giro_max if giro_max is None else giro_max) / paso + 1e-9)
        k0 = 1 if giro_min is None else int(giro_min / paso + 1e-9) + 1
        desv = ([0.0] if giro_min is None else []) + [s_ * k * paso for k in range(k0, n + 1) for s_ in (1.0, -1.0)]

        def angulos(a):
            a = _unit(a)
            xp = x - (x @ a) * a
            if float(np.linalg.norm(xp)) < 0.3:
                return self._vueltas() if giro_min is None else []
            u, w = _base_perp(a)
            f = _unit(np.cross(xp, a))                    # dedos ⟂ eje y a × f = +eje: la cabeza hacia el índice
            ang0 = math.atan2(float(f @ w), float(f @ u))
            return [ang0 + d for d in desv] + [ang0 + math.pi + d for d in desv]
        return angulos

    def _en_wrist3(self, P, q):
        """Puntos del mundo → marco de wrist3 con el brazo en q (lo que lleva la mano, cogido en q)."""
        T = self.c.fk_marcos(np.asarray(q, float))[5]
        return (np.asarray(P, float) - T[:3, 3]) @ T[:3, :3]

    def _punta_en_mano(self, Tc, semi, q):
        """(punta, eje) de la herramienta cogida en q, en el marco de mano_mount: su extremo +x y su eje x."""
        T = self.c.fk_marcos(np.asarray(q, float))[6]
        p = Tc[:3, :3] @ np.array([semi[0], 0.0, 0.0]) + Tc[:3, 3]
        return (p - T[:3, 3]) @ T[:3, :3], _unit(T[:3, :3].T @ Tc[:3, 0])

    def _opciones_dejar(self, T_d, q_ref, d_palma, cerrada, abierta, holguras=(None, None, None)):
        """[(postura delante del punto de dejada, tramo recto hasta soltarla, inclinación)]: al bajar, con la mano
        cerrada y la herramienta; al subir, con la mano abierta y sin ella. holguras: (cerrada, abierta, dedos al
        subir) de la mano con la mesa en esos dos tramos (ver _holguras_agarre_real)."""
        p = T_d[:3, 3]

        def dejar(q_l, a):
            with self.con_mano(*cerrada, holgura_mesa=holguras[0]):
                qs = self.recta(q_l, OFFSET_PALMA_ORCA, p + _unit(a) * d_palma, "acercar al punto de dejada")
            with self.con_mano(*abierta, holgura_mesa=holguras[1], holgura_dedos=holguras[2]):   # ya la ha soltado
                for q in qs[::-1]:
                    m = self.motivo(q)
                    if m:
                        raise ErrorPlan(f"retirarse tras dejarla: {m}")
            return qs
        with self.con_mano(*cerrada):
            ops, info = self._opciones(T_d, q_ref, lambda a, ang: self.T_palma(T_d, ang, self.d_previa, a), dejar)
        if not ops:
            raise self._con_aviso(self._no_encuentro("llevar la herramienta al punto de dejada", info), p,
                                  "acerca el punto de dejada")
        return ops

    def _planificar_herramienta(self, q0, T_herr, T_uso, T_dejada, geo, solo_coger=False):
        """Coger, usar y dejar una herramienta de forma CONOCIDA (geo, ver planificar):
          · si es alargada, la mano CRUZA el mango: dedos perpendiculares a su eje (hasta herr_giro_max de giro);
            antes cualquier giro valía y la mano podía cerrarse a lo largo del mango;
          · al cerrar, con los táctiles cada dedo hasta que la nota (como mucho, «agarre») y luego aprieta un poco;
          · desde que la coge hasta que la suelta, la herramienta CUENTA en las comprobaciones (mapa, mesas, brazo,
            soporte, entorno) y la mano va cerrada; donde la coge y donde la deja, ella puede tocar la mesa (zonas
            de apoyo, como la pelota);
          · la punta para usarla sale de cómo la ha cogido (geo["punta"]); si no, el destornillador virtual de config.
        Cada forma de cogerla deja la herramienta distinta en la mano: para cada una se buscan el uso y la dejada con
        ESA herramienta, hasta que una sale entera.
        Agarre de verdad (herr_agarre_real): llega con la mano en «preagarre» (el pulgar por encima de la palma), con
        la palma a radio + cara de la palma + holgura del EJE del mango (geo["radio"] o el catálogo, geo["agarre"]),
        bajando vigilado con los táctiles (para donde toca); cierra con la postura del catálogo (dedos_libres no
        cierran). Antes de acercarse y después de cogerla, quieto un momento: el FR5 mide la carga (mano sola y mano
        con la herramienta, en la misma postura) y la Tarea comprueba que la tiene (táctiles, carga y cámara).
        Herramienta DE PIE (geo["de_pie"]): se coge de lado, cruzando el mango vertical.
        solo_coger: cogerla, levantarla, comprobar y dejarla en su sitio (sin uso ni dejada)."""
        self._objetivo_curobo = None
        q0 = self._empezar(q0)
        T_herr = np.asarray(T_herr, float)
        Tc = np.asarray(geo["T_caja"], float)
        semi = np.maximum(np.abs(np.asarray(geo["caja"], float).reshape(3)), 0.005)
        P_w = _puntos_caja(Tc, semi, self.herr_paso)
        z_fondo = float(P_w[:, 2].min())
        rb = float(Tc[2, 3]) - z_fondo                      # del centro de la caja a su parte de abajo
        h_g = max(float(T_herr[2, 3]) - z_fondo, 0.0)       # del agarre a su parte de abajo
        alargada = bool(semi[0] >= 1.5 * max(semi[1], semi[2]))
        cat = dict(geo.get("agarre") or {})              # lo del catálogo para esta clase
        de_pie = bool(geo.get("de_pie")) and self.herr_de_lado
        r_mango = self._radio_mango(geo, cat)
        if self.herr_agarre_real and not de_pie and r_mango and float(T_herr[2, 3]) < z_fondo + r_mango - 1e-4:
            # tumbada, el eje del mango está como poco a un radio de donde se apoya. Si la cámara lo da más abajo
            # (9-dic: a 0,9 cm del apoyo con 1,4 cm de radio), la palma bajaría de más y ninguna llegada pasaba
            # sin tocar la mesa: el agarre, a un radio del apoyo
            self.avisos.append(f"la cámara da el eje del mango a {100 * (float(T_herr[2, 3]) - z_fondo):.1f} cm de "
                               f"donde se apoya y su radio es {100 * r_mango:.1f} cm: lo pongo a un radio")
            T_herr = T_herr.copy()
            T_herr[2, 3] = z_fondo + r_mango
            h_g = r_mango
        eje_c = Tc[:3, 0]
        if de_pie:                                       # de pie: de lado, cruzando el mango (vertical)
            T_herr = self._T_de_lado(T_herr, q0)
            eje_c = _unit(np.asarray(geo["eje_mango"], float)) if geo.get("eje_mango") is not None \
                else np.array([0.0, 0.0, 1.0])
            alargada = True
        angulos = self._angulos_cruzando(eje_c) if (self.herr_cruzar and alargada) else None
        d_palma = self._d_palma_herr(geo, cat)
        real = self.herr_agarre_real
        k_abierta = "preagarre" if real else "abierta"
        abierta = ("preagarre", None) if real else (None, None)
        h_cerrada, h_abierta = self._holguras_agarre_real() if real else (None, None)
        h_dedos = -(self.margen_suave + self.herr_dedos_en_apoyo) if real else None      # los dedos pueden rozar
        rh = float(math.hypot(semi[0], semi[1])) + self.zona_apoyo
        # una tapa (de la escena fija o del mapa) que atraviesa la herramienta apoyada no es una mesa de verdad: es
        # la misma mesa vista más alta. Antes la escena fija «tapaba» parte del destornillador y la mano no podía
        # llegar al mango (9-dic). En este plan baja a donde se apoya la herramienta, como con la pelota
        self._tapas_bajadas = []
        bajadas = self._tapas_que_atraviesan(Tc[:3, 3], rb)
        if bajadas:
            self.avisos.append(f"una mesa (escena fija o mapa) quedaba {100 * (max(z for z, _ in bajadas) - z_fondo):.1f} cm "
                               "por encima de donde se apoya la herramienta, tapándola: en este plan la bajo")
        if solo_coger:                                   # solo donde la coge (y la vuelve a dejar)
            T_d = None
            self.zonas_apoyo([(Tc[:3, 3].copy(), rh, rb)])
        else:
            # dejarla con lo de abajo 1 cm por encima del marcador (el agarre, a h_g + 1 cm de él)
            Tm_d = np.asarray(T_dejada, float)
            n_d = _unit(Tm_d[:3, 2])
            tumbado = bool(n_d[2] >= math.cos(math.radians(45)))
            T_d = Tm_d.copy()
            T_d[:3, 3] = Tm_d[:3, 3] + n_d * (h_g + 0.01)
            self.zonas_apoyo([(Tc[:3, 3].copy(), rh, rb), (Tm_d[:3, 3] + n_d * (rb + 0.01), rh, rb + 0.01, tumbado)])

        def coger(q_l, a):
            with self.con_mano(*abierta, holgura_mesa=h_abierta, holgura_dedos=h_dedos):
                qs = self.recta(q_l, OFFSET_PALMA_ORCA, T_herr[:3, 3] + _unit(a) * d_palma, "acercar a la herramienta")
            carga = self._en_wrist3(P_w, qs[-1])
            with self.con_mano("agarre", carga, True, holgura_mesa=h_cerrada):     # al retirarse ya la lleva
                for q in qs[::-1]:
                    m = self.motivo(q)
                    if m:
                        raise ErrorPlan(f"retirarse con la herramienta: {m}")
            return qs, carga
        inc_antes = self.inc_max
        if de_pie:                                       # de lado: poco más o menos en horizontal
            self.inc_max = min(self.inc_max, self.herr_de_lado_inc)
        try:
            ops_h, info = self._opciones(T_herr, q0, lambda a, ang: self.T_palma(T_herr, ang, self.d_previa, a),
                                         coger, angulos=angulos)
            if not ops_h and angulos is not None and self.herr_giro_reserva > self.herr_giro_max + 1e-6:
                # ninguna con el mango cruzando la palma de frente: más en diagonal (9-dic: el mango apuntando hacia
                # fuera del robot, a 0,94 m del hombro, obligaba a llevar la mano de lado y la muñeca no llegaba)
                ops_h, info2 = self._opciones(
                    T_herr, q0, lambda a, ang: self.T_palma(T_herr, ang, self.d_previa, a), coger,
                    angulos=self._angulos_cruzando(eje_c, self.herr_giro_reserva, self.herr_giro_max))
                info = (info[0] + info2[0], info[1] + info2[1])
                if ops_h:
                    self.avisos.append(f"la cojo en diagonal (el mango hasta {math.degrees(self.herr_giro_reserva):.0f}° "
                                       "de cruzar la palma de frente): con el mango de través al robot se coge mejor")
        finally:
            self.inc_max = inc_antes
        if not ops_h:
            err = self._con_aviso(self._no_encuentro("poner la mano delante de la herramienta"
                                                     + (" cruzando el mango" if angulos is not None else ""), info),
                                  T_herr[:3, 3], "acércala al robot")
            raise ErrorPlan(str(err) + self._consejo_mango(T_herr[:3, 3], eje_c)) if angulos is not None else err
        errores, elegido, lev = [], None, None
        for q_h, (qs_h, carga), inc_h in ops_h:
            cerrada = ("agarre", carga, True)
            qs_lev = None
            if de_pie:                                    # de pie: se levanta en VERTICAL (de lado la arrastraría)
                try:
                    q_g = qs_h[-1]
                    with self.con_mano(*cerrada, holgura_mesa=h_cerrada):
                        qs_lev = self.recta(q_g, OFFSET_PALMA_ORCA,
                                            self._palma(q_g) + np.array([0.0, 0.0, self.herr_levantar]), "levantarla")
                except ErrorPlan as e:
                    errores.append(str(e))
                    continue
            if solo_coger:                                # cogerla, levantarla y dejarla: solo ese sitio
                try:
                    elegido = self._combinar(q0, [("ir a la herramienta", [(q_h, q_h, qs_h, inc_h)], abierta)],
                                             mano_vuelta=abierta)
                    lev = qs_lev
                    break
                except ErrorPlan as e:
                    errores.append(str(e))
                    continue
            sale_h = qs_lev[-1] if qs_lev is not None else q_h      # de pie, sigue desde arriba de la levantada
            punta, eje = (self._punta_en_mano(Tc, semi, qs_h[-1]) if geo.get("punta") else (self.punta, self.eje))
            try:
                with self.con_mano(*cerrada):
                    ops_u = self.opciones_uso(T_uso, q0, punta, eje)
                ops_d = self._opciones_dejar(T_d, q0, d_palma, cerrada, abierta, (h_cerrada, h_abierta, h_dedos))
                elegido = self._combinar(
                    q0, [("ir a la herramienta", [(q_h, sale_h, qs_h, inc_h)], abierta),
                         ("ir al punto de uso", [(q, ciclo[-1].qs[-1], ciclo, inc) for q, ciclo, inc in ops_u], cerrada),
                         ("ir al punto de dejada", [(q, q, qs, inc) for q, qs, inc in ops_d], cerrada)],
                    mano_vuelta=abierta)
                lev = qs_lev
                break
            except ErrorPlan as e:
                errores.append(str(e))
        if elegido is None:
            raise ErrorPlan(errores[0] if len(set(errores)) == 1 else
                            f"{errores[0]} (y con las otras {len(errores) - 1} formas de cogerla, tampoco)")
        if solo_coger:
            (h,), (ir_h,), vuelta = elegido
            self.inclinaciones = [h[3]]
        else:
            (h, u, d), (ir_h, ir_u, ir_d), vuelta = elegido
            self.inclinaciones = [h[3], u[3], d[3]]
        # cierre: la postura del catálogo (o la de config), con los dedos libres quietos en la de preagarre
        from skill_shield.autonomo.catalogo_agarre import postura_con_libres
        cierre = postura_con_libres(cat.get("agarre") or self._posturas["agarre"], self._posturas["preagarre"],
                                    cat.get("dedos_libres"))
        k_cierre = "agarre" if cierre == self._posturas["agarre"] else "agarre_herr"
        apriete = float(cat["apriete"]) if cat.get("apriete") is not None else self.herr_apriete
        f_cerrar = Fase("Cerrar la mano (coger)", mano=k_cierre)
        if self.cierre_tactil:
            f_cerrar.cierre_tactil = dict(destino=k_cierre, apretar="herr_apretar", apriete=apriete,
                                          umbral_n=self.cierre_n, dur=self.cierre_s)
        f_ir_h, f_acercar = Fase("Ir a la herramienta", ir_h), Fase("Acercar la mano", h[2])
        # si un dedo o la palma tocan el mango al acercarse: para y cierra ahí (de lado no: la levantada sale de
        # donde la cogería)
        f_acercar.parar_al_tocar = real and not de_pie
        f_sujetar = Fase("Sujetarla", mano="herr_apretar", dur=0.5)
        # quieto antes de acercarse (la mano sola) y después de cogerla (con ella), EN LA MISMA POSTURA: el FR5 mide
        # la carga y la diferencia es lo que pesa la herramienta (ver Tarea._comprobar)
        t_q = self.carga_quieto_s
        medir = ([Fase("Quieto (medir la carga)", dur=t_q)] if t_q > 0 else []) + \
            [Fase("Medir la carga sin la herramienta", dur=0.05, comprobar="carga_base")]
        comprobar = [Fase("Quieto: ¿la tengo?", dur=max(t_q, 0.3), comprobar="carga_reiniciar"),
                     Fase("Comprobar que la tengo", dur=0.05, comprobar="agarre_herr")]
        f_abrir_d = Fase("Abrir la mano (dejar)", mano=k_abierta)
        soltada = Fase("Carga sin la herramienta", dur=0.05, comprobar="carga_soltada")
        f_volver = Fase("Volver al inicio", vuelta)
        f_retirar = Fase("Levantarla", lev) if lev is not None else Fase("Retirarse con la herramienta", h[2][::-1])
        f_dejarla = None
        if solo_coger:
            f_dejarla = Fase("Dejarla en su sitio", lev[::-1] if lev is not None else h[2])
            f_retirar_d = Fase("Retirarse", h[2][::-1])
            fases = ([Fase("Abrir la mano", mano=k_abierta), f_ir_h] + medir + [f_acercar, f_cerrar, f_sujetar, f_retirar]
                     + comprobar + [f_dejarla, f_abrir_d, soltada, f_retirar_d, f_volver])
        else:
            f_ir_u, f_ir_d, f_acercar_d = (Fase("Ir al punto de uso", ir_u), Fase("Ir al punto de dejada", ir_d),
                                           Fase("Acercar la mano", d[2]))
            f_retirar_d = Fase("Retirarse", d[2][::-1])
            fases = ([Fase("Abrir la mano", mano=k_abierta), f_ir_h] + medir + [f_acercar, f_cerrar, f_sujetar, f_retirar]
                     + comprobar + [f_ir_u] + list(u[2]) + [f_ir_d, f_acercar_d, f_abrir_d, soltada, f_retirar_d, f_volver])
        for f in fases:                                   # tramos rectos a velocidad de la palma
            if f.qs is not None and f.nombre.startswith(("Acercar", "Retirarse", "Alejar", "Levantarla", "Dejarla")):
                self._recta_lenta(f, llegada=f.nombre.startswith(("Acercar", "Dejarla")))
        carga = next(c for _q, (qs_, c), _i in ops_h if qs_ is h[2])      # la de la forma de cogerla elegida
        cerrada = ("agarre", carga, True)
        for f in fases:
            if f.qs is not None:
                f.mano_chk = abierta if f in (f_ir_h, f_acercar, f_retirar_d, f_volver) else cerrada
        plan = Plan(q0, fases)
        if solo_coger:
            plan.nombre = "probar el agarre"
        # sin táctiles, «sujetarla» es la postura de cierre (con ellos, el Ejecutor la cambia al cerrar)
        plan.posturas = dict(herr_apretar=dict(cierre), agarre_herr=dict(cierre),
                             preagarre=dict(self._posturas["preagarre"]))
        punta, eje = (self._punta_en_mano(Tc, semi, h[2][-1]) if geo.get("punta") else (self.punta, self.eje))
        plan.herramienta = dict(alargada=alargada, cruzando=angulos is not None, punta=np.asarray(punta, float),
                                eje=np.asarray(eje, float), n_puntos=len(carga), clase=geo.get("clase"),
                                de_pie=de_pie, d_palma=float(d_palma),
                                # su centro de masas (de su forma) en el marco de wrist3, cogida: para la carga del FR5
                                cdm_w3=np.asarray(carga, float).mean(0) if len(carga) else None,
                                agarre_mundo=np.asarray(T_herr, float)[:3, 3].copy())
        # para reintentar y para dejarla si hay que soltarla (Tarea): dónde baja a cogerla y con qué mano
        plan.agarre = dict(i_bajar=fases.index(f_acercar), i_cerrar=fases.index(f_cerrar),
                           i_subir=fases.index(f_retirar), i_soltar=fases.index(f_abrir_d), k_abierta=k_abierta,
                           i_dejarla=None if f_dejarla is None else fases.index(f_dejarla),
                           subir_es_vuelta=lev is None)    # la subida es la bajada al revés (se recorta con ella)
        return plan
