"""
PlanificadorCuRobo (17-nov): tramos articulares (de una postura a otra) con el MotionPlanner de
cuRobo en la GPU, contra el mundo del planificador del proyecto (mundo.py).

Solo PROPONE: tarea.Planificador.conectar() comprueba cada postura del tramo con sus propias
comprobaciones y, si no vale, usa su camino de siempre. Necesita cuRobo V2 instalado
(lo instala ./arrancar_nivel6.sh) y la configuración del robot (python -m skill_shield.autonomo.curobo_fr5.robot).
"""
import os
import time

import numpy as np

from skill_shield.autonomo.curobo_fr5 import mundo as M


def _radio_max_esferas(robot):
    """Radio de la esfera de colisión más gruesa de la configuración de cuRobo (0,06 m si no se encuentra)."""
    rs = []

    def buscar(x):
        if isinstance(x, dict):
            if "radius" in x and isinstance(x["radius"], (int, float)):
                rs.append(float(x["radius"]))
            for v in x.values():
                buscar(v)
        elif isinstance(x, list):
            for v in x:
                buscar(v)
    buscar(robot)
    return max(rs) if rs else 0.06


def ajustar_mano(robot, enlace="mano_mount", extra=0.0, esferas=()):
    """(18-nov) Suma 'extra' al radio de las esferas de colisión de 'enlace' y le añade 'esferas'
    [(centro (3,), radio)] en el diccionario de configuración del robot de cuRobo. Devuelve cuántas se
    han añadido, o None si el diccionario no tiene las esferas de ese enlace (no se toca)."""
    k = robot.get("robot_cfg", robot).get("kinematics", {}) if isinstance(robot, dict) else {}
    esf = k.get("collision_spheres")
    if not isinstance(esf, dict) or not isinstance(esf.get(enlace), list):
        if extra or esferas:
            print(f"⚠️  cuRobo: la configuración no tiene las esferas de {enlace} en línea: no ajusto la mano.")
        return None
    lista = esf[enlace]
    for e in lista:
        e["radius"] = float(e["radius"]) + float(extra)
    for c, r in esferas or ():
        lista.append(dict(center=[float(v) for v in np.asarray(c, float).ravel()[:3]],
                          radius=float(r) + float(extra)))
    return len(esferas or ())


def ajustar_propias(robot, enlace="mano_mount", holgura=0.0, contra=("wrist1_Link",)):
    """(30-nov) Choques de la MANO con el propio brazo como los exige el proyecto (choque_mano: la mano a
    AUTONOMO_TAREA_MANO_HOLGURA del brazo y del giro del J4). La configuración que genera robot.py no miraba la mano
    contra wrist1_Link (el giro del J4: lo que rompe una pieza de la mano) y no dejaba holgura: cuRobo proponía
    caminos con la mano pegada al J4 que aquí se rechazaban. Se quita 'enlace' de las parejas ignoradas con 'contra'
    (en los dos sentidos) y se le da 'holgura' de autocolisión (self_collision_buffer: se suma a sus esferas solo
    contra el propio robot). Devuelve las parejas que se vuelven a mirar, o None si el diccionario no tiene esas
    claves (no se toca)."""
    k = robot.get("robot_cfg", robot).get("kinematics", {}) if isinstance(robot, dict) else {}
    ign, buf = k.get("self_collision_ignore"), k.get("self_collision_buffer")
    if not isinstance(ign, dict) or not isinstance(buf, dict):
        print("⚠️  cuRobo: la configuración no trae self_collision_ignore / self_collision_buffer: no ajusto la mano.")
        return None
    vueltas = []
    for c in contra:
        for a, b in ((c, enlace), (enlace, c)):
            lista = ign.get(a)
            if isinstance(lista, list) and b in lista:
                lista.remove(b)
                vueltas.append((a, b))
    buf[enlace] = max(float(buf.get(enlace) or 0.0), float(holgura))
    return vueltas


class PlanificadorCuRobo:
    def __init__(self, ruta_robot, entorno, limites, res=0.02, intentos=4, cuda_graph=False, margen_entorno=0.0,
                 dispositivo="cuda:0", calentar=True, semillas=8, desconocido_extra=0.02, activacion=None,
                 margen_mundo=0.0, margen_mano_extra=0.0, esferas_mano=(), enlace_mano="mano_mount",
                 max_goalset=1, motor_esdf="numpy", margen_objetivo=0.0, holgura_propia=0.0,
                 propias_contra=("wrist1_Link",)):
        """semillas: trayectorias que cuRobo optimiza A LA VEZ en la GPU para cada tramo (se queda con la mejor).
        desconocido_extra (17-nov): lo no visto se le da a cuRobo como «a (esfera más gruesa + esto) de un
        obstáculo»: no es choque, pero con la distancia de activación (por defecto, esto + la esfera más
        gruesa) su optimizador lo penaliza.
        (18-nov) La misma geometría y márgenes que las comprobaciones del proyecto (antes cuRobo planificaba
        sin márgenes y sin la pelota cogida, y muchos de sus tramos se rechazaban después):
          · margen_mundo: se resta de la distancia del mapa (= inflar todas las esferas del robot contra los
            cubos y las mesas); margen_entorno: lo mismo con las cápsulas y cajas fijas;
          · margen_mano_extra: lo que la mano necesita además (margen de la mano − el del brazo), sumado al
            radio de las esferas de enlace_mano;
          · esferas_mano: [(centro en el marco de enlace_mano, radio)] que se añaden a la mano (la pelota cogida).
        Se cambia el diccionario del robot ANTES de crear el planificador: no depende de la API de cuRobo.
        max_goalset (18-nov): cuántas poses alternativas de la mano admite plan_goalset() de una vez (cuRobo
        reserva la memoria al crear el planificador; los goalsets más pequeños se rellenan solos).
        motor_esdf (20-nov): "auto"/"gpu" = la ESDF del mapa en la GPU (mundo.edt); "numpy" = scipy.
        margen_objetivo (20-nov): lo que se suma al radio de la pelota objetivo cuando va como obstáculo
        (actualizar_mundo(..., objetivo=...)).
        holgura_propia (30-nov): holgura de autocolisión de la mano con el brazo (ajustar_propias), con la mano ya
        engordada margen_mano_extra; propias_contra: los eslabones contra los que se vuelve a mirar la mano."""
        import torch
        import yaml
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Capsule, Cuboid, Scene, VoxelGrid
        from curobo.types import GoalToolPose, JointState, Pose
        from curobo._src.types.device_cfg import DeviceCfg
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch no ve la GPU (CUDA)")
        if not os.path.exists(ruta_robot):
            raise FileNotFoundError(f"no está la configuración de cuRobo del robot ({ruta_robot}): "
                                    "python -m skill_shield.autonomo.curobo_fr5.robot")
        self.torch, self.JointState = torch, JointState
        self._Pose, self._GoalToolPose = Pose, GoalToolPose
        self.enlace_mano = enlace_mano
        self.max_goalset = max(1, int(max_goalset))
        self._Scene, self._Cuboid, self._Capsule, self._VoxelGrid = Scene, Cuboid, Capsule, VoxelGrid
        self.dev = DeviceCfg(device=torch.device(dispositivo), dtype=torch.float32)
        self.limites, self.res, self.intentos = limites, float(res), int(intentos)
        self.motor_esdf, self.margen_objetivo = str(motor_esdf), float(margen_objetivo)
        self._caps, self._cajas = M.obstaculos_entorno(entorno, margen_entorno)
        _, n = M.rejilla(limites, self.res)
        origen = np.asarray(limites, float).reshape(3, 2)[:, 0]
        vacia = np.full(tuple(n), 1.0, np.float32)
        with open(ruta_robot) as f:
            robot = yaml.safe_load(f)
        self.margen_mundo = float(margen_mundo)
        n_extra = ajustar_mano(robot, enlace_mano, margen_mano_extra, esferas_mano)
        if n_extra is not None:
            print(f"🔵 cuRobo: mano con +{100 * float(margen_mano_extra):.1f} cm y {n_extra} esferas de la pelota "
                  f"cogida; mundo inflado {100 * self.margen_mundo:.1f} cm")
        vueltas = ajustar_propias(robot, enlace_mano, holgura_propia, tuple(propias_contra or ()))
        if vueltas is not None:
            print(f"🔵 cuRobo: la mano guarda +{100 * float(holgura_propia):.1f} cm con el propio brazo"
                  + (" y vuelve a mirarse contra " + ", ".join(sorted({a for a, b in vueltas if b == enlace_mano}))
                     if vueltas else ""))
        self.r_max = _radio_max_esferas(robot)
        self.desconocido_dist = self.r_max + float(desconocido_extra) if desconocido_extra is not None else None
        act = float(activacion) if activacion is not None else (
            self.desconocido_dist + 0.02 if self.desconocido_dist is not None else 0.0025)
        cfg = MotionPlannerCfg.create(
            robot=robot, scene_model=self._escena(vacia, origen + 0.5 * n * self.res, n * self.res),
            collision_cache={"cuboid": len(self._cajas) + 4, "capsule": len(self._caps) + 5, "voxel": 1},
            device_cfg=self.dev, use_cuda_graph=bool(cuda_graph), graph_planner_algorithm="rrt",
            num_trajopt_seeds=int(semillas), num_ik_seeds=max(32, 4 * int(semillas)),
            max_goalset=self.max_goalset,
            optimizer_collision_activation_distance=act)
        self.mp = MotionPlanner(cfg)
        self.nombres = list(self.mp.joint_names)
        orden = [f"joint{i}" for i in range(1, 7)]
        if sorted(self.nombres) != sorted(orden):
            raise ValueError(f"los joints de cuRobo no son joint1..joint6: {self.nombres}")
        self._a_curobo = [orden.index(nm) for nm in self.nombres]          # q (joint1..6) → orden de cuRobo
        self._de_curobo = [self.nombres.index(nm) for nm in orden]
        self._clave_mundo = None
        self._sdf_cache = None                            # (20-nov) (clave, ESDF) del último mapa cargado
        self.t_ultimo = 0.0
        if calentar:
            t0 = time.perf_counter()
            self.mp.warmup(enable_graph=True, num_warmup_iterations=2)
            print(f"🚀 cuRobo listo en la GPU ({torch.cuda.get_device_name(self.dev.device)}; "
                  f"calentado en {time.perf_counter() - t0:.1f} s)")

    def _escena(self, sdf, centro, dims, objetivo=None):
        """objetivo (20-nov): dict(c, r) de la pelota a la que se va: una esfera más (M.capsula_objetivo)."""
        t = self.torch
        vox = self._VoxelGrid(name="mapa", pose=[float(v) for v in centro] + [1.0, 0.0, 0.0, 0.0],
                              dims=[float(v) for v in dims], voxel_size=self.res,
                              feature_tensor=t.as_tensor(sdf, dtype=t.float16, device=self.dev.device),
                              feature_dtype=t.float16)
        caps = [self._Capsule(name=c["name"], radius=c["radius"], base=c["base"], tip=c["tip"],
                              pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]) for c in self._caps]
        obj = M.capsula_objetivo(objetivo, self.margen_objetivo)
        if obj is not None:
            caps.append(self._Capsule(name=obj["name"], radius=obj["radius"], base=obj["base"], tip=obj["tip"],
                                      pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
        cajas = [self._Cuboid(name=c["name"], dims=c["dims"], pose=c["pose"]) for c in self._cajas]
        return self._Scene(voxel=[vox], cuboid=cajas, capsule=caps)

    def actualizar_mundo(self, pl, clave=None, objetivo=None):
        """Carga en cuRobo el mundo actual del planificador `pl` (si ha cambiado desde la última vez).
        objetivo (20-nov): la pelota a la que se va (dict(c, r)) como obstáculo para todo el robot, o None.
        La ESDF solo se recalcula si cambia el mapa; si solo cambia el objetivo, se reutiliza."""
        c_obj = None if not objetivo else (tuple(np.round(np.asarray(objetivo["c"], float), 4)),
                                           round(float(objetivo["r"]), 4))
        if clave is not None and (clave, c_obj) == self._clave_mundo:
            return
        if clave is None or self._sdf_cache is None or self._sdf_cache[0] != clave:
            self._sdf_cache = (clave, M.mundo_del_planificador(pl, self.limites, self.res, self.desconocido_dist,
                                                               margen=self.margen_mundo, motor_esdf=self.motor_esdf))
        sdf, centro, dims = self._sdf_cache[1]
        self.mp.update_world(self._escena(sdf, centro, dims, objetivo))
        self._clave_mundo = None if clave is None else (clave, c_obj)

    def plan(self, q0, q1):
        """Tramo articular de q0 a q1 (radianes, joint1..6): posturas (N x 6) o None."""
        t = self.torch
        t0 = time.perf_counter()
        a = t.tensor([np.asarray(q0, float)[self._a_curobo]], **self.dev.as_torch_dict())
        b = t.tensor([np.asarray(q1, float)[self._a_curobo]], **self.dev.as_torch_dict())
        r = self.mp.plan_cspace(self.JointState.from_position(b, joint_names=self.nombres),
                                self.JointState.from_position(a, joint_names=self.nombres),
                                max_attempts=self.intentos)
        self.t_ultimo = time.perf_counter() - t0
        if r is None or r.success is None or not bool(r.success.any()):
            return None
        pos = r.get_interpolated_plan().position.detach().float().cpu().numpy().reshape(-1, len(self.nombres))
        qs = pos[:, self._de_curobo].astype(float)
        qs[0], qs[-1] = np.asarray(q0, float), np.asarray(q1, float)          # puntas exactas
        return qs

    def plan_goalset(self, q0, T_lista):
        """(18-nov) De q0 a la MEJOR de varias poses de la mano (marco enlace_mano, matrices 4x4 en el mundo): cuRobo
        resuelve la IK de todas y la trayectoria a la vez en la GPU (MotionPlanner.plan_pose con num_goalset > 1)
        y se queda con la mejor. Devuelve (índice de la pose elegida, posturas N x 6) o None.
        Si hay más poses que max_goalset, se usan las max_goalset primeras (vienen ordenadas de mejor a peor)."""
        t = self.torch
        T = np.asarray(T_lista, float).reshape(-1, 4, 4)[:self.max_goalset]
        if len(T) == 0:
            return None
        t0 = time.perf_counter()
        kw = self.dev.as_torch_dict()
        pose = self._Pose(position=t.tensor(T[:, :3, 3], **kw), rotation=t.tensor(T[:, :3, :3], **kw))
        goal = self._GoalToolPose.from_poses({self.enlace_mano: pose}, ordered_tool_frames=[self.enlace_mano],
                                             num_goalset=len(T))
        a = t.tensor([np.asarray(q0, float)[self._a_curobo]], **kw)
        r = self.mp.plan_pose(goal, self.JointState.from_position(a, joint_names=self.nombres),
                              max_attempts=self.intentos)
        self.t_ultimo = time.perf_counter() - t0
        if r is None or r.success is None or not bool(r.success.any()):
            return None
        gi = getattr(r, "goalset_index", None)
        idx = int(gi.reshape(-1)[0].item()) if gi is not None else 0
        pos = r.get_interpolated_plan().position.detach().float().cpu().numpy().reshape(-1, len(self.nombres))
        qs = pos[:, self._de_curobo].astype(float)
        qs[0] = np.asarray(q0, float)
        return idx, qs
