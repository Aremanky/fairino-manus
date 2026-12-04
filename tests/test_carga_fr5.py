"""EstimadorCarga: con pares sintéticos del propio modelo debe sacar la masa de la brida."""
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from skill_shield.hardware.carga_fr5 import EstimadorCarga  # noqa: E402

XML = os.path.join(RAIZ, "fairino_description", "mjcf", "fairino_mjcf.xml")
Q = np.radians([149.5, -51.5, 68.0, -2.5, 96.5, 76.0])


def _par(est, q, m, c_brida=(0.0, 0.03, 0.13), signo=-1.0, con_brazo=True):
    A, k = est.sistema(q)
    c = est.cadena.fk_marcos(q)[5][:3, :3] @ np.asarray(c_brida)
    return signo * (A @ np.r_[m, m * c] + (k if con_brazo else 0.0))


def test_masa_en_posturas_al_azar():
    est = EstimadorCarga(XML)
    rng = np.random.default_rng(0)
    lim = est.cadena.limites
    for _ in range(50):
        q = rng.uniform(lim[:, 0] * 0.8, lim[:, 1] * 0.8)
        for m in (1.3, 2.0):
            x, _ = est.resolver(q, _par(est, q, m), -1.0)
            assert abs(x[0] - m) < 0.08


def test_absoluto_signo_frenos_y_movimiento():
    est = EstimadorCarga(XML)
    par = _par(est, Q, 1.8, signo=+1.0)                 # signo al revés del habitual: se detecta solo
    for i in range(30):
        r = est.actualizar(Q, par, ahora=i * 0.1, habilitado=True)
    assert r["estable"] and est.modo == "absoluto" and est.signo == 1.0 and abs(r["kg"] - 1.8) < 0.08
    r = est.actualizar(Q, par, ahora=3.1, habilitado=False)   # frenos: se queda el último valor
    assert r["frenado"] and abs(r["kg"] - 1.8) < 0.08
    r = est.actualizar(Q + 0.05, par, ahora=3.2)        # ~29 °/s
    assert r["moviendo"] and r["kg"] is not None
    assert est.actualizar(None, None, ahora=3.3)["texto"] == "sin lectura del FR5"


def test_neto_controladora_resta_gravedad():
    """Par ≈ 0 con 1,3 kg puestos en la controladora; luego coge 0,5 kg más."""
    est = EstimadorCarga(XML)
    rng = np.random.default_rng(1)
    for i in range(20):
        r = est.actualizar(Q, rng.normal(0, 0.05, 6), ahora=i * 0.1, habilitado=True, carga_ctrl=1.3)
    assert est.modo == "neto" and abs(r["kg"] - 1.3) < 0.1
    extra = _par(est, Q, 0.5, con_brazo=False)          # el par neto que hace lo cogido
    for i in range(20, 60):
        r = est.actualizar(Q, extra, ahora=i * 0.1, habilitado=True, carga_ctrl=1.3)
    assert abs(r["kg"] - 1.8) < 0.1


def test_par_cero_sin_saber_si_esta_habilitado():
    est = EstimadorCarga(XML)
    for i in range(20):
        r = est.actualizar(Q, np.zeros(6), ahora=i * 0.1, habilitado=None, carga_ctrl=1.3)
    assert r["kg"] is None and "deshabilitado" in r["texto"]


def _posturas(est, q, par_de_q, t0, n=12):
    """n lecturas quietas en q (cada 0,1 s) desde t0; devuelve el último resultado."""
    r = None
    for i in range(n):
        r = est.actualizar(q, par_de_q(q), ahora=t0 + i * 0.1, habilitado=True)
    return r


def test_medida_masa_y_centro_de_masas_con_dos_posturas():
    """Quieto en dos posturas de muñeca distintas: sale la masa y el centro de masas ENTERO (en la brida)."""
    est = EstimadorCarga(XML)
    c_w3 = np.array([0.0, 0.03, 0.23])                    # en wrist3: en la brida, (0, 30, 130) mm
    par = lambda q: _par(est, q, 1.6, c_brida=c_w3)       # noqa: E731
    _posturas(est, Q, par, 0.0, n=30)
    una = est.medida()
    assert una is not None and abs(una["kg"] - 1.6) < 0.08 and not una["completo"]
    Q2 = Q + np.radians([0, 0, 0, 20, 60, 90])
    _posturas(est, Q2, par, 4.0)
    r = est.medida()
    assert r["completo"] and r["n"] == 2 and abs(r["kg"] - 1.6) < 0.05
    assert np.allclose(r["cdm_brida_mm"], [0.0, 30.0, 130.0], atol=5.0)
    assert est.mediana(0.5, ahora=5.1) is not None
    est.reiniciar()
    assert est.medida() is None and est.mediana(0.5, ahora=5.1) is None


def test_medida_neto_con_la_carga_de_la_controladora():
    """La controladora resta 1,3 kg con el centro de masas en la brida (0, 0, 0); la de verdad lo tiene en
    (0, 30, 130) mm: la medida lo corrige (lo que se escribiría en la controladora)."""
    est = EstimadorCarga(XML)
    c_w3 = np.array([0.0, 0.03, 0.23])

    def neto(q):
        A, _k = est.sistema(q)
        R5 = est.cadena.fk_marcos(q)[5][:3, :3]
        x_real = np.r_[1.3, 1.3 * (R5 @ c_w3)]
        x_ctrl = np.r_[1.3, 1.3 * (R5 @ np.array([0.0, 0.0, 0.1]))]
        return -(A @ (x_real - x_ctrl)) + 0.01                      # signo habitual del modo neto (−1)
    for qq, t0 in ((Q, 0.0), (Q + np.radians([0, 0, 0, 20, 60, 90]), 4.0)):
        for i in range(25):
            est.actualizar(qq, neto(qq), ahora=t0 + i * 0.1, habilitado=True, carga_ctrl=1.3,
                           cdm_ctrl_mm=(0.0, 0.0, 0.0))
    r = est.medida(cdm_previo_mm=(0.0, 0.0, 0.0))
    assert est.modo == "neto" and r["completo"] and abs(r["kg"] - 1.3) < 0.05
    assert np.allclose(r["cdm_brida_mm"], [0.0, 30.0, 130.0], atol=5.0)
