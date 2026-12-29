"""Shrinking prismatic loop with a normal glide mobility, stepped in time"""
import numpy as np
from test import *   # loop setup and parameters from test.py
from pyexadis_base import TimeIntegration

N, T_END, DT = 100, 20000.0, 50.0


def v_climb(R, g):
    """Climb velocity of a circular prismatic loop (negative: it shrinks)"""
    return 2*np.pi*(Dv/burgmag**2)/np.log(8*R/rd) * (c0 - c0*np.exp(-g*Omega/(kB*T)))


def reference(R0, g0, t, nsteps=2000):
    """Accurate integration of dR/dt, with line tension g ~ 1/R"""
    R, h = R0, t/nsteps
    for i in range(nsteps):
        k1 = v_climb(R, g0*R0/R)
        k2 = v_climb(R + h*k1, g0*R0/(R + h*k1))
        R += 0.5*h*(k1 + k2)
    return R


def run(integrator):
    state = {"burgmag": burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 1.0, "rtol": 1.0, "rann": 2.0,
             "maxdt": DT, "nextdt": DT,   # climb needs seconds, not ns
             "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = make_loop(N)
    calforce = CalForce(state=state, force_mode='LineTension')
    mobility = MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1.0, Dv=Dv,
                           c0=c0, Omega=Omega, T=T, a_climb=rd*np.exp(0.5))
    timeint = TimeIntegration(state=state, integrator=integrator, dt=DT,
                              force=calforce, mobility=mobility)

    center = G.export_data()["nodes"]["positions"].mean(axis=0)
    g0, t, error = None, 0.0, 0.0
    steps = int(round(T_END/DT))
    for step in range(1, steps+1):
        calforce.NodeForce(G, state)
        mobility.Mobility(G, state)
        if g0 is None:
            pos = G.export_data()["nodes"]["positions"] - center
            er = pos/np.linalg.norm(pos, axis=1)[:, None]
            g0 = (state["nodeforces"]*er).sum(axis=1).mean() / (2*R*np.sin(np.pi/N))
        timeint.Update(G, state)
        t += timeint.dt

        pos = G.export_data()["nodes"]["positions"] - center
        radius = np.linalg.norm(pos[:, :2], axis=1)
        exact = reference(R, g0, t)
        error = max(error, abs(radius.mean()/exact - 1))
        if step % (steps//4) == 0:
            print("%-12s t = %7.0f s  dt = %.1f  R = %9.4f  exact = %9.4f  R spread = %.1e"
                  % (integrator, t, timeint.dt, radius.mean(), exact, np.ptp(radius)), flush=True)
    print("%-12s max relative error in R = %.3e" % (integrator, error))
    return error < 1e-3 and t > 0.99*T_END


if __name__ == "__main__":
    pyexadis.initialize()
    ok = [run(integrator) for integrator in ('EulerForward', 'Trapezoid')]
    print("PASS" if all(ok) else "FAIL")
    pyexadis.finalize()
