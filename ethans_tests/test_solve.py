import time
import numpy as np
import test   # loop setup and parameters from test.py
from test import pyexadis, CalForce, MobilityLaw

N, R = 200, test.R


def check(L, ngrid):
    state = {"burgmag": test.burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = test.make_loop(N, L=L, periodic=1)
    CalForce(state=state, force_mode='LineTension').NodeForce(G, state)
    mobility = MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9,
                           Dv=test.Dv, c0=test.c0, Omega=test.Omega, T=test.T,
                           a_climb=test.rd*np.exp(0.5), ngrid=ngrid, verbose=1)
    start = time.time()
    mobility.Mobility(G, state)
    seconds = time.time() - start

    start = time.time()
    mobility.Mobility(G, state)    # solves again, reusing the cached kernel
    again = time.time() - start

    th = 2*np.pi*np.arange(N)/N
    er = np.c_[np.cos(th), np.sin(th), np.zeros(N)]
    v = (state["nodevels"]*er).sum(axis=1)

    # Isolated loop, then the correction for the periodic images and the
    # uniform background (the k = 0 mode) in a cubic box of side L
    g = (state["nodeforces"]*er).sum(axis=1).mean() / (2*R*np.sin(np.pi/N))
    K = 2*np.log(8*R/test.rd)
    v_inf = 4*np.pi*(test.Dv/test.burgmag**2)/K * (test.c0 - test.c0*np.exp(-g*test.Omega/(test.kB*test.T)))
    corr = 2*np.pi*R/L * (2.837297 - 4*np.pi/3*(R/L)**2)
    v_exact = v_inf * K/(K - corr)

    error = np.abs(v/v_exact - 1).max()
    print("L = %6.0f  ngrid = %3d  v_cl = %.6e  exact = %.6e  (isolated %.6e)  error = %.3e  time = %.2f s, again %.2f s"
          % (L, ngrid, v.mean(), v_exact, v_inf, error, seconds, again), flush=True)
    return error


if __name__ == "__main__":
    pyexadis.initialize()
    errors = [check(L, ngrid) for L in (2000.0, 4000.0) for ngrid in (32, 64, 128)]
    print("PASS" if max(errors[2], errors[5]) < 1e-2 else "FAIL")
    pyexadis.finalize()