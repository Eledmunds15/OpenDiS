import numpy as np
import test   # parameters from test.py
from test import pyexadis, CalForce, MobilityLaw
from test_grid import make_tilted_loop


def check(box, ngrid, kernel, near_factor=5, a_climb=5.0):
    state = {"burgmag": test.burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = make_tilted_loop(box)
    CalForce(state=state, force_mode='LineTension').NodeForce(G, state)
    MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9, Dv=test.Dv,
                c0=test.c0, Omega=test.Omega, T=test.T, a_climb=a_climb, kernel=kernel,
                ngrid=ngrid, near_factor=near_factor, check_fft=1).Mobility(G, state)


if __name__ == "__main__":
    pyexadis.initialize()
    for kernel in ('cai', 'gu'):
        print("kernel =", kernel, flush=True)
        # rc = 4H = 800/ngrid; the cutoff must stay below half the box
        check([200.0]*3, 64, kernel, near_factor=5)
        check([200.0]*3, 128, kernel, near_factor=5)
    pyexadis.finalize()