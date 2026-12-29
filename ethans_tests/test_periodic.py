import numpy as np
import test   # loop setup and parameters from test.py
from test import pyexadis, CalForce, MobilityLaw

if __name__ == "__main__":
    pyexadis.initialize()
    test.R = 50.0   # small box and wide core keep the Fourier sum affordable
    for kernel, a_climb in (('cai', 10.0), ('gu', 10.0)):
        print("kernel =", kernel, flush=True)
        state = {"burgmag": test.burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
                 "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
                 "use_glide_planes": 0, "enforce_glide_planes": 0}
        G = test.make_loop(50, L=200.0)
        CalForce(state=state, force_mode='LineTension').NodeForce(G, state)
        MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9, Dv=test.Dv,
                    c0=test.c0, Omega=test.Omega, T=test.T, a_climb=a_climb, kernel=kernel,
                    check_periodic=1).Mobility(G, state)
    pyexadis.finalize()