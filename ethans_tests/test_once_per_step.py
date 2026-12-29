import os, sys, subprocess, tempfile
import numpy as np
from test import *   # loop setup and parameters from test.py
from pyexadis_base import TimeIntegration, SimulateNetworkPerf

STEPS = 3


def run(mode):
    state = {"burgmag": burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "rtol": 1.0, "rann": 2.0,
             "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = make_loop(50)
    calforce = CalForce(state=state, force_mode='LineTension')
    mobility = MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9, Dv=Dv,
                           c0=c0, Omega=Omega, T=T, a_climb=rd*np.exp(0.5), verbose=1)
    integrator = 'Trapezoid' if mode == 'driver' else mode
    timeint = TimeIntegration(state=state, integrator=integrator,
                              force=calforce, mobility=mobility)

    if mode == 'driver':   # C++ driver (driver.cpp)
        sim = SimulateNetworkPerf(state=state, calforce=calforce, mobility=mobility,
                                  timeint=timeint, num_steps=STEPS, print_freq=1,
                                  burgmag=burgmag, write_freq=STEPS, write_dir=tempfile.mkdtemp())
        sim.run(G, state)
    else:                  # Python path
        for step in range(STEPS):
            calforce.NodeForce(G, state)
            mobility.Mobility(G, state)
            timeint.Update(G, state)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        pyexadis.initialize()
        run(sys.argv[1])
        pyexadis.finalize()
        sys.exit(0)

    ok = True
    for mode in ('Trapezoid', 'RKF', 'driver'):
        # run in a subprocess to be able to read the C++ output
        out = subprocess.run([sys.executable, __file__, mode],
                             capture_output=True, text=True)
        solves = out.stdout.count("BiCGSTAB:")
        reuses = out.stdout.count("reusing v_cl")
        print("%-9s  steps = %d  solves = %d  reuses = %d" % (mode, STEPS, solves, reuses))
        if out.returncode != 0:
            print(out.stdout[-2000:], out.stderr[-2000:])
        ok = ok and out.returncode == 0 and solves == STEPS and reuses >= STEPS
    assert ok, "expected exactly one solve per step"
    print("PASS")