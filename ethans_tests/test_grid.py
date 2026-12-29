import numpy as np
import test   # parameters from test.py
from test import pyexadis, ExaDisNet, DisNetManager, NodeConstraints, CalForce, MobilityLaw


def make_tilted_loop(box, N=50, R=50.0):
    """Loop tilted with respect to the grid, so no symmetry hides errors"""
    cell = pyexadis.Cell(h=np.diag(box), is_periodic=[1, 1, 1])
    n = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)     # loop normal = Burgers vector
    e1 = np.cross(n, [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    th = 2*np.pi*np.arange(N)/N
    pos = np.array(cell.center()) + R*(np.cos(th)[:, None]*e1 + np.sin(th)[:, None]*e2)
    nodes = np.c_[pos, np.full(N, NodeConstraints.UNCONSTRAINED)]
    segs = []
    for i in range(N):
        j = (i+1) % N
        plane = np.cross(pos[j]-pos[i], n)
        segs.append([i, j, *n, *(plane/np.linalg.norm(plane))])
    return DisNetManager(ExaDisNet(cell, nodes, np.array(segs)))


def check(box, ngrid, rc):
    state = {"burgmag": test.burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = make_tilted_loop(box)
    CalForce(state=state, force_mode='LineTension').NodeForce(G, state)
    MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9, Dv=test.Dv,
                c0=test.c0, Omega=test.Omega, T=test.T, a_climb=10.0,
                ngrid=ngrid, rc=rc, near_factor=2, check_grid=1).Mobility(G, state)


if __name__ == "__main__":
    pyexadis.initialize()
    for box in ([200.0, 200.0, 200.0], [200.0, 240.0, 160.0]):
        print("box =", box, "\n fixed rc, finer grid:", flush=True)
        for ngrid in (32, 64, 128):
            check(box, ngrid, 15.0)
        print(" rc = 4H (the default):", flush=True)
        for ngrid in (32, 64, 128):
            check(box, ngrid, -1.0)
    pyexadis.finalize()