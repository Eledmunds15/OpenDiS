import os, sys
import numpy as np

root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path += [os.path.join(root, 'python'), os.path.join(root, 'core/exadis/python')]
import pyexadis
from pyexadis_base import ExaDisNet, DisNetManager, NodeConstraints, CalForce, MobilityLaw


def make_loop(N=50, R=200.0, L=2000.0):
    cell = pyexadis.Cell(h=L*np.eye(3), is_periodic=[0, 0, 0])
    th = 2*np.pi*np.arange(N)/N
    pos = np.array(cell.center()) + R*np.c_[np.cos(th), np.sin(th), np.zeros(N)]
    nodes = np.c_[pos, np.full(N, NodeConstraints.UNCONSTRAINED)]
    b = np.array([0.0, 0.0, 1.0])
    segs = []
    for i in range(N):
        j = (i+1) % N
        plane = np.cross(pos[j]-pos[i], b)
        segs.append([i, j, *b, *(plane/np.linalg.norm(plane))])
    return DisNetManager(ExaDisNet(cell, nodes, np.array(segs)))


def velocities(law, **kwargs):
    state = {"burgmag": 2.55e-10, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    N = make_loop()
    CalForce(state=state, force_mode='LineTension').NodeForce(N, state)
    MobilityLaw(state=state, mobility_law=law, **kwargs).Mobility(N, state)
    return state["nodevels"]


if __name__ == "__main__":
    pyexadis.initialize()
    v_glide = velocities('GLIDE', Mglide=1.0)
    v_climb = velocities('GLIDE_CLIMB_FFT', Mglide=1.0, Dv=1e-15, c0=1e-6,
                         Omega=1.18e-29, T=600.0, a_climb=np.exp(0.5), verbose=1)
    print("max |v| =", np.abs(v_glide).max())
    print("max difference =", np.abs(v_climb - v_glide).max())
    assert np.allclose(v_climb, v_glide, rtol=1e-12, atol=0.0)
    print("PASS")
    pyexadis.finalize()