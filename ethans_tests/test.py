import os, sys
import numpy as np

root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path += [os.path.join(root, 'python'), os.path.join(root, 'core/exadis/python')]
import pyexadis
from pyexadis_base import ExaDisNet, DisNetManager, NodeConstraints, CalForce, MobilityLaw

kB = 1.380649e-23
burgmag, Dv, c0, Omega, T = 2.55e-10, 1e-15, 1e-6, 1.18e-29, 600.0
R, rd = 200.0, 1.0


def make_loop(N, L=2000.0, periodic=0):
    cell = pyexadis.Cell(h=L*np.eye(3), is_periodic=[periodic]*3)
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


def loop_error(N):
    state = {"burgmag": burgmag, "mu": 54.6e9, "nu": 0.324, "a": 1.0,
             "maxseg": 100.0, "minseg": 5.0, "applied_stress": np.zeros(6),
             "use_glide_planes": 0, "enforce_glide_planes": 0}
    G = make_loop(N)
    CalForce(state=state, force_mode='LineTension').NodeForce(G, state)
    # Glide is made negligible: its (large) tangential velocity on this loop
    # otherwise adds round-off noise to the (tiny) climb velocity
    MobilityLaw(state=state, mobility_law='GLIDE_CLIMB_FFT', Mglide=1e-9, Dv=Dv, c0=c0,
                Omega=Omega, T=T, a_climb=rd*np.exp(0.5), verbose=1).Mobility(G, state)

    th = 2*np.pi*np.arange(N)/N
    er = np.c_[np.cos(th), np.sin(th), np.zeros(N)]   # outward = climb direction
    v = (state["nodevels"]*er).sum(axis=1)

    # g = climb force per length / b_e, with b_e = 1
    g = (state["nodeforces"]*er).sum(axis=1).mean() / (2*R*np.sin(np.pi/N))
    v_exact = 2*np.pi*(Dv/burgmag**2)/np.log(8*R/rd) * (c0 - c0*np.exp(-g*Omega/(kB*T)))

    error = np.abs(v/v_exact - 1).max()
    print("N = %4d  v_cl = %.6e  exact = %.6e  error = %.3e" % (N, v.mean(), v_exact, error))
    return error


if __name__ == "__main__":
    pyexadis.initialize()
    errors = [loop_error(N) for N in (50, 100, 200, 400)]
    ratios = [errors[i]/errors[i+1] for i in range(len(errors)-1)]
    print("error ratios:", np.round(ratios, 2))
    assert errors[-1] < 1e-5 and min(ratios) > 3.5
    print("PASS")
    pyexadis.finalize()