#!/usr/bin/env python

"""
CCO using 2x2 cell. SZV basis. 
"""

use_mpi = False
if use_mpi:
    from mpi4pyscf.tools import mpi

import os, sys
import time
import numpy as np
import scipy.linalg as la
from pyscf.pbc import gto, scf, df, dft, cc
from pyscf import lib
from pyscf.pbc.lib import chkfile
from libdmet.system import lattice
from libdmet.utils import mdot, max_abs
from libdmet.utils.iotools import read_poscar
import libdmet.utils.logger as log
from libdmet.mean_field import pbc_helper as pbc_hp
from libdmet.basis import trans_1e
from libdmet.lo import iao, make_lo, lowdin
from libdmet.lo.lowdin import check_orthogonal, check_orthonormal, check_span_same_space

np.set_printoptions(4, linewidth=1000, suppress=True)
log.verbose = "DEBUG1"

start = time.time()

cell = read_poscar(fname="./CCO-2x2-frac.vasp")
cell.basis = {'Cu':'gth-szv-molopt-sr', 'O1': 'gth-szv-molopt-sr',
              'Ca':'gth-szv-molopt-sr'}
cell.pseudo = 'gth-pbe'
# cell.basis = {'Cu1':'cc-pvdz.dat', 'Cu2':'cc-pvdz.dat', 'O1': 'cc-pvdz.dat',
#               'Ca':'cc-pvdz.dat'}
# cell.pseudo = {'Cu1': 'gth-pbe-q19', 'Cu2': 'gth-pbe-q19', 'O1': 'gth-pbe',
#                'Ca': 'gth-pbe'}
# cell.exp_to_discard = 0.1
# cell.precision = 1e-14
cell.spin = 0 
cell.verbose = 5
cell.max_memory = 100000
cell.precision = 1e-14
cell.build()

kmesh = [2, 2, 2]
nkpts = np.prod(kmesh)
ncell = 1

# half-filling 
x_dop = 0.0
nelec_dop = np.round(x_dop * 4 * ncell * nkpts).astype(int)
if nelec_dop > 0:
    nelec_dop = nelec_dop // 2 * 2
else:
    nelec_dop = (nelec_dop + 1) // 2 * 2

doping = nelec_dop / (nkpts * 4 * ncell)
nelec0 = int(cell.nelectron)
cell.nelectron = (nelec0 * nkpts - nelec_dop) / nkpts
# cell.space_group_symmetry = True
# cell.symmorphic = True
cell.build(dump_input=False)

print ("doping:             ", doping)
print ("doping nelec:       ", nelec_dop)
print ("total electrons:    ", cell.tot_electrons(nkpts))
print ("nelec per cell:     ", cell.nelectron)
print ("total spin:         ", cell.spin)
print ("atom charges:       ", cell.atom_charges())
print ("atom charges total: ", cell.atom_charges().sum())

Lat = lattice.Lattice(cell, kmesh)
kpts = Lat.kpts
nao = Lat.nao
nkpts = Lat.nkpts

# kpts_symm = cell.make_kpts(kmesh, with_gamma_point=True, wrap_around=True, 
#                            space_group_symmetry=True, time_reversal_symmetry=True)

# gdf_fname = '/global/cfs/cdirs/m4010/zhcui/proj/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000_cmem/gdf_ints_CCO_442.h5'
# gdf_fname = '/central/groups/changroup/scratch/zhcui/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000/gdf_ints_CCO_442.h5'
# gdf_fname = '/central/groups/changroup/scratch/syuan/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000/gdf_ints_CCO_222.h5'
gdf_fname = './gdf_ints_szv.h5'
gdf = df.GDF(cell, kpts)
gdf._cderi_to_save = gdf_fname
gdf.use_mpi = use_mpi
if not os.path.exists(gdf_fname):
    from pyscf.df import aug_etb
    gdf_beta = 2.3
    gdf.auxbasis = aug_etb(cell, beta=gdf_beta)
    gdf.build()
    print("gdf built")

# kmf = scf.KUKS(cell, kpts_symm, exxdiv=None).density_fit()
# kmf.xc = 'pbe0'
# kmf.grids.level = 5
kmf = scf.KUHF(cell, kpts, exxdiv=None).density_fit()
# from pyscf.data.nist import HARTREE2EV
# sigma = 0.02 / HARTREE2EV
# kmf = pbc_hp.smearing_(kmf, sigma=sigma, method="fermi", tol=1e-12, fit_spin=True)
kmf.with_df = gdf
kmf.with_df._cderi = gdf_fname
kmf.conv_tol = 1e-6
chk_fname = './CCO_UHF.chk'
kmf.chkfile = chk_fname
kmf.diis_space = 15
kmf.max_cycle = 50
kmf.init_guess_breaksym = False

### make AFM guess
from libdmet.basis import trans_1e
from libdmet.lo import lowdin
kmf_no_symm = pbc_hp.kmf_symm_(kmf)
C_ao_lo = lowdin.lowdin_k(kmf_no_symm) # , pre_orth_ao='SCF')
dm0 = kmf_no_symm.get_init_guess(key='atom')
dm0_lo = trans_1e.trans_rdm1_to_lo(dm0, C_ao_lo, kmf_no_symm.get_ovlp())
dm0_lo_R = Lat.k2R(dm0_lo)
print ("before polarization")
Lat.mulliken_lo_R0(dm0_lo_R[:, 0])

Cu_3d = cell.search_ao_label("Cu 3dx2-y2")
Cu_3d_A = Cu_3d[:2]
Cu_3d_B = Cu_3d[2:]
dm0_lo_R[0, 0, Cu_3d_A, Cu_3d_A] *= 1.0
dm0_lo_R[0, 0, Cu_3d_B, Cu_3d_B]  = 0.0
dm0_lo_R[1, 0, Cu_3d_A, Cu_3d_A]  = 0.0
dm0_lo_R[1, 0, Cu_3d_B, Cu_3d_B] *= 1.0

dm0_lo = Lat.R2k(dm0_lo_R)
dm0 = trans_1e.trans_rdm1_to_ao(dm0_lo, C_ao_lo)
dm0_lo = trans_1e.trans_rdm1_to_lo(dm0, C_ao_lo, kmf_no_symm.get_ovlp())
dm0_lo_R = Lat.k2R(dm0_lo)
print ("after polarization")
Lat.mulliken_lo_R0(dm0_lo_R[:, 0])

# # data = chkfile.load(chk_fname, 'scf')
# # kmf.__dict__.update(data)
# # dm0 = kmf.make_rdm1()

# # data = chkfile.load("../../CCO_UHF.chk", "scf")
# # kmf.__dict__.update(data)
# # kmf_no_symm = pbc_hp.kmf_symm_(kmf)
# # dm0 = kmf_no_symm.make_rdm1()
# dm0 = np.load("../../rdm1.npy")
# print("dm0.shape", dm0.shape)

# dm0 = dm0[:, kpts_symm.ibz2bz]
print('dm0 shape:', dm0.shape)
print('mf afm guess dm_a - dm_b: %s' %(max_abs(dm0[0] - dm0[1])))

kmf.kernel(dm0=dm0)

# Lat.analyze(kmf, pre_orth_ao='def2-svp-atom')
# Lat.analyze(kmf) #, pre_orth_ao='scf')

kmf = pbc_hp.kmf_symm_(kmf)
Lat.analyze(kmf) # , pre_orth_ao='SCF')

print('S^2 = %s, 2S+1 = %s' % kmf.spin_square())
rdm1 = kmf.make_rdm1()
print("dm_a - dm_b: %s" % (max_abs(rdm1[0] - rdm1[1])))
np.save("rdm1.npy", rdm1)
np.save("hcore.npy", kmf.get_hcore())
np.save("ovlp.npy", kmf.get_ovlp())
np.save("fock.npy", kmf.get_fock())
