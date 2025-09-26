#!/usr/bin/env python

"""
CCO using SC cell. UDMET. 
"""

use_mpi = False
if use_mpi:
    from mpi4pyscf.tools import mpi
import os, sys
import time
import numpy as np
from pyscf.pbc import gto, scf, df, dft, cc
from pyscf import lib
from pyscf.pbc.lib import chkfile

from libdmet.system import lattice
from libdmet.utils.misc import mdot, max_abs, search_idx1d
from libdmet.utils.iotools import read_poscar
import libdmet.utils.logger as log
from libdmet.basis import trans_1e

from libdmet.lo import iao, make_lo, lowdin
from libdmet.lo.lowdin import check_orthogonal, check_orthonormal, check_span_same_space
from libdmet.mean_field import pbc_helper as pbc_hp
from libdmet.mean_field import mfd, vcor
from libdmet.solver import scf_solver, cc_solver
from libdmet.dmet import rdmet, udmet, gdmet

np.set_printoptions(4, linewidth=1000, suppress=True)
log.verbose = "DEBUG1"
lib.logger.TIMER_LEVEL = 5

start = time.time()

cell = read_poscar(fname="./CCO-2x2-frac.vasp")
cell.basis = {'Cu1':'cc-pvdz.dat', 'Cu2': 'cc-pvdz.dat', 'O1': 'cc-pvdz.dat',
              'Ca':'cc-pvdz.dat'}
cell.pseudo = {'Cu1': 'gth-pbe-q19', 'Cu2': 'gth-pbe-q19', 'O1': 'gth-pbe',
               'Ca': 'gth-pbe'}

cell.spin = 0
cell.verbose = 5
cell.max_memory = 400000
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

cell.space_group_symmetry = True
cell.symmorphic = True
cell.build(dump_input=False)

print ("doping:             ", doping)
print ("doping nelec:       ", nelec_dop)
print ("total electrons:    ", cell.tot_electrons(nkpts))
print ("nelec per cell:     ", cell.nelectron)
print ("total spin:         ", cell.spin)
print ("atom charges:       ", cell.atom_charges())
print ("atom charges total: ", cell.atom_charges().sum())

# kpts_symm = cell.make_kpts(kmesh, with_gamma_point=True, wrap_around=True, 
#                            space_group_symmetry=True, time_reversal_symmetry=True)

Lat = lattice.Lattice(cell, kmesh)
kpts = Lat.kpts
nao = Lat.nao
nkpts = Lat.nkpts

gdf_fname = '/central/groups/changroup/scratch/syuan/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000/gdf_ints_CCO_222.h5'
gdf = df.GDF(cell, kpts)
gdf._cderi_to_save = gdf_fname
gdf.use_mpi = use_mpi

# kmf = scf.KUKS(cell, kpts_symm, exxdiv=None).density_fit()
# kmf.grids.level = 5
# kmf.xc = "pbe0"
kmf = scf.KUHF(cell, kpts, exxdiv=None).density_fit()
kmf.init_guess_breaksym = False
# from pyscf.data.nist import HARTREE2EV
# sigma = 0.2 / HARTREE2EV
# beta = 1000.0
# kmf = pbc_hp.smearing_(kmf, sigma=sigma, method="fermi", tol=1e-12)
kmf.with_df = gdf
kmf.with_df._cderi = gdf_fname
kmf.conv_tol = 1e-8
chk_fname = './CCO_UHF.chk'
kmf.chkfile = chk_fname
kmf.diis_space = 15
kmf.max_cycle = 50
kmf.init_guess_breaksym = False

# kmf_no_symm = pbc_hp.kmf_symm_(kmf)
# dm0 = kmf_no_symm.get_init_guess(key='atom')
# dm0 = dm0[kpts_symm.ibz2bz]
# print("dm0.shape", dm0.shape)

# kmf.kernel(dm0=dm0)
# kmf = pbc_hp.kmf_symm_(kmf)
# np.save("ovlp_mf.npy", kmf.get_ovlp())
# np.save("hcore_mf.npy", kmf.get_hcore())
# assert False

###########################################################################
scf_path = "../scf/"
data = chkfile.load(scf_path + "/CCO_UHF.chk", "scf")
kmf.__dict__.update(data)

kmf = pbc_hp.kmf_symm_(kmf)

kmf = Lat.symmetrize_kmf(kmf)
ovlp = Lat.symmetrize_lo(np.load(scf_path+"./ovlp.npy"))
hcore = Lat.symmetrize_lo(np.load(scf_path+"./hcore.npy"))
rdm1 = np.asarray(kmf.make_rdm1())
rdm1 = Lat.symmetrize_lo(rdm1)

print("rdm1.shape", rdm1.shape) # (2, 32, 308, 308)

kmf.get_hcore = lambda *args: hcore
kmf.get_ovlp = lambda *args: ovlp

mo_coeff = np.asarray(kmf.mo_coeff)
mo_occ = np.asarray(kmf.mo_occ)

# ***********************
# Construct IAO
# ***********************
minao = 'ccpvdz-atom-iao.dat'
basis_core = "ccpvdz-atom-iao-core.dat"
basis_val = "ccpvdz-atom-iao-val.dat"

pmol = iao.reference_mol(cell, minao=minao)
pmol_core, pmol_val = iao.build_pmol_core_val(pmol, basis_core, basis_val)

C_ao_iao, idx_core, idx_val, idx_virt = \
        make_lo.get_iao(kmf, minao=minao,
                        pmol_core=pmol_core, pmol_val=pmol_val,
                        tol=1e-9, full_return=True)

ncore = len(idx_core)
nval = len(idx_val)
nvirt = len(idx_virt)
print ("ncore: ", ncore) # 40
print ("nval: ", nval) # 64
print ("nvirt: ", nvirt) # 204
print ("C_ao_iao shape: ", C_ao_iao.shape)

# Prepare  and save integrals
kmf.verbose = 6
(gkmf, E0, hcore_hf_add,
    ghcore_xcore, govlp, grdm1_core, grdm1_xcore,
    gvj_xcore, gvk_xcore, gvxc_ao, exc,
    C_ao_lo_xcore, idx_val_xcore, idx_virt_xcore, labels_xcore,
    nelec_xcore, mu) = \
    gdmet.prepare_integral(kmf, C_ao_iao, idx_core, idx_val, idx_virt) # , beta=beta)

# ***********************
# Prepare the indices of fitting orbitals
# ***********************
print("idx_val_xcore", idx_val_xcore)
print("idx_virt_xcore", idx_virt_xcore)
idx_spec_val = iao.get_idx_each(cell, labels=labels_xcore[idx_val_xcore], kind='atom')
Cu_idx_val = list(idx_spec_val["Cu1"]) + list(idx_spec_val["Cu2"])
O1_idx_val = idx_spec_val["O1"]
Cu_O1_idx_val = idx_val_xcore[:len(Cu_idx_val) + len(O1_idx_val)]
ion_idx_val = idx_val_xcore[len(Cu_idx_val) + len(O1_idx_val):]

idx_spec_virt = iao.get_idx_each(cell, labels=labels_xcore[idx_virt_xcore], kind='atom')
Cu_idx_virt = list(idx_spec_virt["Cu1"]) + list(idx_spec_virt["Cu2"])
O1_idx_virt = idx_spec_virt["O1"]
# Cu_O1_idx_virt = idx_virt_xcore[:len(Cu_idx_virt) + len(O1_idx_virt)]
ion_idx_virt = idx_virt_xcore[len(Cu_idx_virt) + len(O1_idx_virt):]

# freeze virtual orbitals to be consistent with GDMET
frozen = ["Cu1 4f", "Cu2 4f",
          "O1 3d", "O2 3d"]
Cu_O1_idx_virt = []
idx_spec = iao.get_idx_each(cell, labels=labels_xcore, kind='atom')
Cu_idx = list(idx_spec["Cu1"]) + list(idx_spec["Cu2"])
O1_idx = idx_spec["O1"]
Cu_O1_idx = np.append(Cu_idx, O1_idx)
count = 0
frozen_virt_idx = []
for idx in Cu_O1_idx:
    if not idx in Cu_O1_idx_val:
        fr = np.any([lab in labels_xcore[idx] for lab in frozen])
        if fr:
            count += 1
            frozen_virt_idx.append(idx)
            pass
        else:
            Cu_O1_idx_virt.append(idx)
print ("count frozen virtual orbitals: ", count) # 68
print("frozen_virt_idx", *frozen_virt_idx)
from libdmet.utils import format_idx
print("frozen_virt_idx", format_idx(frozen_virt_idx))

# vcor only fit t_band
idx_all = iao.get_idx_each(cell, labels=labels_xcore, kind='all')
idx_x = iao.get_idx_each(cell, labels=labels_xcore, kind='atom nlm')
Cu_3band = list(idx_x["Cu1 3dx2-y2"]) + list(idx_x["Cu2 3dx2-y2"])

tband_idx = Cu_3band \
          + list(idx_all["4 O1 2py   "])     + list(idx_all["5 O1 2px   "])\
          + list(idx_all["6 O1 2py   "])     + list(idx_all["7 O1 2px   "])\
          + list(idx_all["8 O1 2px   "])     + list(idx_all["9 O1 2py   "])\
          + list(idx_all["10 O1 2px   "])     + list(idx_all["11 O1 2py   "])


# ***********************
# Separate Cu_O1 and Ca
# ***********************
NCORE = ncore
NLO = nval + nvirt
nlo = NLO

cell_lo = cell.copy()
cell_lo.nelectron = cell_lo.nelectron - NCORE * 2
cell_lo.nao_nr = lambda *args: NLO
cell_lo.build()
print ("original nelectron (LO)", cell_lo.nelectron)

Lat = lattice.Lattice(cell_lo, kmesh)
Lat_ion = lattice.Lattice(cell_lo, kmesh)

# SY FIXME: warning: imp_idx is beyond the first cell nlo
Lat.build(idx_val=Cu_O1_idx_val, idx_virt=Cu_O1_idx_virt, labels=labels_xcore)
Lat_ion.build(idx_val=ion_idx_val, idx_virt=ion_idx_virt, labels=labels_xcore)

# print("Lat.imp_idx", Lat.imp_idx)
# print("Lat_ion.imp_idx", Lat_ion.imp_idx)

imp_idx_fit = tband_idx
print("imp_idx_fit", imp_idx_fit)

Cu_O1_vcor = vcor.UBVcor(nao=nlo, imp_idx=tband_idx)
print("Cu_O1_vcor.get().shape", Cu_O1_vcor.get().shape)

beta = 1000
common_kwargs = {'restricted': False, 'ghf': True,
                 'verbose': cell.verbose, "max_memory": cell.max_memory}
# solver = scf_solver.SCFSolver(beta=beta, tol=1e-8, **common_kwargs)
# solver_ion = scf_solver.SCFSolver(beta=beta, tol=1e-8, **common_kwargs)
# solvers = [solver, solver_ion]
solver = cc_solver.CCSolver(beta=beta, 
                            tol=1e-6, tol_normt=1e-4,
                            level_shift=0.1, 
                            alpha=1.0,
                            diis_space=10, 
                            krylov=True, 
                            approx_l=False, 
                            restart_ovlp_tol=0.5, 
                            restart=True,
                            use_mpi=use_mpi,
                            **common_kwargs)
solver_ion = cc_solver.CCSolver(beta=beta,
                                tol=1e-6, tol_normt=1e-4,
                                level_shift=0.1, alpha=1.0, diis_space=10,
                                krylov=True, approx_l=False, restart=False, use_mpi=False,
                                **common_kwargs)
solvers = [solver, solver_ion]
solver_argss = [["C_lo_eo", ("calc_e_tot", True)],
                ["C_lo_eo", ("calc_e_tot", True)]]


mydmet = gdmet.GDMET([Lat, Lat_ion], 
                     gkmf, 
                     solvers=solvers, 
                     solver_argss=solver_argss,
                     C_ao_lo=C_ao_lo_xcore, 
                     vcor=Cu_O1_vcor, 
                     h0=E0, hcore_hf_add=hcore_hf_add,
                     govlp_ao=govlp, ghcore_ao=ghcore_xcore,
                     grdm1_ao=grdm1_xcore,
                     gvj_ao=gvj_xcore, gvk_ao=gvk_xcore,
                     gvxc_ao=gvxc_ao,
                     nelec=nelec_xcore,
                     load_mu_history=True,
                     grdm1_core_ao=grdm1_core,
                     mu=mu
                     )
mydmet.beta = beta
mydmet.verbose = 5
mydmet.use_mpi = use_mpi
mydmet.frozen_virt_idx = frozen_virt_idx

mydmet.int_bath = True
mydmet.charge_self_consistency = False
mydmet.check_rdm1_without_diis = True

mydmet.mu_fit = False
mydmet.nelec_embs_given = 'val'
# mydmet.mu_solver_args['init_step'] = 0.02
# mydmet.mu_solver_args['max_step'] = 1.0
# mydmet.mu_solver_args['tol'] = 1e-3
# mydmet.mu_solver_args['nquad_max'] = 2

# fit
mydmet.fit_vcor_dual = True
mydmet.imp_idx = imp_idx_fit
mydmet.imp_fit = True
mydmet.fit_method = "BFGS"
mydmet.ytol = 1e-1
mydmet.gtol = 1e-1
mydmet.fit_max_cycle = 300
mydmet.fit_kwargs = {"max_stepsize": 0.001}
mydmet.fit_kwargs["bogo_only"] = False
mydmet.fit_kwargs["test_grad"] = True
mydmet.fit_kwargs["full_param"] = True
mydmet.fit_kwargs['fit_nelec_from_rdm1'] = False # SY NOTE: for dual fit

mydmet.find_eff_beta = False

# mydmet.calc_e_tot = False
mydmet.max_cycle = 1
mydmet.tol_energy = 1e-5
mydmet.tol_rdm1 = 1e-4

mydmet.dump_flags()

mydmet.kernel()
mydmet._finalize()

print("\nE (DMET): %s \n" % (mydmet.e_tot))