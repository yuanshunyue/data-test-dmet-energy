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
from libdmet.dmet import rdmet, udmet

np.set_printoptions(4, linewidth=1000, suppress=True)
log.verbose = "DEBUG1"
lib.logger.TIMER_LEVEL = 5

start = time.time()

cell = read_poscar(fname="./CCO-2x2-frac.vasp")
cell.basis = {'Cu':'gth-szv-molopt-sr', 'O1': 'gth-szv-molopt-sr',
              'Ca':'gth-szv-molopt-sr'}
cell.pseudo = 'gth-pbe'
# cell.basis = {'Cu1':'cc-pvdz.dat', 'Cu2': 'cc-pvdz.dat', 'O1': 'cc-pvdz.dat',
#               'Ca':'cc-pvdz.dat'}
# cell.pseudo = {'Cu1': 'gth-pbe-q19', 'Cu2': 'gth-pbe-q19', 'O1': 'gth-pbe',
#                'Ca': 'gth-pbe'}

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

kpts_symm = cell.make_kpts(kmesh, with_gamma_point=True, wrap_around=True, 
                           space_group_symmetry=True, time_reversal_symmetry=True)

Lat = lattice.Lattice(cell, kmesh)
kpts = Lat.kpts
nao = Lat.nao
nkpts = Lat.nkpts

# gdf_fname = '/global/cfs/cdirs/m4010/zhcui/proj/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000_cmem/gdf_ints_CCO_442.h5'
# gdf_fname = '/central/groups/changroup/scratch/zhcui/cuprate_doping/pressure/CCO/gth-cc_new_2/ab_0.000/gdf_ints_CCO_442.h5'
gdf_fname = "../gdf_ints_szv.h5"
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
kmf.conv_tol = 1e-7
chk_fname = './CCO_UHF.chk'
kmf.chkfile = chk_fname
kmf.diis_space = 15
kmf.max_cycle = 1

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
scf_path = "../"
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
minao = 'gth-szv-molopt-sr'
# freeze Ca 3s3p, O1 2s as core orbitals
core_dic = {"Cu": [], "O1": ["2s"], "Ca": ["3s", "3p"]}
val_dic = {"Cu": ["4s", "4p", "3d"],
           "O1": ["2p"],
           "Ca": ["4s"]}
C_ao_iao, idx_core, idx_val, idx_virt = \
        make_lo.get_iao(kmf, minao=minao,
                        core_dic=core_dic, val_dic=val_dic, 
                        tol=1e-9, full_return=True)
ncore = len(idx_core)
nval = len(idx_val)
nvirt = len(idx_virt)
print ("ncore: ", ncore) # 24
print ("nval: ", nval) # 64
print ("nvirt: ", nvirt) # 0
print ("C_ao_iao shape: ", C_ao_iao.shape)

# Prepare  and save integrals
if os.path.exists("pre_xcore.npy"):
    dump_res = np.load("pre_xcore.npy", allow_pickle=True)
    (h0, h0_hf, hcore, hcore_hf, ovlp, 
    rdm1_core, rdm1_xcore,
    vj, vk, vxc, exc,
    C_ao_lo_xcore, idx_val_xcore, idx_virt_xcore, labels_xcore,
    nelec_xcore) = dump_res
else: 
    (h0, h0_hf, hcore, hcore_hf, ovlp, rdm1_core, rdm1_xcore,
        vj, vk, vxc, exc,
        C_ao_lo_xcore, idx_val_xcore, idx_virt_xcore, labels_xcore,
        nelec_xcore) = \
                udmet.prepare_integral(kmf, C_ao_iao, idx_core, idx_val, idx_virt)
    # dump
    dump_res = np.array([h0, h0_hf, hcore, hcore_hf, ovlp, 
                        rdm1_core, rdm1_xcore,
                        vj, vk, vxc, exc,
                        C_ao_lo_xcore, idx_val_xcore, idx_virt_xcore, labels_xcore,
                        nelec_xcore], dtype=object)
    np.save('./pre_xcore.npy', dump_res)

# check energy
print("e_nuc = %s" % kmf.energy_nuc())
print("h0 = %s" % h0)
# print("exc = %s" % exc)
E_ref = kmf.e_tot
# omega, alpha, hyb = pbc_hp.get_hybrid_param(kmf)
# print("omega = %s, alpha = %s, hyb = %s" % (omega, alpha, hyb))
hyb = 1.0
veff = vj[0] + vj[1] - vk * hyb
E_test = h0 + np.einsum('skpq, skqp ->', (hcore + veff*0.5), rdm1_xcore).real / nkpts
print("E_ref = %s" % E_ref)
print("E_test = %s" % E_test)
print("diff to E_ref = %s" % (E_test - E_ref))

# ***********************
# Prepare the indices of fitting orbitals
# ***********************
print("idx_val_xcore", idx_val_xcore)
print("idx_virt_xcore", idx_virt_xcore)
idx_spec_val = iao.get_idx_each(cell, labels=labels_xcore[idx_val_xcore], kind='atom')
Cu_idx_val = list(idx_spec_val["Cu"])
O1_idx_val = idx_spec_val["O1"]
Cu_O1_idx_val = idx_val_xcore[:len(Cu_idx_val) + len(O1_idx_val)]
ion_idx_val = idx_val_xcore[len(Cu_idx_val) + len(O1_idx_val):]

# idx_spec_virt = iao.get_idx_each(cell, labels=labels_xcore[idx_virt_xcore], kind='atom')
# print("len(idx_spec_virt)", len(idx_spec_virt)) # 0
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
Lat.build(idx_val=Cu_O1_idx_val, idx_virt=[], labels=labels_xcore)
Lat_ion.build(idx_val=ion_idx_val, idx_virt=[], labels=labels_xcore)

print("Lat.imp_idx", Lat.imp_idx)
print("Lat_ion.imp_idx", Lat_ion.imp_idx)

Cu_O1_vcor = vcor.UVcor(nao=nlo) # , imp_idx=tband_idx)
print("Cu_O1_vcor.get().shape", Cu_O1_vcor.get().shape)

# ***********************
# DMET
# ***********************
beta = 1000
common_kwargs = {'restricted': False, 'ghf': False,
                 'verbose': cell.verbose, "max_memory": cell.max_memory}
solver = cc_solver.CCSolver(beta=beta, 
                            tol=1e-6, tol_normt=1e-4,
                            level_shift=0.01, 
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
                                level_shift=0.01, alpha=1.0, diis_space=10,
                                krylov=True, approx_l=False, restart=False, use_mpi=False,
                                **common_kwargs)

solver = scf_solver.SCFSolver(beta=beta, tol=1e-8, **common_kwargs)
solver_ion = scf_solver.SCFSolver(beta=beta, tol=1e-8, **common_kwargs)
solvers = [solver, solver_ion]
solver_argss = [["C_lo_eo", ("calc_e_tot", True)]] # ,
                # ["C_lo_eo", ("calc_e_tot", True)]]


mydmet = udmet.UDMET([Lat, Lat_ion],
                     kmf, 
                     solvers=solvers, 
                     C_ao_lo=C_ao_lo_xcore, 
                     vcor=Cu_O1_vcor, 
                     # solver_argss=solver_argss, 
                     h0=h0, ovlp_ao=ovlp, hcore_ao=hcore, rdm1_ao=rdm1_xcore,
                     vj_ao=vj, vk_ao=vk, vxc_ao=vxc, nelec=nelec_xcore, 
                     load_mu_history=True,
                     rdm1_core_ao=rdm1_core
                     )
mydmet.beta = beta
mydmet.verbose = 5
mydmet.use_mpi = use_mpi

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
# mydmet.imp_idx = imp_idx_fit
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