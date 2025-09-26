import numpy as np
from pyscf.lib.chkfile import load
from libdmet.utils import max_abs

rdm1_glob_3imps = np.load("12-GDMET-fc-hf-xfv-3imps-xmufit/rdm1_glob.npy")
print("rdm1_glob_3imps.shape", rdm1_glob_3imps.shape)

rdm1_glob_2imps = np.load("09-GDMET-fc-hf-2imps-xmufit-2/rdm1_glob.npy")
print("rdm1_glob_2imps.shape", rdm1_glob_2imps.shape)

diff = max_abs(rdm1_glob_3imps - rdm1_glob_2imps)
print("Max absolute difference between rdm1_glob_3imps and rdm1_glob_2imps:", diff) # 1e-8


# compare 04 and 06
from libdmet.system import integral





# # not freeze virtual orbitals, from 06-*
# imp0_dic = load("06-GDMET-fc-xfv-hf-2imps-xmufit/fdmet.h5", "imp_0")
# rdm1_imp = imp0_dic["rdm1_imp"]
# print("rdm1_imp.shape", rdm1_imp.shape)

# rdm1_glob = load("07-GDMET-fc-xfv-hf-2imps-xmufit-2/fdmet.h5", "results_iter_0")['rdm1_glob']
# print("rdm1_glob.shape", rdm1_glob.shape)
# nso = rdm1_glob.shape[-1]
# rdm1_a, rdm1_b = rdm1_glob[0, :nso//2, :nso//2], rdm1_glob[0, nso//2:, nso//2:]

# select_idx = np.arange(143, 148) # O 3d
# print("select_idx", select_idx)
# mask = np.ix_(select_idx, select_idx)
# print("rdm1_a[mask]\n", rdm1_a[mask])
# print("rdm1_b[mask]\n", rdm1_b[mask])

# imp0_dic_2 = load("04-GDMET-fc-hf-2imps-xmufit/fdmet.h5", "imp_0")
# rdm1_imp_2 = imp0_dic_2["rdm1_imp"]
# print("rdm1_imp_2.shape", rdm1_imp_2.shape)
# rdm1_glob2 = load("04-GDMET-fc-hf-2imps-xmufit/fdmet.h5", "results_iter_0")['rdm1_glob']
# print("rdm1_glob2.shape", rdm1_glob2.shape)
# nso = rdm1_glob2.shape[-1]
# rdm1_a2, rdm1_b2 = rdm1_glob2[0, :nso//2, :nso//2], rdm1_glob2[0, nso//2:, nso//2:]
# print("rdm1_a2[mask]\n", rdm1_a2[mask])
# print("rdm1_b2[mask]\n", rdm1_b2[mask])


# rdm1_a3, rdm1_b3 = rdm1_glob[1, :nso//2, :nso//2], rdm1_glob[1, nso//2:, nso//2:]
# print("rdm1_a3[mask]\n", rdm1_a3[mask])
# print("rdm1_b3[mask]\n", rdm1_b3[mask])
# rdm1_a4, rdm1_b4 = rdm1_glob2[1, :nso//2, :nso//2], rdm1_glob2[1, nso//2:, nso//2:]
# print("rdm1_a4[mask]\n", rdm1_a4[mask])
# print("rdm1_b4[mask]\n", rdm1_b4[mask])

# for i in range(rdm1_glob.shape[0]):
#     diff = max_abs(rdm1_glob[i] - rdm1_glob2[i])
#     print(f"diff between rdm1_glob[{i}] and rdm1_glob2[{i}]: {diff:.6f}")


# select_idx_re = select_idx + nso // 2
# mask_re = np.ix_(select_idx_re, select_idx_re)
# rdm1_b3_re = rdm1_glob[0][mask_re]
# print("rdm1_b3_re\n", rdm1_b3_re)