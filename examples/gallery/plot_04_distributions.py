"""
Network metrics per group
=========================

:func:`~brainfig.network_metric` gives one value per network for each subject;
:func:`~brainfig.plot_group_distributions` compares the groups with a permutation test per
network, corrected across networks.
"""
import brainfig as bf

data = bf.datasets.synthetic("aal116", n_subjects=20)
atlas = data.atlas

groups = {"Controls": bf.network_metric(data.controls, atlas, "within"),
          "Patients": bf.network_metric(data.patients, atlas, "within")}
p = bf.plot_group_distributions(groups, atlas, ylabel="Mean within-network FC", n_perm=2000)
print(dict(zip(p["names"], p["q"].round(3))))

# %%
# Graph measures work the same way, here participation at 15% density, as violins.
groups = {k: bf.network_metric(v, atlas, "participation", density=0.15)
          for k, v in (("Controls", data.controls), ("Patients", data.patients))}
p = bf.plot_group_distributions(groups, atlas, kind="violin", ylabel="Participation coefficient")
