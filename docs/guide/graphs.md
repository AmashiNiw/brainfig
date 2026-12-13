# Hubs, SC–FC coupling and group statistics

## Degree and hubs

```python
bf.plot_degree(fc, atlas, density=0.1)                 # degree per ROI by network; hubs > mean + 1 SD named
bf.plot_hubs(fc, atlas, density=0.1, z_hub=1.5)        # participation vs within-network degree z
bf.degree(fc, density=0.1); bf.participation(fc, atlas); bf.within_module_z(fc, atlas)
```

![Degree and hub roles](../images/degree_hubs.png)

Graph measures work on undirected matrices. They keep one of:
- the strongest `density` share of edges,
- the edges `>= value`,
- all positive edges, if neither is given.

The atlas networks are the modules for participation and within-network degree, following Guimerà and Amaral (2005), whose hub cut-off is z ≥ 2.5. {func}`~brainfig.plot_degree` also takes one value per ROI, e.g. a group's mean degree.

## SC–FC coupling

```python
coupling = bf.sc_fc_coupling(sc, fc)                   # per ROI; (subjects, N) for stacks
bf.plot_sc_fc_scatter(sc, fc, atlas)                   # every edge; within-network edges coloured
bf.plot_sc_fc_scatter(sc, fc, atlas, rois=["Precuneus_L", "Thalamus_L"])   # one panel per ROI
bf.brain.plot_brain(coupling, atlas)                   # coupling on the cortex
```

![SC–FC scatter, all edges and per ROI](../images/sc_fc_scatter.png)

A ROI's coupling is the Spearman correlation between its SC and FC profiles, using only the ROIs it is structurally connected to (Baum et al. 2020, *PNAS*).
`method="pearson"` and `exclude_zero=False` change that.

## Network-Based Statistic

```python
res = bf.nbs(ctrl, pd, threshold=3.0, n_perm=5000)
res        # <NBSResult t > 3 (both), 7 components; significant at 0.05: 167 edges (p = 0.002)>
bf.plot_group_difference(ctrl.mean(0), pd.mean(0), atlas, mask=res.mask)
bf.brain.plot_brain_edges(res.t * res.mask, atlas, absolute=True, threshold=1e-9)
```

{func}`~brainfig.nbs` follows Zalesky et al. (2010):
1. Each edge gets a two-sample t statistic.
2. Edges above `threshold` form connected components.
3. A component's p value is how often a random relabelling of the groups gives a component at least that large. This controls the family-wise error over components.

`tail="greater"` or `"less"` tests one direction.

## Distributions per network

```python
groups = {"Controls": bf.network_metric(ctrl, atlas, "within"),    # (subjects, networks)
          "Patients": bf.network_metric(pd, atlas, "within")}
bf.plot_group_distributions(groups, atlas, ylabel="Mean within-network FC")
```

![Group distributions per network](../images/group_distributions.png)

{func}`~brainfig.network_metric` gives one value per network for each subject:
- `"within"` and `"between"`: mean edge weight inside the network, or between it and the other networks.
- `"strength"`, `"degree"`, `"participation"`: the mean over the network's ROIs.

{func}`~brainfig.plot_group_distributions` takes any `{group: (subjects, K)}` values.
With two groups, each column gets a permutation test, with Benjamini–Hochberg correction across columns. {func}`~brainfig.bh_adjust` gives the q values.
