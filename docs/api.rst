API reference
=============

.. currentmodule:: brainfig

Atlases and data
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Atlas
   load_matrix
   Connectivity
   is_directed
   datasets.synthetic

Matrices and chords
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   plot_matrix
   plot_network_matrix
   plot_network_strength
   plot_chord
   plot_circle_chord
   reorder
   network_matrix
   network_strength
   top_edges

Brain views
-----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   brain.plot_brain
   brain.plot_brain_glass
   brain.plot_brain_nodes
   brain.plot_brain_edges
   brain.paint
   brain.atlas_image

Graph measures and coupling
---------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   plot_degree
   plot_hubs
   degree
   participation
   within_module_z
   threshold
   network_metric
   sc_fc_coupling
   plot_sc_fc_scatter

Group statistics
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   plot_group_difference
   plot_group_distributions
   permutation_test
   fdr
   bh_adjust
   nbs
   NBSResult

Figures and style
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Plot
   panels
   label_panels
   paper
   figsize
   savefig
   shared_limits
   lighten

Interactive (Jupyter)
---------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   interactive.chord
   interactive.matrix
   interactive.brain
   interactive.group
