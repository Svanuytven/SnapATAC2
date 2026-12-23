===========
Tools: `tl`
===========
.. currentmodule:: snapatac2

Any transformation of the data matrix that is not *preprocessing*.
In contrast to a *preprocessing* function, a *tool* usually adds an easily
interpretable annotation to the data matrix, which can then be visualized with
a corresponding plotting function.

Embeddings
~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.spectral
   tl.multi_spectral
   tl.umap

Clustering
~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.leiden
   tl.kmeans
   tl.dbscan
   tl.hdbscan

Peak calling
~~~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.pseudobulk
   tl.macs3
   tl.reproducible_peaks
   tl.annotate_peaks
   tl.merge_peaks

Differential analysis
~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.marker_features
   tl.get_markers
   tl.diff_pseudobulk
   tl.marker_regions
   tl.diff_test

Co-accessibility and gene links
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.co_accessibility
   tl.link_peaks_to_genes
   tl.peak_to_gene_links

Motif analysis
~~~~~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.match_motifs
   tl.match_regions
   tl.region_enrichment
   tl.motif_enrichment
   tl.background_peaks
   tl.chromvar
   tl.variable_motifs
   tl.tf_regulators

Network analysis (beta)
~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.init_network_from_annotation
   tl.add_cor_scores
   tl.add_regr_scores
   tl.add_tf_binding
   tl.link_tf_to_gene
   tl.prune_network

Utilities
~~~~~~~~~

.. autosummary::
   :toctree: _autosummary

   tl.aggregate_X
   tl.aggregate_cells
   tl.smooth
