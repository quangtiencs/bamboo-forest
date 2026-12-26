Core parameters
===============

The core accepts a flat JSON object of parameters per model kind and rejects
unknown keys. The lists below are generated from the core at documentation build
time (``bamboo_forest.param_names``). The Python estimators map scikit-learn names onto
them (``n_estimators`` → ``n_trees``/``n_iter``, ``max_leaf_nodes`` →
``max_leaves``, ``random_state`` → ``seed``).

forest
   .. bamboo-forest-params:: forest

boost
   .. bamboo-forest-params:: boost

rank
   .. bamboo-forest-params:: rank

probreg
   .. bamboo-forest-params:: probreg

causal
   .. bamboo-forest-params:: causal

survival
   .. bamboo-forest-params:: survival

isolation
   .. bamboo-forest-params:: isolation

embedding
   .. bamboo-forest-params:: embedding

density
   .. bamboo-forest-params:: density

arf
   .. bamboo-forest-params:: arf

spectral
   .. bamboo-forest-params:: spectral
