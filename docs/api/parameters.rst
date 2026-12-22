Core parameters
===============

The core accepts a flat JSON object of parameters per model kind and rejects
unknown keys. The lists below are generated from the core at documentation build
time (``bamboo.param_names``). The Python estimators map scikit-learn names onto
them (``n_estimators`` → ``n_trees``/``n_iter``, ``max_leaf_nodes`` →
``max_leaves``, ``random_state`` → ``seed``).

forest
   .. bamboo-params:: forest

boost
   .. bamboo-params:: boost

probreg
   .. bamboo-params:: probreg

isolation
   .. bamboo-params:: isolation

embedding
   .. bamboo-params:: embedding

density
   .. bamboo-params:: density
