# Required tests

The implementation must test:

- subject disjointness across train, validation and test sets;
- deterministic fold manifests;
- label-threshold boundary cases;
- window-to-recording and window-to-subject provenance;
- train-only normalization;
- modality masks and missing-modality behavior;
- checkpoint reload equivalence;
- metric aggregation from window to recording and subject levels.

