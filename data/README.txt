Data

PlantVillage, PlantDoc and iCassava 2019 are public datasets. No leaf images are
redistributed in this repository, so the redistribution permissions of the
original datasets are unaffected.

To run the end-to-end demo (SAF -> CSC -> payload; the cloud LLM step is optional),
place a few of your own PlantVillage images under a local directory, for example:

  data/minimal/Tomato___Late_blight/*.jpg

and then run, from the repository root:

  python -m src.experiments.reproduce_minimal_demo --images data/minimal

The deployed checkpoints (models/saf_seed43.pt, models/csc_seed43.pt) and the
frozen knowledge graph (configs/kg/kg.json) are used as defaults.
