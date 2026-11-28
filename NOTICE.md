# Licensing and data attribution

This repository contains two kinds of material, and they are covered by
different licences.

## 1. Code and documentation written by the project team

All source code, notebooks, and written documentation authored by the
EXSU 500 Group 16 team are released under the **MIT License** (see
[`LICENSE`](LICENSE)). The MIT License places no restriction on reuse of
the data described below, and it does not purport to relicense that data.

## 2. Binding-affinity data obtained from BindingDB via Therapeutics Data Commons

The dataset used for training and evaluation is `BindingDB_Kd`, obtained
through Therapeutics Data Commons (TDC). The underlying measurements come
from BindingDB, which licenses its data as follows:

- Data curated by BindingDB staff: **Creative Commons Attribution 4.0
  International (CC BY 4.0)** —
  <https://creativecommons.org/licenses/by/4.0/>
- Data imported from ChEMBL: **Creative Commons Attribution-ShareAlike 3.0
  Unported (CC BY-SA 3.0)** —
  <https://creativecommons.org/licenses/by-sa/3.0/>

Source: BindingDB, "Information about BindingDB",
<https://www.bindingdb.org/rwd/bind/info.jsp>.

The TDC software used to retrieve the dataset (`PyTDC`) is distributed
under the MIT License; TDC does not change the licence of the underlying
data.

### What this means for files in this repository

Any file in this repository that is derived from the BindingDB data —
including the summary statistics and predictions under `results/`, the
figures under `figures/` and `notebooks/figures/`, and
`deployment/target_support.json` — is a derivative of CC BY 4.0 and CC BY-SA 3.0
material. Because the ShareAlike condition applies to the ChEMBL-derived
portion, those **data-derived files are made available under
Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**
— <https://creativecommons.org/licenses/by-sa/4.0/> — which CC BY-SA 3.0
permits as a later version of the same licence. Attribution is given to
BindingDB and ChEMBL as set out below.

No raw BindingDB records are redistributed in this repository; the dataset
is downloaded at run time through `PyTDC`.

## Required attribution

When reusing this work, please credit:

- T. Liu et al., "BindingDB in 2024: a FAIR knowledgebase of protein-small
  molecule binding data," *Nucleic Acids Research*, vol. 53, pp.
  D1633–D1644, 2025.
- K. Huang et al., "Therapeutics Data Commons: Machine Learning Datasets
  and Tasks for Drug Discovery and Development," in *Proc. NeurIPS
  Datasets and Benchmarks*, 2021.
- ChEMBL, European Molecular Biology Laboratory — European Bioinformatics
  Institute, <https://www.ebi.ac.uk/chembl/>.
