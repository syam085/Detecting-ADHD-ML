# Data (not included)

This analysis uses `patient_info.csv` from the HYPERAKTIV dataset
(51 adults with ADHD, 52 clinical controls; 103 rows, 33 columns, semicolon-separated).

**The file is not in this repository.** The dataset is released for research and
educational use only, and redistribution is not granted. Download it yourself:

1. Go to https://osf.io/3agwr/ and download `hyperaktiv.zip`.
2. Unzip it and find `patient_info.csv`.
3. Put it in this `data/` folder, so the path is `data/patient_info.csv`
   (or point the script at it with `--data /path/to/patient_info.csv`).

Note: a modified version with 31 extra healthy controls (134 rows) also circulates.
This analysis uses the standard 103-row file.

Citation: Hicks, S. A., et al. (2021). HYPERAKTIV: An activity dataset from patients
with attention-deficit/hyperactivity disorder (ADHD). Proc. ACM MMSys '21, 314-319.
https://doi.org/10.1145/3458305.3478454
