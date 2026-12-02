# HR Data Collection, Cleaning & Validation — Week 1

**Internship:** HR Data Analyst Internship at YuvaIntern  
**Author:** Vivek Kumar  
**Tools:** Python 3, Pandas, NumPy, Jupyter Notebook  

## Overview
This repository contains the Week 1 deliverable for the HR Data Analyst Internship. It demonstrates an end-to-end, reproducible HR data preparation pipeline—from simulating a realistic messy HRIS dataset (`1,015` raw rows × `11` attributes) to auditing anomalies, executing a 6-stage cleaning workflow, and validating the final `1,000`-row analysis-ready dataset.

## Repository Structure
```text
├── data/
│   ├── raw_hr_data.csv              # Uncleaned dataset (1,015 rows, injected real-world anomalies)
│   └── cleaned_hr_data.csv          # Validated, analysis-ready dataset (1,000 rows, 0 nulls)
├── notebooks/
│   └── week1_data_cleaning.ipynb    # Fully documented & executed data cleaning pipeline
└── README.md
```
# How to Run
```text 
Bash
pip install pandas numpy jupyter
jupyter notebook notebooks/week1_data_cleaning.ipynb
