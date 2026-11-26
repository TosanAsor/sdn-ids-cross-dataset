# Cross-Dataset Generalization of ML Intrusion Detection in SDN

Group 7 project for the Security of Software-Defined Networking course (University of Luxembourg, CYBERUS).
We measure how much ML-based SDN intrusion detectors lose when a model trained on one public dataset is tested on another.

Demo video: https://youtu.be/kJs7zy2x8Pc

## Datasets (not included, download them yourself)
- InSDN (Elsayed et al., 2020): http://aseados.ucd.ie/datasets/SDN/ (CSV files: Normal_data.csv, OVS.csv, metasploitable-2.csv)
- DDoS attack SDN Dataset (Ahuja et al., 2020): https://data.mendeley.com/datasets/jxpfjc64kr/1 (dataset_sdn.csv)

Expected layout:
data/insdn/InSDN_DatasetCSV/*.csv
data/ahuja/SDN Dataset/dataset_sdn.csv

## Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Run order
1. src/explore.py: columns, class counts, data quality
2. src/harmonize.py: keeps Normal, DoS and DDoS, builds the shared features, writes data/processed/
3. src/diagnose.py: protocol shortcut, zero-byte flows, contradictory labels
4. src/baselines.py: first baselines, with and without the protocol feature
5. src/baselines2.py: main results (F1, AUC, MCC, trivial baselines, 5 seeds)
6. src/shift.py: single-feature AUC, KS shift and feature-subset experiments
7. src/figures.py: figures in results/figures/

All outputs are written to results/.
