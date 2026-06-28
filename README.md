# Edge-Fog IoT data reduction

MATLAB code and data for the experimental validation in the paper
"Efficient Task Offloading and Data Reduction in IoT-Based Environmental Systems:
A Systematic Review and Experimental Case Study".

The pipeline clusters paired temperature/humidity readings, classifies new
samples, and compresses the resulting cluster-label stream with Run-Length and
Huffman encoding, following Ribeiro Junior et al. (2022).

## Contents
- `OurDataset_Scripts/` - MATLAB scripts; `RunAll_OurDataset.m` is the entry point
- `our_dataset.csv.gz` - temperature/humidity dataset, gzip-compressed
  (two sensors, 1-min sampling, Apr-Nov 2025)

## Setup (do this once)
Decompress the dataset so that `our_dataset.csv` sits in this top folder:
- Windows: right-click `our_dataset.csv.gz` and extract with 7-Zip / WinRAR, or
- any system in a terminal:  `gunzip our_dataset.csv.gz`

## Requirements
MATLAB R2021a or newer, with the Statistics and Machine Learning Toolbox and the
Communications Toolbox.

## Run
    cd OurDataset_Scripts
    RunAll_OurDataset

Results are written to `OurDataset_Scripts/Outputs_OurDataset/`. Set `SENSOR_ID = 2`
in `RunAll_OurDataset.m` for the second-sensor robustness check.

## Reference
Ribeiro Junior, F. M. et al. Data reduction based on machine learning algorithms
for fog computing in IoT smart agriculture. Biosystems Engineering 223 (2022) 142-158.
