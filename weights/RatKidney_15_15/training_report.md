# Hyperpolarized 13C MRI Analysis Demo Summary

**Generator Name:** TwoCompartmentHPDataGeneratorPhysio

**Date:** 2026-05-21 12:45:06

## Dataset
Total samples: 1000000
Training samples: 700000
Validation samples: 150000
Test samples: 150000
SNR Range: 2.0 - 100.0
## Configuration
NUM_TIME_POINTS: 25
SCAN_TR=2.0
PYR_FA_SCHEDULE: [15.0]
LAC_FA_SCHEDULE: [15.0]
TRAINING_PEAK: 1.705171
## Parameter Ranges
kPL Range: 0.001 - 0.060 s^-1
kVE Range: 0.010 - 0.250 s^-1
vB Range: 0.005 - 0.150

T1p Range: 20.000 - 60.000 s
T1l Range: 15.000 - 55.000 s

## Calibration Meta
P_train: 1.0290469442605996
percentile: 99.9
pyr_channel: 0
min_peak: 1e-06
protocol_name: RatKidney_CFA
AIF_TYPE: Measured
## Training
Max epochs: 1000
Actual epochs trained: 1000
Early stopping patience: 50
Early stopping triggered: No
Best validation loss: 0.000869
Final training loss: 0.000891
Initial learning rate: 0.001
Training time: 1700.96 seconds
Test R² for kpl: 0.731Test R² for kve: 0.699Test R² for vb:  0.381
=== X_raw Statistics ===
Maximum: 1.705171
Minimum: -1.383153
Mean: 0.044721
Shape: (1000000, 50)

=== X_norm Statistics ===
Maximum: 2.873994
Minimum: -2.932755
Mean: 0.138777
Shape: (1000000, 50)
