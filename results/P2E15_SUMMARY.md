# P2-E15 / P2-E14b / P2-E16 (selection on validation only; * = 95% CI excludes 0)

## DDR test (225): PoSh-Net DDR entry

Validation AUPR (epoch 30, w 0.5): ddrsa 37.9/72.7/73.8/63.3; ddrsama 37.9/70.8/73.0/63.1; ddrsamahr 35.7/58.4/71.5/50.9

| Lesion | chosen (validation) | ddrctrl | ddrfull | PoSh test | vs ddrctrl | vs ddrfull |
|---|---|---|---|---|---|---|
| MA | ddrsa | 16.4 | 14.7 | **18.4** | +2.0 [+1.0, +3.0] * | +3.7 [+2.4, +5.1] * |
| HE | ddrsa | 50.3 | 53.6 | **53.8** | +3.5 [-0.6, +6.9] | +0.3 [-3.8, +4.2] |
| EX | ddrsa | 58.1 | 60.5 | **61.7** | +3.5 [+0.1, +7.2] * | +1.2 [-0.8, +2.9] |
| SE | ddrsa | 50.5 | 48.7 | **33.4** | -17.1 [-24.9, -9.1] * | -15.2 [-20.9, -9.9] * |

## IDRiD official test (27): PoSh-Net entry

Validation AUPR (epoch 30, w 0.5): saoff 55.4/73.4/82.5/59.0; saoffddr 55.2/74.3/82.3/48.6; saoffddr2 54.7/75.0/82.1/57.0; saoffse 56.6/73.6/82.3/58.7

| Lesion | chosen (validation) | pbroff | saoff | PoSh test | vs pbroff | vs saoff |
|---|---|---|---|---|---|---|
| MA | saoffse | 53.2 | 53.4 | **52.9** | -0.3 [-1.6, +1.0] | -0.4 [-1.1, +0.1] |
| HE | saoffddr2 | 71.4 | 72.2 | **71.8** | +0.4 [-0.9, +2.2] | -0.4 [-1.3, +0.5] |
| EX | saoff | 85.4 | 87.5 | **87.5** | +2.1 [+1.0, +3.2] * | +0.0 [+0.0, +0.0] |
| SE | saoff | 74.2 | 70.7 | **70.7** | -3.6 [-7.3, +1.1] | +0.0 [+0.0, +0.0] |

