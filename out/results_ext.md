# Exploratory experiment E1: partially observed flows (30 evaluation seeds)

Geometric-mean one-step NRMSE (track A configs) and mean valid prediction time in steps (track B configs).

|                     |   lorenz_x NRMSE |   rossler_x NRMSE |   lorenz_x VPT |   rossler_x VPT |
|:--------------------|-----------------:|------------------:|---------------:|----------------:|
| ('dense', 0.0)      |        1.087e-05 |         1.425e-05 |         201.3  |         325.1   |
| ('lowrank', 1.0)    |        0.006274  |         0.01412   |          27.46 |          42.59  |
| ('lowrank', 2.0)    |        0.001604  |         0.003518  |          68.43 |          70.14  |
| ('lowrank', 3.0)    |        0.0005139 |         0.0008875 |          99.54 |         288.8   |
| ('lowrank', 5.0)    |        0.0001791 |         0.0002109 |         137.7  |         387.7   |
| ('lowrank', 10.0)   |        7.168e-05 |         5.277e-05 |          99.7  |         374.5   |
| ('lowrank', 20.0)   |        4.057e-05 |         2.788e-05 |         126.7  |         282.4   |
| ('lowrank', 50.0)   |        2.041e-05 |         1.788e-05 |         153.6  |         316.2   |
| ('lowrank', 100.0)  |        1.431e-05 |         1.532e-05 |         181.6  |         290.5   |
| ('lowrank', 200.0)  |        1.322e-05 |         1.552e-05 |         206.1  |         267     |
| ('none', 0.0)       |        0.1076    |         0.1158    |           6.5  |           6.067 |
| ('orthogonal', 0.0) |        9.754e-06 |         1.447e-05 |         203.9  |         412.5   |
| ('sparse', 0.05)    |        1.169e-05 |         1.551e-05 |         206.3  |         382.7   |
