### Face cases, SaMam (bands 64 px, mean |ΔRGB| on [0,1] arrays)
| case | d_L left band | d_R left band | **d_L/d_R** | rho_h | rho_h right (post-hoc) | rho_v | d_T/d_B top band | D_h band/int | D_v band/int |
|---|---|---|---|---|---|---|---|---|---|
| cows × s00 | 0.1400 | 0.0054 | **26.0** | 3.53 | 1.00 | 3.42 | 5.0 | 2.09 | 1.27 |
| rhino × s00 | 0.0417 | 0.0043 | **9.8** | 2.55 | 1.48 | 2.17 | 2.7 | 2.08 | 1.36 |
| horsejump-high × s00 | 0.0729 | 0.0050 | **14.5** | 2.61 | 1.10 | 1.86 | 1.8 | 2.43 | 1.36 |
| soccerball × s00 | 0.0678 | 0.0051 | **13.4** | 2.72 | 1.43 | 3.46 | 2.1 | 2.01 | 1.51 |
| lady-running × s00 | 0.0263 | 0.0028 | **9.5** | 1.52 | 2.81 | 1.29 | 1.1 | 1.89 | 1.62 |
| rhino × s05 | 0.0321 | 0.0053 | **6.1** | 2.13 | 1.52 | 3.05 | 2.7 | 2.37 | 1.73 |
| soccerball × s05 | 0.0499 | 0.0074 | **6.8** | 3.03 | 1.22 | 2.33 | 2.6 | 1.79 | 2.03 |
| horsejump-high × s06 | 0.0441 | 0.0059 | **7.5** | 2.09 | 0.80 | 1.70 | 2.1 | 2.13 | 1.16 |
| lady-running × s06 | 0.0143 | 0.0041 | **3.5** | 1.25 | 1.20 | 0.92 | 1.4 | 1.32 | 1.02 |

P2 count: d_L/d_R > 2 in **9 of 9** face cases.

### Face cases, AdaIN (same inputs, same bands)
| case | d_L left band | d_R left band | d_L/d_R | rho_h | D_h band/int | D_v band/int |
|---|---|---|---|---|---|---|
| cows × s00 | 0.0069 | 0.0049 | 1.4 | 0.59 | 0.39 | 0.48 |
| rhino × s00 | 0.0148 | 0.0065 | 2.3 | 0.73 | 0.86 | 0.87 |
| horsejump-high × s00 | 0.0147 | 0.0026 | 5.6 | 1.10 | 0.64 | 0.76 |
| soccerball × s00 | 0.0127 | 0.0027 | 4.7 | 0.84 | 1.15 | 1.16 |
| lady-running × s00 | 0.0119 | 0.0048 | 2.5 | 0.93 | 0.84 | 0.76 |
| rhino × s05 | 0.0168 | 0.0064 | 2.6 | 0.90 | 1.00 | 1.01 |
| soccerball × s05 | 0.0171 | 0.0045 | 3.8 | 1.18 | 1.14 | 1.11 |
| horsejump-high × s06 | 0.0206 | 0.0029 | 7.2 | 1.09 | 0.76 | 0.81 |
| lady-running × s06 | 0.0210 | 0.0053 | 4.0 | 0.86 | 0.98 | 0.77 |

### All 29 cases: flip disagreement and style-flip ratio
| model | n | median D_h band/int | range | cases D_h > 1.5 | median rho_h | cases rho_h > 1.5 |
|---|---|---|---|---|---|---|
| SaMam | 29 | 1.90 | 1.19 – 2.61 | 19 | 2.12 | 23 |
| AdaIN | 29 | 0.95 | 0.39 – 1.16 | 0 | 0.97 | 0 |

### All 29 cases, per case (D_h band/int, rho_h)
| case | SaMam D_h | AdaIN D_h | SaMam rho_h | AdaIN rho_h |
|---|---|---|---|---|
| cows × s00 | 2.09 | 0.39 | 3.53 | 0.59 |
| horsejump-high × s00 | 2.43 | 0.64 | 2.61 | 1.10 |
| horsejump-high × s04 | 1.72 | 0.83 | 4.54 | 1.05 |
| horsejump-high × s06 | 2.13 | 0.76 | 2.09 | 1.09 |
| horsejump-high × s08 | 2.27 | 0.75 | 2.12 | 1.01 |
| horsejump-high × s10 | 1.34 | 0.75 | 2.12 | 0.94 |
| horsejump-high × s12 | 2.18 | 0.78 | 1.26 | 1.27 |
| horsejump-high × s14 | 2.41 | 0.86 | 1.92 | 1.28 |
| lady-running × s00 | 1.89 | 0.84 | 1.52 | 0.93 |
| lady-running × s04 | 1.39 | 0.78 | 2.44 | 0.90 |
| lady-running × s06 | 1.32 | 0.98 | 1.25 | 0.86 |
| lady-running × s08 | 2.01 | 1.00 | 1.77 | 0.84 |
| lady-running × s10 | 1.89 | 0.95 | 1.98 | 1.04 |
| lady-running × s12 | 1.39 | 0.88 | 0.88 | 1.30 |
| lady-running × s14 | 2.01 | 0.78 | 1.65 | 0.97 |
| rhino × s00 | 2.08 | 0.86 | 2.55 | 0.73 |
| rhino × s03 | 1.27 | 0.98 | 2.98 | 0.75 |
| rhino × s05 | 2.37 | 1.00 | 2.13 | 0.90 |
| rhino × s07 | 1.43 | 0.91 | 3.91 | 0.81 |
| rhino × s09 | 1.19 | 0.95 | 1.26 | 0.77 |
| rhino × s11 | 2.48 | 1.07 | 1.43 | 1.02 |
| rhino × s13 | 2.61 | 1.06 | 1.61 | 0.98 |
| soccerball × s00 | 2.01 | 1.15 | 2.72 | 0.84 |
| soccerball × s03 | 1.24 | 1.16 | 6.57 | 0.97 |
| soccerball × s05 | 1.79 | 1.14 | 3.03 | 1.18 |
| soccerball × s07 | 1.19 | 1.06 | 3.71 | 0.97 |
| soccerball × s09 | 1.39 | 1.07 | 1.93 | 0.99 |
| soccerball × s11 | 1.95 | 1.08 | 1.39 | 1.06 |
| soccerball × s13 | 1.90 | 1.11 | 2.14 | 0.95 |
