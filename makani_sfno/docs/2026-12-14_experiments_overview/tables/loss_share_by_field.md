# How much each field counts in training: share of the loss under equal weights

Measured on the first 30-year baseline (dry-air constraint in training, no height fix, epoch 16), averaged over its 5-step training forecasts (11-05 Z3 information study, job 7824590). Every field has the same weight, 1/99 = 1.01%; the share is how much of the actual loss it makes up.

| field | share of the loss | compared with an equal 1/99 share |
|---|---|---|
| precipitation (`PRECT`) | 10.7974% | 11× |
| relative humidity, level 10 (`RELHUM_l10`) | 3.6706% | 3.6× |
| relative humidity, level 15 (`RELHUM_l15`) | 3.6223% | 3.6× |
| relative humidity, level 9 (`RELHUM_l09`) | 3.5088% | 3.5× |
| relative humidity, level 8 (`RELHUM_l08`) | 3.4096% | 3.4× |
| relative humidity, level 11 (`RELHUM_l11`) | 3.3826% | 3.3× |
| relative humidity, level 7 (`RELHUM_l07`) | 3.0680% | 3× |
| north-south wind, level 6 (`V_l06`) | 2.8242% | 2.8× |
| relative humidity, level 12 (`RELHUM_l12`) | 2.7265% | 2.7× |
| relative humidity, level 16 (`RELHUM_l16`) | 2.6191% | 2.6× |
| relative humidity, level 14 (`RELHUM_l14`) | 2.5834% | 2.6× |
| north-south wind, level 7 (`V_l07`) | 2.5458% | 2.5× |
| relative humidity, level 13 (`RELHUM_l13`) | 2.4789% | 2.5× |
| north-south wind, level 5 (`V_l05`) | 2.2414% | 2.2× |
| relative humidity, level 6 (`RELHUM_l06`) | 2.0287% | 2× |
| relative humidity, level 5 (`RELHUM_l05`) | 1.9830% | 2× |
| north-south wind, level 0 (`V_l00`) | 1.8215% | 1.8× |
| relative humidity, level 17 (`RELHUM_l17`) | 1.7306% | 1.7× |
| 10-m wind speed (`U10`) | 1.7188% | 1.7× |
| north-south wind, level 8 (`V_l08`) | 1.6942% | 1.7× |
| north-south wind, level 4 (`V_l04`) | 1.6727% | 1.7× |
| north-south wind, level 15 (`V_l15`) | 1.4803% | 1.5× |
| north-south wind, level 14 (`V_l14`) | 1.4616% | 1.4× |
| north-south wind, level 17 (`V_l17`) | 1.3853% | 1.4× |
| 2-m relative humidity (`RHREFHT`) | 1.3827% | 1.4× |
| north-south wind, level 3 (`V_l03`) | 1.3820% | 1.4× |
| north-south wind, level 16 (`V_l16`) | 1.3741% | 1.4× |
| north-south wind, level 13 (`V_l13`) | 1.3721% | 1.4× |
| north-south wind, level 9 (`V_l09`) | 1.3238% | 1.3× |
| north-south wind, level 12 (`V_l12`) | 1.3071% | 1.3× |
| north-south wind, level 1 (`V_l01`) | 1.2619% | 1.2× |
| north-south wind, level 11 (`V_l11`) | 1.2204% | 1.2× |
| north-south wind, level 10 (`V_l10`) | 1.2002% | 1.2× |
| north-south wind, level 2 (`V_l02`) | 1.1384% | 1.1× |
| east-west wind, level 6 (`U_l06`) | 1.1383% | 1.1× |
| east-west wind, level 7 (`U_l07`) | 1.0401% | 1× |
| east-west wind, level 17 (`U_l17`) | 1.0255% | 1× |
| net solar flux, model top (`FSNT`) | 0.9336% | 0.92× |
| net solar flux, top of atmosphere (`FSNTOA`) | 0.9333% | 0.92× |
| east-west wind, level 15 (`U_l15`) | 0.8670% | 0.86× |
| east-west wind, level 16 (`U_l16`) | 0.8611% | 0.85× |
| east-west wind, level 14 (`U_l14`) | 0.8422% | 0.83× |
| east-west wind, level 8 (`U_l08`) | 0.8035% | 0.8× |
| east-west wind, level 13 (`U_l13`) | 0.8013% | 0.79× |
| east-west wind, level 12 (`U_l12`) | 0.7704% | 0.76× |
| east-west wind, level 5 (`U_l05`) | 0.7618% | 0.75× |
| east-west wind, level 11 (`U_l11`) | 0.7413% | 0.73× |
| east-west wind, level 9 (`U_l09`) | 0.7132% | 0.71× |
| east-west wind, level 10 (`U_l10`) | 0.7013% | 0.69× |
| temperature, level 0 (`T_l00`) | 0.5811% | 0.58× |
| east-west wind, level 4 (`U_l04`) | 0.5562% | 0.55× |
| east-west wind, level 0 (`U_l00`) | 0.5507% | 0.55× |
| temperature, level 8 (`T_l08`) | 0.4296% | 0.43× |
| east-west wind, level 3 (`U_l03`) | 0.4206% | 0.42× |
| east-west wind, level 1 (`U_l01`) | 0.4035% | 0.4× |
| relative humidity, level 0 (`RELHUM_l00`) | 0.3646% | 0.36× |
| east-west wind, level 2 (`U_l02`) | 0.3465% | 0.34× |
| temperature, level 1 (`T_l01`) | 0.3262% | 0.32× |
| temperature, level 3 (`T_l03`) | 0.3176% | 0.31× |
| temperature, level 4 (`T_l04`) | 0.3156% | 0.31× |
| temperature, level 2 (`T_l02`) | 0.2882% | 0.29× |
| temperature, level 9 (`T_l09`) | 0.2675% | 0.26× |
| temperature, level 7 (`T_l07`) | 0.2614% | 0.26× |
| temperature, level 5 (`T_l05`) | 0.2369% | 0.23× |
| column water vapour (`TMQ`) | 0.2165% | 0.21× |
| temperature, level 6 (`T_l06`) | 0.1885% | 0.19× |
| relative humidity, level 1 (`RELHUM_l01`) | 0.1711% | 0.17× |
| relative humidity, level 4 (`RELHUM_l04`) | 0.1538% | 0.15× |
| temperature, level 10 (`T_l10`) | 0.1412% | 0.14× |
| sea-level pressure (`PSL`) | 0.1139% | 0.11× |
| relative humidity, level 2 (`RELHUM_l02`) | 0.1045% | 0.1× |
| temperature, level 15 (`T_l15`) | 0.0964% | 0.095× |
| temperature, level 11 (`T_l11`) | 0.0867% | 0.086× |
| relative humidity, level 3 (`RELHUM_l03`) | 0.0806% | 0.08× |
| temperature, level 14 (`T_l14`) | 0.0801% | 0.079× |
| temperature, level 16 (`T_l16`) | 0.0782% | 0.077× |
| temperature, level 12 (`T_l12`) | 0.0724% | 0.072× |
| temperature, level 13 (`T_l13`) | 0.0704% | 0.07× |
| 2-m temperature (`TREFHT`) | 0.0641% | 0.063× |
| temperature, level 17 (`T_l17`) | 0.0608% | 0.06× |
| geopotential height, level 0 (`Z3_l00`) | 0.0216% | 0.021× |
| geopotential height, level 1 (`Z3_l01`) | 0.0150% | 0.015× |
| geopotential height, level 2 (`Z3_l02`) | 0.0148% | 0.015× |
| geopotential height, level 3 (`Z3_l03`) | 0.0144% | 0.014× |
| geopotential height, level 10 (`Z3_l10`) | 0.0137% | 0.014× |
| geopotential height, level 4 (`Z3_l04`) | 0.0135% | 0.013× |
| geopotential height, level 5 (`Z3_l05`) | 0.0128% | 0.013× |
| geopotential height, level 9 (`Z3_l09`) | 0.0117% | 0.012× |
| geopotential height, level 6 (`Z3_l06`) | 0.0117% | 0.012× |
| geopotential height, level 7 (`Z3_l07`) | 0.0114% | 0.011× |
| geopotential height, level 8 (`Z3_l08`) | 0.0112% | 0.011× |
| geopotential height, level 11 (`Z3_l11`) | 0.0109% | 0.011× |
| surface pressure (`PS`) | 0.0095% | 0.0094× |
| geopotential height, level 12 (`Z3_l12`) | 0.0076% | 0.0075× |
| geopotential height, level 13 (`Z3_l13`) | 0.0074% | 0.0073× |
| geopotential height, level 14 (`Z3_l14`) | 0.0052% | 0.0051× |
| geopotential height, level 17 (`Z3_l17`) | 0.0039% | 0.0039× |
| geopotential height, level 15 (`Z3_l15`) | 0.0034% | 0.0034× |
| geopotential height, level 16 (`Z3_l16`) | 0.0031% | 0.0031× |
