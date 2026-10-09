# Results summary

## Noise floor (unmasked Recall@20 over training seeds)
dataset    model   mean    std  count
   baby  FREEDOM 0.0980 0.0005      3
   baby   LGMRec 0.0983 0.0026      3
   baby LightGCN 0.0745 0.0008      3
 sports  FREEDOM 0.1071 0.0011      3
 sports   LGMRec 0.1059 0.0007      3
 sports LightGCN 0.0856 0.0007      3

## Imputer rankings, random vs. realistic (Recall@20)
dataset   model modality rate  kendall_tau             rank_random          rank_realistic
   baby FREEDOM     text  0.2        1.000 multihop > mean > zeros multihop > mean > zeros
   baby FREEDOM     text  0.4        0.333 mean > multihop > zeros multihop > mean > zeros
   baby FREEDOM     text  0.6        1.000 multihop > mean > zeros multihop > mean > zeros
   baby  LGMRec     text  0.2        0.333 mean > zeros > multihop mean > multihop > zeros
   baby  LGMRec     text  0.4        0.333 multihop > zeros > mean multihop > mean > zeros
   baby  LGMRec     text  0.6        1.000 multihop > zeros > mean multihop > zeros > mean
 sports FREEDOM     text  0.2        1.000 multihop > mean > zeros multihop > mean > zeros
 sports FREEDOM     text  0.4        1.000 multihop > mean > zeros multihop > mean > zeros
 sports FREEDOM     text  0.6        1.000 multihop > mean > zeros multihop > mean > zeros
 sports  LGMRec     text  0.2        1.000 multihop > mean > zeros multihop > mean > zeros
 sports  LGMRec     text  0.4        1.000 multihop > zeros > mean multihop > zeros > mean
 sports  LGMRec     text  0.6        1.000 multihop > zeros > mean multihop > zeros > mean

## Significant ordering flips: 0 of 72 imputer pairs
(none)

## Graph-imputer advantage: gap under random vs. realistic masks (mechanism test)
dataset   model modality rate             pair  gap_random  gap_realistic  gap_change  gap_change_significant
   baby FREEDOM     text  0.2  mean - multihop     -0.0010        -0.0024     -0.0014                   False
   baby FREEDOM     text  0.2 multihop - zeros      0.0160         0.0148     -0.0012                   False
   baby FREEDOM     text  0.4  mean - multihop      0.0004        -0.0018     -0.0023                    True
   baby FREEDOM     text  0.4 multihop - zeros      0.0086         0.0092      0.0007                   False
   baby FREEDOM     text  0.6  mean - multihop     -0.0016        -0.0007      0.0010                   False
   baby FREEDOM     text  0.6 multihop - zeros      0.0056         0.0048     -0.0008                   False
   baby  LGMRec     text  0.2  mean - multihop      0.0011         0.0001     -0.0010                   False
   baby  LGMRec     text  0.2 multihop - zeros     -0.0004         0.0005      0.0009                   False
   baby  LGMRec     text  0.4  mean - multihop     -0.0008        -0.0006      0.0002                   False
   baby  LGMRec     text  0.4 multihop - zeros      0.0005         0.0008      0.0003                   False
   baby  LGMRec     text  0.6  mean - multihop     -0.0013        -0.0011      0.0001                   False
   baby  LGMRec     text  0.6 multihop - zeros      0.0000         0.0001      0.0001                   False
 sports FREEDOM     text  0.2  mean - multihop     -0.0028        -0.0018      0.0010                   False
 sports FREEDOM     text  0.2 multihop - zeros      0.0171         0.0168     -0.0003                   False
 sports FREEDOM     text  0.4  mean - multihop     -0.0031        -0.0040     -0.0009                   False
 sports FREEDOM     text  0.4 multihop - zeros      0.0125         0.0128      0.0004                   False
 sports FREEDOM     text  0.6  mean - multihop     -0.0043        -0.0038      0.0005                   False
 sports FREEDOM     text  0.6 multihop - zeros      0.0080         0.0077     -0.0004                   False
 sports  LGMRec     text  0.2  mean - multihop     -0.0009        -0.0004      0.0006                   False
 sports  LGMRec     text  0.2 multihop - zeros      0.0010         0.0004     -0.0006                   False
 sports  LGMRec     text  0.4  mean - multihop     -0.0010        -0.0022     -0.0012                    True
 sports  LGMRec     text  0.4 multihop - zeros      0.0009         0.0017      0.0008                   False
 sports  LGMRec     text  0.6  mean - multihop     -0.0021        -0.0024     -0.0003                   False
 sports  LGMRec     text  0.6 multihop - zeros      0.0015         0.0007     -0.0008                   False

## Realistic vs. random masks at the same rate (Recall@20 difference, user-bootstrap 95% CI)
dataset   model modality  imputer               comparison rate  recall20_diff   ci_lo   ci_hi  diff_pct_of_unmasked  significant
   baby FREEDOM     text     mean       realistic - random  0.2        -0.0030 -0.0046 -0.0015               -3.0317         True
   baby FREEDOM     text     mean       realistic - random  0.4        -0.0019 -0.0035 -0.0002               -1.9000         True
   baby FREEDOM     text     mean       realistic - random  0.6        -0.0010 -0.0024  0.0003               -1.0461        False
   baby FREEDOM     text     mean natural - random_natrate  nat         0.0008 -0.0013  0.0030                0.8402        False
   baby FREEDOM     text multihop       realistic - random  0.2        -0.0016 -0.0031 -0.0002               -1.6205         True
   baby FREEDOM     text multihop       realistic - random  0.4         0.0004 -0.0010  0.0018                0.3882        False
   baby FREEDOM     text multihop       realistic - random  0.6        -0.0020 -0.0034 -0.0005               -2.0298         True
   baby FREEDOM     text multihop natural - random_natrate  nat        -0.0000 -0.0022  0.0022               -0.0161        False
   baby FREEDOM     text    zeros       realistic - random  0.2        -0.0004 -0.0017  0.0009               -0.4294        False
   baby FREEDOM     text    zeros       realistic - random  0.4        -0.0003 -0.0016  0.0010               -0.2894        False
   baby FREEDOM     text    zeros       realistic - random  0.6        -0.0012 -0.0024  0.0002               -1.1987        False
   baby FREEDOM     text    zeros natural - random_natrate  nat        -0.0019 -0.0041  0.0002               -1.9034        False
   baby  LGMRec     text     mean       realistic - random  0.2        -0.0011 -0.0023  0.0004               -1.0435        False
   baby  LGMRec     text     mean       realistic - random  0.4        -0.0007 -0.0022  0.0010               -0.6701        False
   baby  LGMRec     text     mean       realistic - random  0.6        -0.0012 -0.0027  0.0003               -1.1644        False
   baby  LGMRec     text     mean natural - random_natrate  nat        -0.0009 -0.0031  0.0011               -0.9298        False
   baby  LGMRec     text multihop       realistic - random  0.2        -0.0000 -0.0014  0.0013               -0.0357        False
   baby  LGMRec     text multihop       realistic - random  0.4        -0.0009 -0.0024  0.0008               -0.8912        False
   baby  LGMRec     text multihop       realistic - random  0.6        -0.0013 -0.0028  0.0002               -1.3029        False
   baby  LGMRec     text multihop natural - random_natrate  nat        -0.0012 -0.0032  0.0011               -1.1823        False
   baby  LGMRec     text    zeros       realistic - random  0.2        -0.0009 -0.0023  0.0004               -0.9223        False
   baby  LGMRec     text    zeros       realistic - random  0.4        -0.0012 -0.0026  0.0005               -1.1562        False
   baby  LGMRec     text    zeros       realistic - random  0.6        -0.0014 -0.0028  0.0001               -1.3938        False
   baby  LGMRec     text    zeros natural - random_natrate  nat        -0.0007 -0.0027  0.0014               -0.7295        False
 sports FREEDOM     text     mean       realistic - random  0.2         0.0002 -0.0009  0.0013                0.1946        False
 sports FREEDOM     text     mean       realistic - random  0.4        -0.0007 -0.0019  0.0004               -0.6700        False
 sports FREEDOM     text     mean       realistic - random  0.6        -0.0007 -0.0017  0.0004               -0.6504        False
 sports FREEDOM     text     mean natural - random_natrate  nat         0.0009 -0.0010  0.0026                0.8045        False
 sports FREEDOM     text multihop       realistic - random  0.2        -0.0008 -0.0017  0.0002               -0.7563        False
 sports FREEDOM     text multihop       realistic - random  0.4         0.0002 -0.0008  0.0013                0.1657        False
 sports FREEDOM     text multihop       realistic - random  0.6        -0.0012 -0.0022 -0.0003               -1.1486         True
 sports FREEDOM     text multihop natural - random_natrate  nat         0.0011 -0.0006  0.0027                1.0069        False
 sports FREEDOM     text    zeros       realistic - random  0.2        -0.0005 -0.0013  0.0004               -0.4334        False
 sports FREEDOM     text    zeros       realistic - random  0.4        -0.0002 -0.0010  0.0007               -0.1632        False
 sports FREEDOM     text    zeros       realistic - random  0.6        -0.0008 -0.0017 -0.0000               -0.7794         True
 sports FREEDOM     text    zeros natural - random_natrate  nat        -0.0007 -0.0021  0.0007               -0.6712        False
 sports  LGMRec     text     mean       realistic - random  0.2         0.0000 -0.0009  0.0010                0.0447        False
 sports  LGMRec     text     mean       realistic - random  0.4         0.0003 -0.0007  0.0013                0.3127        False
 sports  LGMRec     text     mean       realistic - random  0.6        -0.0005 -0.0016  0.0006               -0.4653        False
 sports  LGMRec     text     mean natural - random_natrate  nat        -0.0018 -0.0033 -0.0002               -1.6567         True
 sports  LGMRec     text multihop       realistic - random  0.2        -0.0005 -0.0014  0.0004               -0.4759        False
 sports  LGMRec     text multihop       realistic - random  0.4         0.0015  0.0004  0.0025                1.4125         True
 sports  LGMRec     text multihop       realistic - random  0.6        -0.0002 -0.0013  0.0009               -0.1893        False
 sports  LGMRec     text multihop natural - random_natrate  nat         0.0016  0.0001  0.0033                1.5161         True
 sports  LGMRec     text    zeros       realistic - random  0.2         0.0001 -0.0008  0.0011                0.1238        False
 sports  LGMRec     text    zeros       realistic - random  0.4         0.0007 -0.0004  0.0018                0.6788        False
 sports  LGMRec     text    zeros       realistic - random  0.6         0.0006 -0.0005  0.0017                0.5926        False
 sports  LGMRec     text    zeros natural - random_natrate  nat         0.0013 -0.0002  0.0029                1.2031        False

## Exposure of masked items in the multimodal models (ER_rel_unmasked = vs. same items unmasked)
                                              ER@20  ER_pop@20  lightgcn_ER@20  ER_rel_unmasked@20
dataset model   modality mask_type      rate                                                      
baby    FREEDOM image    random         0.2   0.990      1.014           0.996               1.002
                                        0.4   1.019      1.021           1.028               1.003
                                        0.6   0.972      0.967           0.968               1.001
                text     natural        nat   2.034      1.192           1.792               1.210
                         random         0.2   1.064      1.076           0.998               1.073
                                        0.4   0.974      0.992           0.940               1.028
                                        0.6   1.009      1.014           0.988               1.015
                         random_natrate nat   0.989      0.982           0.837               1.118
                         realistic      0.2   2.130      1.441           1.873               1.172
                                        0.4   1.666      1.284           1.570               1.079
                                        0.6   1.301      1.126           1.289               1.042
        LGMRec  image    random         0.2   1.363      1.400           0.996               1.382
                                        0.4   1.312      1.316           1.028               1.298
                                        0.6   1.172      1.166           0.968               1.216
                text     natural        nat   2.336      1.367           1.792               1.401
                         random         0.2   1.378      1.391           0.998               1.379
                                        0.4   1.251      1.276           0.940               1.327
                                        0.6   1.222      1.229           0.988               1.239
                         random_natrate nat   1.210      1.203           0.837               1.385
                         realistic      0.2   2.295      1.552           1.873               1.255
                                        0.4   1.791      1.380           1.570               1.152
                                        0.6   1.416      1.226           1.289               1.134
sports  FREEDOM image    random         0.2   1.051      1.035           1.046               0.994
                                        0.4   1.018      1.007           1.025               0.999
                                        0.6   1.002      1.003           0.997               0.996
                text     natural        nat   1.192      1.181           1.176               0.980
                         random         0.2   1.079      1.062           1.091               0.993
                                        0.4   0.994      1.007           1.020               0.978
                                        0.6   0.983      0.974           1.000               0.974
                         random_natrate nat   1.076      1.066           1.072               1.024
                         realistic      0.2   1.117      1.087           1.095               1.005
                                        0.4   1.061      1.050           1.079               0.989
                                        0.6   1.004      0.989           1.031               0.976
        LGMRec  image    random         0.2   1.152      1.134           1.046               1.105
                                        0.4   1.099      1.086           1.025               1.058
                                        0.6   1.069      1.070           0.997               1.066
                text     natural        nat   1.347      1.336           1.176               1.028
                         random         0.2   1.271      1.250           1.091               1.155
                                        0.4   1.161      1.176           1.020               1.132
                                        0.6   1.121      1.111           1.000               1.124
                         random_natrate nat   1.226      1.213           1.072               1.161
                         realistic      0.2   1.238      1.204           1.095               1.119
                                        0.4   1.201      1.189           1.079               1.125
                                        0.6   1.144      1.127           1.031               1.106

## LightGCN (never sees modalities): exposure of masked items, by mask type (RQ3)
                                 ER@20   F@20  ER_pop@20
dataset modality mask_type rate                         
baby    image    random    0.2   0.990  0.811      1.015
                           0.4   1.027  0.903      1.028
                           0.6   0.971  0.951      0.967
        text     natural   nat   1.767  0.233      1.042
                 random    0.2   1.001  0.895      1.012
                           0.4   0.947  0.936      0.964
                           0.6   0.989  0.937      0.994
                 realistic 0.2   1.870  0.130      1.276
                           0.4   1.561  0.439      1.211
                           0.6   1.281  0.719      1.113
sports  image    random    0.2   1.046  0.917      1.029
                           0.4   1.027  0.948      1.015
                           0.6   0.999  0.963      1.000
        text     natural   nat   1.187  0.813      1.177
                 random    0.2   1.091  0.908      1.074
                           0.4   1.018  0.976      1.031
                           0.6   1.000  0.970      0.992
                 realistic 0.2   1.102  0.898      1.072
                           0.4   1.074  0.926      1.063
                           0.6   1.032  0.968      1.018
