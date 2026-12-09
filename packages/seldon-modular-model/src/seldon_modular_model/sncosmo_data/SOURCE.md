# Filter transmission data

The model builds its band embeddings from these filter transmission curves, so
they ship with the package and the model loads without network access. The
files are laid out exactly as sncosmo 2.13.2 reads them, and were downloaded
unchanged from sncosmo's public data mirror, https://sncosmo.github.io/data.

| Family | Files | Origin (as recorded by sncosmo or the file header) |
|---|---|---|
| DES | `bandpasses/des/des_{u,g,r,i,z,y}.dat` | Dark Energy Camera filter set at airmass 1.3, retrieved by sncosmo 22 March 2013 |
| LSST | `bandpasses/lsst/v1.9/total_{u,g,r,i,z,y}.dat` | LSST baseline total throughputs v1.9, lsst/throughputs at commit 0bcec2a6bec62e442a094df738ec2a9fdff844c5 |
| PS1 | `bandpasses/ps1/ps1_{g,r,i,z,y}.dat` | Pan-STARRS1 filters at airmass 1.2 (Tonry et al. 2012), from ipp.ifa.hawaii.edu/ps1.filters |
| Roman | `bandpasses/roman-wfi/roman_f{062,087,106,129,146,158,184,213}.dat` | Roman WFI preliminary filter curves, Roman Project values as of 2020-11-30 |
| ZTF | `bandpasses/ztf/P48_{g,R,I}.dat` | ZTF P48 filters, no atmospheric correction, retrieved by sncosmo 7 June 2018 |

Licensing: none of these sources states an explicit license, and none restricts
redistribution. All are published instrument curves that sncosmo (BSD-3-Clause)
redistributes through its public data mirror.

Whether these are the same files the checkpoint was trained with cannot be
checked: the checkpoint stores no filter curves, and the training environment's
sncosmo version is not recorded.
