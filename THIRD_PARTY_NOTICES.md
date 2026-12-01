# External dependencies and notices

The runtime links to separately installed PYTHIA and LHAPDF and imports NumPy,
SciPy, mpmath and Matplotlib. Their original licenses, attribution and notices
remain with their upstream distributions. The three adapted PYTHIA 8.318
shower files in `event_evolution/pythia8318` retain their upstream notices
and are accompanied by PYTHIA's COPYING and GUIDELINES. The spacelike
adapter exposes the selected projectile candidate and updates the
projectile shower state after a CGC recoil. The timelike adapter allows
the CGC interface to select a kinematic recoil partner.

| Dependency | Use | Upstream |
|---|---|---|
| PYTHIA 8 | Large-x ISR, FSR, fragmentation and particle data | https://pythia.org/ |
| LHAPDF | Native signed parton densities | https://lhapdf.hepforge.org/ |
| NNPDF40MC_nlo_as_01180 | External member-0 grid, installed separately | https://lhapdfsets.web.cern.ch/ |
| NumPy and SciPy | Numerical arrays, special functions and quadrature | https://numpy.org/ and https://scipy.org/ |
| mpmath | Arbitrary-precision coefficients and error accounting | https://mpmath.org/ |
| Matplotlib | Final aggregate plotting views | https://matplotlib.org/ |

The pinned runtime was checked with PYTHIA 8.318 and LHAPDF 6.5.6. Preserve
the licenses/notices supplied with those installations when redistributing
dependencies. This file identifies external dependencies; it does not grant
a new license for this project's own source. No project LICENSE file is added.
