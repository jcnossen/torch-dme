# torch-dme

PyTorch port of the **DME** (Drift at Minimum Entropy) algorithm for drift correction
in single-molecule localization microscopy.

Reference implementation: <https://github.com/jcnossen/drift-estimation>
Paper: Cnossen et al., *Optics Express* 29(18), 27961 (2021).

API-compatible with `dme.dme_estimate(...)`. No CUDA build step — pure PyTorch.

## Status

Work in progress. v1 goals:

- [x] Package skeleton
- [ ] Catmull-Rom spline drift module
- [ ] Neighbor backends (brute-force cdist + uniform grid cell-list)
- [ ] Entropy cost (autograd)
- [ ] Adaptive-step gradient descent (matches C++ reference)
- [ ] `dme_estimate` API parity with `dme/dme.py`
- [ ] Synthetic random-walk drift recovery test
- [ ] Parity test vs native DME DLL
