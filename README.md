# EBDM-Net

**[An Endmember Bundles-Guided Dual-Branch Multiscale Network for Nonlinear Unmixing](https://ieeexplore.ieee.org/document/11570147)**  
Y. Huang, Y. Zhang, Y. Akoudad, W. Gao, and J. Chen  
*IEEE Transactions on Geoscience and Remote Sensing (TGRS), 2026*

## Abstract

Nonlinear mixing and spectral variability complicate hyperspectral unmixing. The observed spectrum of a pixel can reflect interactions among materials, while spectra of the same material can vary across a scene. We propose EBDM-Net, a dual-branch network that estimates endmembers and abundances jointly. The endmember branch uses the short-time Fourier transform to distinguish candidate spectra and exploits spatial consistency within endmember bundles to account for spectral variability. The abundance branch combines spatial–spectral attention with multiscale separable dilated convolutions to estimate material proportions at each pixel. A dual-branch nonlinear decoder reconstructs the observed spectra from both estimates. Experiments on synthetic and real hyperspectral datasets demonstrate the effectiveness of EBDM-Net for nonlinear unmixing.

## Overview

The overall framework of EBDM-Net is shown below:

<!-- Upload the architecture figure to figures/framework.png in the repository. -->
<p align="center">
  <img src="EBDM-Net.png" alt="Overall architecture of EBDM-Net" width="100%">
</p>

## Citation

If you use EBDM-Net in your research, please cite [our paper](https://doi.org/10.1109/TGRS.2026.3705087).

```bibtex
@ARTICLE{EBDM-Net2026,
  author={Huang, Yefei and Zhang, Yu and Akoudad, Youssef and Gao, Wei and Chen, Jie},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={An Endmember Bundles-Guided Dual-Branch Multiscale Network for Nonlinear Unmixing}, 
  year={2026},
  volume={64},
  number={},
  pages={5518415-5518415},
  doi={10.1109/TGRS.2026.3705087}}
```
