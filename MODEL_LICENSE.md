# Cross3R model weights licence

The Cross3R model weights (`cross3r.safetensors` and its `config.json`, distributed separately from this repository) are

Copyright (c) 2026, the Cross3R authors

and are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

- Summary: https://creativecommons.org/licenses/by-nc/4.0/
- Legal code: https://creativecommons.org/licenses/by-nc/4.0/legalcode

In short, you may copy, redistribute and adapt the weights **for non-commercial purposes only**, provided that you give appropriate credit (please cite the paper below), provide a link to the licence, and indicate if changes were made. The weights are provided as is, without warranties of any kind (see Section 5 of the legal code).

## Derived from the π³ (Pi3) weights

The Cross3R weights are derived from the π³ (Pi3) model weights (https://github.com/yyfz/Pi3), which are released under CC BY-NC 4.0. The π³ authors note that, due to the nature of their training datasets, their weights are restricted to non-commercial research and educational purposes, and that redistribution must keep this restriction. The same restriction applies to the Cross3R weights.

## Other components

- The code in this repository is licensed separately: see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The SegFormer-B5 weights used for sky masking are not part of the Cross3R weights. They are downloaded from Hugging Face at run time and remain under NVIDIA's licence for them (see THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@inproceedings{wang2026cross3r,
  title={Seeing Across Skies and Streets: Feedforward 3D Reconstruction from Satellite, Drone, and Ground Images},
  author={Wang, Qiwei and Tuo, Zhongyao and Ze, Xianghui and Shi, Yujiao},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```
