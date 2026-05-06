# [ICASSP 2026] oKAN: Orthogonal Kolmogorov-Arnold Networks for Accurate and Interpretable Camera Pose Regression

[![Paper](https://img.shields.io/badge/Paper-ICASSP2026-red)](https://github.com/wwsbot/oKAN) 
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.11+-ee4c2c.svg)](https://pytorch.org/)

This repository is the official implementation of the ICASSP 2026 Oral paper:  
**"oKAN: Orthogonal Kolmogorov-Arnold Networks for Accurate and Interpretable Camera Pose Regression"**  
Authors: Wansong Wang, Hong Liu, Rongwei Ding  
[Paper link (to be added)] | [Project page (optional)]

> We propose **oKAN** – an orthogonal Kolmogorov-Arnold Network that replaces MLP‑based regression heads with geometry‑informed orthogonal basis functions: **Jacobi polynomials** for translation and **spherical harmonics** for rotation. oKAN achieves state‑of‑the‑art accuracy and interpretability on both indoor (7Scenes) and outdoor (Cambridge Landmarks) datasets across absolute, scene‑coordinate, and relative pose regression paradigms.

---

## 🔧 Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/wwsbot/oKAN.git
cd oKAN
pip install -r requirements.txt
