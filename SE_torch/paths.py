"""Locations of the network file, data tensors, model checkpoints and configs."""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
CONFIG_DIR = os.path.join(ROOT, "analysis", "configs")
NET_FILE = os.path.join(os.path.dirname(ROOT), "nets", "ieee118_186.mat")
