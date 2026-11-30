"""Alternate serialization, retaining every full checkpoint and fsync/rename."""
import os
from pathlib import Path
import torch

def atomic_legacy(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending')
    torch.save(value,pending,_use_new_zipfile_serialization=False)
    with pending.open('rb') as source:os.fsync(source.fileno())
    os.replace(pending,path)
