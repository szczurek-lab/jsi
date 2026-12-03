"""
Data classes for oracle component parameters.

Source: https://github.com/schwallergroup/saturn/blob/master/oracles/dataclass.py
"""
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class OracleComponentParameters:
    name: str
    weight: float = 1.0
    # preliminary_check is a flag to indicate whether an OracleComponent should be executed first.
    # If this OracleComponent is not satisfied, the SMILES is discarded. 
    # The intended use case is for MPO objectives with expensive components, e.g., MD, 
    # where the other objectives are cheap to compute and should be satisfied, e.g., MW < 500 Da.
    preliminary_check: bool = False
    # specific parameters contain oracle-specific parameters, e.g., reference SMILES for Tanimoto similarity
    specific_parameters: Dict[str, Any] = field(default_factory=dict)


