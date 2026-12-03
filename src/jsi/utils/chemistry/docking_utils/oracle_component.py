"""
This module contains the OracleComponent class, which is the base class for all oracles.
Many individual OracleComponents are based on code from https://github.com/MolecularAI/reinvent-scoring/tree/main/reinvent_scoring/scoring/score_components.

Source: https://github.com/schwallergroup/saturn/blob/master/oracles/oracle_component.py
"""
from abc import ABC, abstractmethod
from rdkit.Chem import Mol
import numpy as np
from jsi.utils.chemistry.docking_utils.dataclass import OracleComponentParameters


class OracleComponent(ABC):
    """
    Base class for all OracleComponents. 
    OracleComponents are used to calculate the properties of a set of molecules.
    """
    def __init__(self, parameters: OracleComponentParameters) -> None:
        self.parameters = parameters
        self.name = parameters.name
        self.weight = parameters.weight
        self.preliminary_check = parameters.preliminary_check
        self.specific_parameters = parameters.specific_parameters

    @abstractmethod
    def __call__(self, mols: np.ndarray[Mol]) -> np.ndarray[float]:
        """
        Each OracleComponent implements this method with specifics depending on the property being calculated.
        """
        raise NotImplementedError("__call__ method is not implemented")

