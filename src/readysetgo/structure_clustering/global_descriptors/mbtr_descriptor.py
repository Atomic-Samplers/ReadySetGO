import numpy as np
from dscribe.descriptors import MBTR
from readysetgo.structure_clustering.global_descriptors.core import GlobalDescriptor
from ase import Atoms

class MBTRDescriptor(GlobalDescriptor):
    """Descriptor for distance matrix."""

    def __init__(self, structure: Atoms | None = None, verbose=0, dimensions=100):
        super().__init__(structure, verbose, dimensions)
        self.descriptor_name = "Global MBTR Descriptor"

    def __str__(self) -> str:
        return "MBTR"
    
    def predict_shape(self, n_elements, n_grid, k=2):
        
        if k == 1:
            n_features = n_elements * n_grid
        if k == 2:
            n_features = (n_elements * (n_elements + 1) / 2) * n_grid
        if k == 3:
            n_features = (n_elements * n_elements * (n_elements + 1) / 2) * n_grid

        return int(n_features)
    
    def guess_n_for_desired_shape(self, desired_shape, unique_elements=1, k=2):
        good_n_list = []
        for n in range(1, desired_shape):
            
            predicted_shape = self.predict_shape(unique_elements, n, k)
            if predicted_shape > desired_shape:
                break
            else:
                good_n_list.append(n)

        best = max(good_n_list)
        return best
    
    def make_char_vec(self, max_distance: float =1.0) -> np.ndarray:
        """Returns the characteristic vector from a given ase atoms object
         Args:
            max_distance (float): The maximum possible distance for the cell/structure.
        """
        assert self.dimensions > 1, "Dimensions must be greater than 1 for MBTR descriptor."
        
        if self.structure is None:
            raise ValueError("Structure is not set for the Global Descriptor object.")
        # Setup
        n_dims= self.guess_n_for_desired_shape(self.dimensions, unique_elements=len(np.unique([atom.symbol for atom in self.structure])), k=2)
        
        mbtr = MBTR(
            species=self.structure.get_chemical_symbols(),
            geometry={"function": "inverse_distance"},
            grid={"min": 0, "max": 1, "n": n_dims, "sigma": 0.1},
            weighting={"function": "exp", "scale": 0.5, "threshold": 1e-3},
            periodic=bool(self.structure.pbc.any()),
            normalization="l2",
        )   
       
        gd=np.zeros(self.dimensions) 
        gd[:len(mbtr.create(self.structure))] = mbtr.create(self.structure)
       
        return np.array(gd)
    
    
    def get_max_possible_distance(self):
        """
        Returns the maximum possible distance for the cell in periodic boundary conditions.

        Note: This calculation assumes the cell is orthogonal (rectangular).
        For non-orthogonal cells, this may not represent the true maximum possible distance.
        """
        return 1
    
    def scale_global_descriptor_length(self):
        """
        Scales the global descriptor length to a standard size
        """
        return