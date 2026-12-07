import numpy as np
from dscribe.descriptors import SOAP
from readysetgo.structure_clustering.global_descriptors.core import GlobalDescriptor
from ase import Atoms


class GlobalSOAPDescriptor(GlobalDescriptor):
    """Descriptor for distance matrix."""

    def __init__(self, structure: Atoms | None = None, verbose=0, dimensions=100):
        super().__init__(structure, verbose, dimensions)
        self.descriptor_name = "Global SOAP Descriptor"

    def __str__(self) -> str:
        return "GlobalSOAP"

    def predict_shape(self, n, max_l, unique_elements):
        n_elem_radial = unique_elements * n
        return int((n_elem_radial) * (n_elem_radial + 1) / 2 * (max_l + 1))

    def guess_n_and_l_for_desired_shape(self, desired_shape, unique_elements=1):
        diff_list = []

        for max_l in range(0, 20):
            for n in range(1, desired_shape):
                predicted_shape = self.predict_shape(n, max_l, unique_elements)
                diff = predicted_shape - desired_shape
                if diff < 0:
                    diff_list.append((diff, n, max_l))
                if predicted_shape == desired_shape:
                    return n, max_l

        best = max(diff_list, key=lambda x: x[0])
        return best[1], best[2]

    def make_char_vec(
        self, max_distance: float = 1.0, r_cut: float = 6.0
    ) -> np.ndarray:
        """Returns the characteristic vector from a given ase atoms object
        Args:
           max_distance (float): The maximum possible distance for the cell/structure.
           r_cut (float): The cutoff radius for the SOAP descriptor.
        """
        # assert self.dimensions > 0, "Dimensions must be greater than 1 for SOAP descriptor."

        if self.structure is None:
            raise ValueError("Structure is not set for the Global Descriptor object.")
        # Setup

        # predicted_shape=int(n*(n+1)/2)*(max_l+1)
        soap_vector=np.zeros(self.dimensions) # ensure dimensions is large enough, extra dimensions will be zero-padded, if dimensions is too small, the vector will be truncated and information will be lost
        n_max, l_max = self.guess_n_and_l_for_desired_shape(
            self.dimensions,
            unique_elements=len(np.unique([atom.symbol for atom in self.structure])),
        )

        average_soap = SOAP(
            species=self.structure.get_chemical_symbols(),
            r_cut=r_cut,
            n_max=n_max,
            l_max=l_max,
            periodic=bool(self.structure.pbc.any()),
            average="inner",
            sparse=False,
        )
        
        soap_vector[:len(average_soap.create(self.structure))] = average_soap.create(self.structure)

        return soap_vector/np.max(soap_vector) # normalize the vector to ensure the values are between 0 and 1, this is important for distance calculations and hashing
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
