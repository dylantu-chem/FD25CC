from rdkit import Chem
from rdkit import RDLogger
from pathlib import Path


RDLogger.DisableLog('rdApp.*')


class GCN_Encoding:
    """Encode one SDF containing exactly one readable molecular record."""

    def __init__(self, sdf_file: str) -> None:
        self.sdf_file = str(Path(sdf_file).expanduser().resolve())
        if not Path(self.sdf_file).is_file():
            raise FileNotFoundError(f"SDF file not found: {self.sdf_file}")
        try:
            supplier = Chem.SDMolSupplier(self.sdf_file, sanitize=False)
        except OSError as exc:
            raise ValueError(
                f"expected exactly one readable molecule; cannot open empty or unreadable SDF: {self.sdf_file}"
            ) from exc
        count = len(supplier)
        if count != 1:
            raise ValueError(f"expected exactly one SDF record, found {count}: {self.sdf_file}")
        self.mol = supplier[0]
        if self.mol is None or self.mol.GetNumAtoms() == 0:
            raise ValueError(f"expected exactly one readable, nonempty molecule: {self.sdf_file}")
        self.GCN0()
        self.GCN1()
        self.GCN0_GCN0()
        self.GCN2()

    def GCN0(self):
        self.GCN0_list = []
        for atom in self.mol.GetAtoms():
            if atom.GetSymbol() == 'H':
                GCN0 = ''
            else:
                neighbor_list = [neighbor_atom.GetSymbol() for neighbor_atom in atom.GetNeighbors()]
                num_neighbor_H = neighbor_list.count('H')
                num_neighbor_heavy = len(neighbor_list) - num_neighbor_H
                GCN0 = f'{atom.GetSymbol()}{num_neighbor_heavy}{num_neighbor_H}'
            self.GCN0_list.append(GCN0)
    def GCN0_GCN0(self):
        self.GCN0_GCN0_list = []
        for i, atom in enumerate(self.mol.GetAtoms()):
            self_GCN0 = self.GCN0_list[i]
            neighbor_idx_list = [neighbor_atom.GetIdx() for neighbor_atom in atom.GetNeighbors()]
            if atom.GetSymbol() != 'H':
                for idx in neighbor_idx_list:
                    if self.GCN0_list[idx] and i < idx:
                        neighbor_GCN0 = self.GCN0_list[idx]
                        lists = [self_GCN0, neighbor_GCN0]
                        self.GCN0_GCN0_list.append("".join(sorted(lists)))
                    elif self.GCN0_list[idx] == '':
                        neighbor_GCN0 = self.GCN0_list[idx]
                        lists = [self_GCN0, 'H']
                        self.GCN0_GCN0_list.append("".join(sorted(lists)))
            else:
                for idx in neighbor_idx_list:
                    if self.GCN0_list[idx] == '' and i < idx:
                        self.GCN0_GCN0_list.append('HH')
    def GCN1(self):
        self.GCN1_list = []
        for i, atom in enumerate(self.mol.GetAtoms()):
            if atom.GetSymbol() == 'H':
                GCN1 = ''
            else:
                neighbor_idx_list = [neighbor_atom.GetIdx() for neighbor_atom in atom.GetNeighbors()]
                neighbor_GCN0_list = []
                for idx in neighbor_idx_list:
                    if self.GCN0_list[idx] == '':
                        continue
                    neighbor_GCN0_list.append(self.GCN0_list[idx])
                if neighbor_GCN0_list:
                    neighbor_GCN0_list.sort(reverse = True)
                    GCN1 = f"{self.GCN0_list[atom.GetIdx()]}({','.join(neighbor_GCN0_list)})"
                else:
                    GCN1 = self.GCN0_list[atom.GetIdx()]
            self.GCN1_list.append(GCN1)

    def GCN2(self):
        self.GCN2_list = []
        for i, atom in enumerate(self.mol.GetAtoms()):
            if atom.GetSymbol() == 'H':
                GCN2 = ''
            else:
                neighbor_idx_list = [neighbor_atom.GetIdx() for neighbor_atom in atom.GetNeighbors()]
                neighbor_GCN1_list = []
                for idx in neighbor_idx_list:
                    if self.GCN1_list[idx] == '':
                        continue
                    neighbor_GCN1_list.append(self.GCN1_list[idx])
                if neighbor_GCN1_list:
                    neighbor_GCN1_list.sort(reverse = True)
                    GCN2 = f"{self.GCN0_list[atom.GetIdx()]}[{','.join(neighbor_GCN1_list)}]"
                else:
                    GCN2 = self.GCN0_list[atom.GetIdx()]
            self.GCN2_list.append(GCN2)
