"""Choose readable 2D coordinates while retaining the input stereochemistry."""

from math import hypot
from statistics import median

from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D


def _layout_quality(drawing):
    conformer = drawing.GetConformer()
    points = [(conformer.GetAtomPosition(i).x, conformer.GetAtomPosition(i).y)
              for i in range(drawing.GetNumAtoms())]
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in drawing.GetBonds()]
    lengths = [hypot(points[b][0] - points[a][0], points[b][1] - points[a][1])
               for a, b in bonds]
    typical_length = median(lengths) if lengths else 1.0
    length_ratio = max(lengths, default=1.0) / typical_length if typical_length else float("inf")

    def side(a, b, c):
        ax, ay = points[a]
        bx, by = points[b]
        cx, cy = points[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    crossings = 0
    for index, (a, b) in enumerate(bonds):
        for c, d in bonds[:index]:
            if c in (a, b) or d in (a, b):
                continue
            if side(a, b, c) * side(a, b, d) < -1e-8 and side(c, d, a) * side(c, d, b) < -1e-8:
                crossings += 1
    return crossings, length_ratio


def _depicts(drawing, smiles):
    # Read back the prepared drawing. Alkene geometry can change with the
    # 2D coordinates even when the in-memory bond stereo tags are unchanged.
    restored = Chem.MolFromMolBlock(Chem.MolToMolBlock(drawing, forceV3000=True))
    return restored is not None and Chem.MolToSmiles(restored, isomericSmiles=True) == smiles


def _coordgen_drawing(mol, explicit_hydrogens):
    molecule = Chem.AddHs(mol) if explicit_hydrogens else Chem.Mol(mol)
    params = rdCoordGen.CoordGenParams()
    if explicit_hydrogens:
        params.minimizerPrecision = params.sketcherQuickPrecision
    rdCoordGen.AddCoords(molecule, params)
    if explicit_hydrogens:
        # Transfer the original atoms' coordinates and keep their indices for
        # highlighting. Added hydrogens just guide the layout.
        coordinate_source = molecule.GetConformer()
        conformer = Chem.Conformer(mol.GetNumAtoms())
        conformer.Set3D(False)
        for index in range(mol.GetNumAtoms()):
            conformer.SetAtomPosition(index, coordinate_source.GetAtomPosition(index))
        molecule = Chem.Mol(mol)
        molecule.RemoveAllConformers()
        molecule.AddConformer(conformer)
    return rdMolDraw2D.PrepareMolForDrawing(molecule, addChiralHs=False)


def prepared_depiction(mol):
    """Return a display copy and its number of nonadjacent bond crossings."""
    smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    original = rdMolDraw2D.PrepareMolForDrawing(mol)
    quality = _layout_quality(original)
    best = original if _depicts(original, smiles) else None
    # Most structures already have a usable RDKit sketch. Retry only when
    # needed, to avoid running CoordGen on every reference in a large report.
    if best is not None and quality[0] == 0:
        return best, 0

    has_stereo_alkene = any(bond.GetBondType() == Chem.BondType.DOUBLE
                            and bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in mol.GetBonds())
    # Explicit hydrogens can guide the layout of a stereogenic alkene.
    for explicit_hydrogens in ((False, True) if has_stereo_alkene else (False,)):
        try:
            candidate = _coordgen_drawing(mol, explicit_hydrogens)
            score = _layout_quality(candidate)
            if (best is None or score < quality) and _depicts(candidate, smiles):
                best, quality = candidate, score
                if quality[0] == 0 and quality[1] <= 2.0:
                    break
        except (RuntimeError, ValueError):
            continue
    return best, quality[0]
