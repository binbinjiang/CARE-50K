"""Independent single-view and alternate-view branches."""
from atom_adapter import *
import sys
from rdkit import Chem
from utils.Dataset import InferenceDataset
from utils.chemistry_parse import clear_map_number
from gpu_decode import rdBase

def alternate(self, query):
    # Re-root at a peripheral atom far from canonical start.
    mol = Chem.MolFromSmiles(clear_map_number(query.split('>>')[1]))
    if len(Chem.GetMolFrags(mol))!=1:
        return standard(self,query)
    i = int(Chem.GetDistanceMatrix(mol)[0].argmax())
    return [Chem.MolToSmiles(mol,rootedAtAtom=i)]

standard = InferenceDataset.get_augmented_products
def branch(split, mode):
    fix_seed(2026)
    RDLogger.DisableLog('rdApp.*')
    file = data/f'canonicalized_raw_{split}.csv'
    with file.open() as f:
        inputs = [('>>'+r[key].split('>>')[1], int(r['class'])) for r in csv.DictReader(f)]
    model,tok = build(out/'adapter.pt' if 'adapter' in mode else None)
    InferenceDataset.get_augmented_products = alternate if 'alt' in mode else standard
    try:
        rows = decode(model,tok,inputs,list(range(len(inputs))),1)
    finally:
        InferenceDataset.get_augmented_products = standard
    dest = root/f'work/fusion_{split}_{mode}.json'
    dest.write_text(json.dumps(dict(mode=mode,data=sha(file),code=sha(__file__),
        base=sha(base/'our_class_known.pth'),adapter=sha(out/'adapter.pt'),rdkit=rdBase.rdkitVersion,
        answer=[rows[i] for i in range(len(inputs))])))
    return rows

if __name__=='__main__':
    for mode in sys.argv[1:]:
        branch('val',mode)

