
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import Prediction_Scripts.predict_hsp as hsp

class Compound:
    def __init__(self, name, smiles, N=1):
        self.name = name
        self.smiles = smiles
        self.N = N
        hsps = hsp.predict_smiles([smiles])
        self.dD = hsps['Predicted_dD'].values[0]
        self.dP = hsps['Predicted_DP'].values[0]
        self.dH = hsps['Predicted_dH'].values[0]

    



# c = Compound("Water", "CC(O)C(=O)O")

# print(f"{c.name}: dD={c.dD}, dP={c.dP}, dH={c.dH}")