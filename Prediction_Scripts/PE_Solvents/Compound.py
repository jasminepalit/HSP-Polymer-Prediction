import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Prediction_Scripts.predict_hsp as hsp

class Compound:
    def __init__(self, name, smiles):
        self.name = name
        self.smiles = smiles
        hsps = hsp.predict_smiles([smiles])
        self.dD = hsps['Predicted_dD'].values[0]
        self.dP = hsps['Predicted_DP'].values[0]
        self.dH = hsps['Predicted_dH'].values[0]

water = Compound("Water", "O")

print(f"{water.name}: dD={water.dD}, dP={water.dP}, dH={water.dH}")