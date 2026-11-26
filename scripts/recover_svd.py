"""
Recover the ORIGINAL Surprise SVD (models/svd_model.pkl) into a NumPy-only file.

Why: on the project's Windows machine an Application Control policy blocks Surprise's
compiled `matrix_factorization` module, so the pickle cannot be loaded there. This script
does NOT bypass that policy. Run it on any machine/OS where `import surprise` works
(e.g. Linux, WSL, Google Colab). It copies the learned parameters (mu, bu, bi, pu, qi)
into models/svd_recovered.npz, which needs only NumPy. It then re-evaluates the model on
the notebook's test split and compares with data/processed/svd_evaluation.csv.

The original pickle is read only, never modified. Security note: unpickling runs code from the
file, so only do this with your own pickle.

Usage:  python scripts/recover_svd.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from recsys import data_loader, paths
from recsys.collaborative import MatrixFactorizationModel


def main():
    try:
        model = joblib.load(paths.ORIGINAL_SVD_PICKLE)
    except Exception as error:
        print(f"Could not load {paths.ORIGINAL_SVD_PICKLE.name}: {error}")
        print("If this is the Windows 'Application Control' message, run this script on another "
              "machine (Linux/WSL/Colab) and copy models/svd_recovered.npz back. Do not disable "
              "the security policy.")
        return 1

    recovered = MatrixFactorizationModel.from_surprise_svd(model)
    recovered.save(paths.RECOVERED_SVD_NPZ)
    print(f"Saved {paths.RECOVERED_SVD_NPZ}")

    _, test = data_loader.split_ratings(data_loader.load_ratings())
    surprise_pred = np.array([model.predict(r.User_Id, r.Place_Id).est for r in test.itertuples()])
    numpy_pred = np.array([recovered.predict(r.User_Id, r.Place_Id) for r in test.itertuples()])
    y = test["Place_Ratings"].to_numpy()
    rmse, mae = np.sqrt(np.mean((numpy_pred - y) ** 2)), np.mean(np.abs(numpy_pred - y))
    print(f"Max |Surprise - NumPy| prediction difference: {np.abs(surprise_pred - numpy_pred).max():.2e}")
    print(f"Recovered model on notebook test split: RMSE={rmse:.6f}  MAE={mae:.6f}")

    recorded = pd.read_csv(paths.ORIGINAL_SVD_RESULTS).set_index("Model").loc["SVD - Optimized"]
    print(f"Recorded in svd_evaluation.csv:         RMSE={recorded.RMSE:.6f}  MAE={recorded.MAE:.6f}")
    ok = abs(rmse - recorded.RMSE) < 1e-6 and abs(mae - recorded.MAE) < 1e-6
    print("MATCH: recovery verified." if ok else "MISMATCH: investigate before using this model.")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
