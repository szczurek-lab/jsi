import os

import numpy as np

# from src.joint_improvement.hyformer.model import Hyformer
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from tqdm import tqdm


def merge_npz(filename, output_name, base_dir):
    seed_dirs = [os.path.join(base_dir, f"seed_{i}") for i in range(10)]

    data_list = []

    # load all files
    for d in seed_dirs:
        path = os.path.join(d, filename)
        data = np.load(path)
        data_list.append({k: data[k] for k in data.files})

    # assume all files have same keys
    keys = data_list[0].keys()

    merged = {}
    for k in keys:
        merged[k] = np.concatenate([d[k] for d in data_list], axis=0)

    out_path = os.path.join(base_dir, output_name)
    np.savez_compressed(out_path, **merged)

    # print(f"Saved {out_path}")
    # for k,v in merged.items():
    #     print(k, v.shape)


# -----------------------
# Convert SMILES -> fingerprints
# -----------------------
def smiles_to_fp(smiles_list, radius=2, fpSize=2048):
    fps = []
    valid_idx = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        generator = GetMorganGenerator(radius=radius, fpSize=fpSize)
        fp = generator.GetFingerprint(mol)
        fps.append(fp)
        valid_idx.append(i)

    return fps, valid_idx


for target in ["5ht1b", "braf", "fa7", "jak2", "parp1"]:
    # Merge all the training data (i.e., all seeds)
    # Merge all the test data (i.e., all seeds)
    base_dir = f"data/zinc250k/docking/{target}"
    print(f"Processing: {base_dir}")

    merge_npz("train.npz", "train_merged.npz", base_dir=base_dir)
    merge_npz("test.npz", "test_merged.npz", base_dir=base_dir)

    train_merged = np.load(base_dir + "/train_merged.npz")
    test_merged = np.load(base_dir + "/test_merged.npz")
    # Get X and y
    train_smiles = train_merged["sequence"]
    test_smiles = test_merged["sequence"]
    test_y = test_merged["target"]

    # train data: smiles -> fingerprints
    print("Processing train fingerprints...")
    train_fps, _ = smiles_to_fp(train_smiles)

    # test data: smiles -> fingerprints
    print("Processing test fingerprints...")
    test_fps, test_valid_idx = smiles_to_fp(test_smiles)
    test_smiles = test_smiles[test_valid_idx]
    test_y = test_y[test_valid_idx]

    # -----------------------
    # Compute max Tanimoto similarity
    # -----------------------
    max_sims = []

    for tfp in tqdm(test_fps):
        sims = DataStructs.BulkTanimotoSimilarity(tfp, train_fps)
        max_sims.append(max(sims))

    max_sims = np.array(max_sims)

    # -----------------------
    # Bin results
    # -----------------------
    def assign_bin(s):
        if s < 0.4:
            return 0  # low similarity
        elif s < 0.6:
            return 1  # medium
        else:
            return 2  # high

    bins = np.array([assign_bin(s) for s in max_sims])

    low_idx = bins == 0
    mid_idx = bins == 1
    high_idx = bins == 2

    # Low similarity
    np.savez(base_dir + "/test_low.npz", sequence=test_smiles[low_idx], target=test_y[low_idx])

    # Medium similarity
    np.savez(base_dir + "/test_mid.npz", sequence=test_smiles[mid_idx], target=test_y[mid_idx])

    # High similarity
    np.savez(base_dir + "/test_high.npz", sequence=test_smiles[high_idx], target=test_y[high_idx])

    print("Saved test_low.npz, test_mid.npz, test_high.npz")
    # for model_pt in models_pt:
    #     model = Hyformer()
    #     state_dict = torch.load(model_pt, map_location="cpu")
    #     model.load_state_dict(state_dict)
    #     model.eval()
    # load model like in Hyformer classic paper
    # compute RMSE on your own
