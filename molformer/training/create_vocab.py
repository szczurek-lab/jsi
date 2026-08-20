import collections

import regex as re
import torch

# The exact regex pattern used by your Encoder class
PATTERN = (
    "(\\[[^\\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\\(|\\)|\\.|=|#|-|\\+|\\\\|\\/|:|~|@|\\?|>|\\*|\\$|\\%[0-9]{2}|[0-9])"
)


def build_pth_vocab(smi_files, output_path="chembl_canon_zinc_final_vocab_sorted.pth"):
    token_counts = collections.Counter()

    for file_path in smi_files:
        print(f"Processing {file_path}...")
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Extract SMILES from the first column of the .smi file
                smiles = line.split()[0]
                tokens = re.findall(PATTERN, smiles)
                token_counts.update(tokens)

    # Sort by frequency (most common first) to maintain compatibility with original structures
    sorted_vocab = collections.OrderedDict(token_counts.most_common())

    # Save as a PyTorch file matching your Encoder's expectation
    torch.save(sorted_vocab, output_path)
    print(f"Successfully generated and saved new vocabulary to {output_path}")
    print(f"Total unique tokens found: {len(sorted_vocab)}")


if __name__ == "__main__":
    # Replace with the paths to your two .smi files
    files_to_process = [
        "../../data/chembl/data/smi/train.smi",
        "../../data/chembl/data/smi/test.smi",
    ]

    build_pth_vocab(files_to_process)
