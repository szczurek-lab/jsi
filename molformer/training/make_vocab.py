import regex as re

# Your tokenizer's regular expression pattern
PATTERN = (
    "(\\[[^\\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\\(|\\)|\\.|=|#|-|\\+|\\\\|\\/|:|~|@|\\?|>|\\*|\\$|\\%[0-9]{2}|[0-9])"
)


def extract_smiles_from_smi(file_path):
    smiles_list = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip empty lines or comment lines
            if not line or line.startswith("#"):
                continue
            # .smi files typically have SMILES in the first column, separated by space/tab from the name
            smiles = line.split()[0]
            smiles_list.append(smiles)
    return smiles_list


def generate_vocab_from_files(smi_files, output_path="vocab.txt"):
    unique_tokens = set()

    for file_path in smi_files:
        print(f"Reading and tokenizing {file_path}...")
        smiles_list = extract_smiles_from_smi(file_path)

        for smiles in smiles_list:
            tokens = re.findall(PATTERN, smiles)
            unique_tokens.update(tokens)

    # Standard special tokens used by the tokenizer
    special_tokens = ["<pad>", "<bos>", "<eos>", "<mask>"]

    # Sort dataset tokens alphabetically (excluding special tokens if they matched)
    dataset_tokens = sorted(list(unique_tokens - set(special_tokens)))

    # Combine special tokens at the top with dataset tokens
    all_tokens = special_tokens + dataset_tokens

    # Write to vocab.txt
    with open(output_path, "w", encoding="utf-8") as f:
        for token in all_tokens:
            f.write(token + "\n")

    print(f"Successfully generated '{output_path}' with {len(all_tokens)} total tokens!")


# --- Run the script ---
if __name__ == "__main__":
    # Replace with the actual paths to your two .smi files
    files_to_process = ["../../data/chembl/data/smi/train.smi", "../../data/chembl/data/smi/test.smi"]

    generate_vocab_from_files(files_to_process, output_path="custom_vocab.txt")
