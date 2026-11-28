import gzip

files = [
    "geno_data_1.txt.gz",
    "phenoData/pheno_data_30C.txt.gz",
    "phenoData/SNP_list.txt",
    "phenoData/segregant_info.txt"
]

for path in files:
    print("\nFILE:", path)

    opener = gzip.open if path.endswith(".gz") else open

    with opener(path, "rt") as f:
        for _ in range(3):
            print(f.readline()[:300].strip())