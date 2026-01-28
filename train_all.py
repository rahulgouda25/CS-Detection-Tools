
from pathlib import Path
from src.phishing.train import train_phishing
from src.bruteforce.train import train_bruteforce

def main():
    # Update these paths if your dataset filenames differ
    phishing_dataset = "datasets/phishing_urls.csv"
    bruteforce_logs = "datasets/auth_logs.csv"

    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)

    print("[*] Training phishing URL detector...")
    ph_meta = train_phishing(phishing_dataset, str(out_dir))
    print("[+] Phishing done:", ph_meta["chosen"], "AUC:", ph_meta["roc_auc"])

    print("[*] Training brute force detector...")
    bf_meta = train_bruteforce(bruteforce_logs, str(out_dir))
    print("[+] Brute force done. Meta saved.")

if __name__ == "__main__":
    main()
