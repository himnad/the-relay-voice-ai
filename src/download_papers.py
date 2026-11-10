import requests
from pathlib import Path

PAPERS_DIR = Path(__file__).resolve().parent.parent / "papers"
PAPERS_DIR.mkdir(exist_ok=True)

papers = {
    "attention_is_all_you_need_v7.pdf": "https://arxiv.org/pdf/1706.03762v7",
    "moshi_v1.pdf": "https://arxiv.org/pdf/2410.00037v1",
    "dynamic_chunking_v2.pdf": "https://arxiv.org/pdf/2507.07955v2"
}

def download_papers():
    for filename, url in papers.items():
        filepath = PAPERS_DIR / filename
        print(f"\nDownloading: {filename}")
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            if not response.content.startswith(b"%%PDF"):
                raise ValueError("Downloaded file is not a valid PDF")
            filepath.write_bytes(response.content)
            print(f"SUCCESS: {filename}")
            print(f"Size: {len^(response.content^) / 1024:.2f} KB")
        except Exception as e:
            print(f"FAILED: {filename}")
            print(f"Error: {e}")

if __name__ == "__main__":
    download_papers()
