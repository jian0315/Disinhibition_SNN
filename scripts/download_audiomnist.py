"""
Download AudioMNIST dataset

AudioMNIST: 30,000 audio samples of spoken digits (0-9) by 60 speakers
Paper: https://arxiv.org/abs/1807.03418
Dataset: https://github.com/soerenab/AudioMNIST
"""

import os
import urllib.request
import zipfile
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file with progress bar"""
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def download_audiomnist(data_dir='./data/audiomnist'):
    """
    Download AudioMNIST dataset
    
    The dataset is available at:
    https://github.com/soerenab/AudioMNIST/releases
    
    Direct download link (if available):
    https://github.com/soerenab/AudioMNIST/releases/download/v1.0/audioMNIST.zip
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("AudioMNIST Dataset Downloader")
    print("="*60)
    
    # Try direct download from GitHub releases
    audiomnist_url = "https://github.com/soerenab/AudioMNIST/archive/refs/heads/master.zip"
    zip_path = data_dir / 'audiomnist_master.zip'
    
    print(f"\nDownloading AudioMNIST from GitHub...")
    print(f"URL: {audiomnist_url}")
    print(f"Destination: {zip_path}")
    
    try:
        if not zip_path.exists():
            download_url(audiomnist_url, zip_path)
            print(f"✓ Downloaded to {zip_path}")
        else:
            print(f"✓ Already downloaded: {zip_path}")
        
        # Extract
        print(f"\nExtracting...")
        extract_dir = data_dir / 'extracted'
        extract_dir.mkdir(exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        print(f"✓ Extracted to {extract_dir}")
        
        # Find data directory
        data_path = extract_dir / 'AudioMNIST-master' / 'data'
        if data_path.exists():
            print(f"\n✓ AudioMNIST data found at: {data_path}")
            
            # Count files
            wav_files = list(data_path.rglob('*.wav'))
            print(f"  Total audio files: {len(wav_files)}")
            
            # Show structure
            print("\nDataset structure:")
            for digit in range(10):
                digit_files = [f for f in wav_files if f.stem.startswith(f'{digit}_')]
                print(f"  Digit {digit}: {len(digit_files)} files")
            
            return data_path
        else:
            print(f"✗ Data directory not found at expected location")
            print(f"  Please check: {extract_dir}")
            return None
            
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://github.com/soerenab/AudioMNIST")
        print("2. Download the dataset")
        print(f"3. Extract to: {data_dir}")
        return None


def download_alternative():
    """
    Alternative: Provide manual download instructions
    """
    print("\n" + "="*60)
    print("Alternative Download Method")
    print("="*60)
    print("\nIf automatic download fails, please download manually:")
    print("\nOption 1: GitHub")
    print("  1. Visit: https://github.com/soerenab/AudioMNIST")
    print("  2. Click 'Code' -> 'Download ZIP'")
    print("  3. Extract to: ./data/audiomnist/")
    print("\nOption 2: Kaggle (if available)")
    print("  1. Search 'AudioMNIST' on Kaggle")
    print("  2. Download dataset")
    print("  3. Extract to: ./data/audiomnist/")
    print("\nExpected structure:")
    print("  data/audiomnist/data/")
    print("    ├── 01/")
    print("    │   ├── 0_01_0.wav")
    print("    │   ├── 0_01_1.wav")
    print("    │   └── ...")
    print("    ├── 02/")
    print("    └── ...")


if __name__ == '__main__':
    import sys
    
    # Download AudioMNIST
    data_path = download_audiomnist()
    
    if data_path:
        print("\n" + "="*60)
        print("Download Complete!")
        print("="*60)
        print(f"\nAudioMNIST data is ready at: {data_path}")
        sys.exit(0)
    else:
        download_alternative()
        sys.exit(1)

