"""
Data loaders for multimodal SNN training.

MNIST visual + AudioMNIST (or synthetic) audio with deterministic pairing.
Label counter map is cached on disk under the MNIST root to avoid full scans.

Audio (real) pipeline:
  - mfcc / melspec (torchaudio): wav → MFCC or Mel → optional CMVN / minmax → vector.
  - librosa_mel_notebook: librosa.load(sr=22050) → melspectrogram (power) → per-file
    min-max to [0,1] → bilinear resize to mel_resize_hw → flatten (Kaggle notebook style).
    Optional disk cache (default on): data_root/librosa_mel_tensor_cache/<pairing_key>/*.pt
    so later epochs and reruns skip librosa.

For meaningful audio-only learning, `use_real_audio=True` and a valid `audio_root`
are required. Synthetic audio (`use_real_audio=False`) is uniform noise and is
**not label-informative** (for smoke tests only).
"""

import hashlib
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import torchaudio
import torchaudio.transforms as AT
import numpy as np
from typing import Any, Tuple, Dict, Optional
from pathlib import Path


class MultimodalMNIST(Dataset):
    """
    Multimodal dataset: MNIST images + real or synthetic audio.
    Pairing: N-th MNIST sample of digit k uses N-th audio file of digit k (within label).
    """

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        visual_size: int = 784,
        audio_size: int = 128,
        download: bool = True,
        use_real_audio: bool = True,
        audio_root: str = "./data/audiomnist/extracted/AudioMNIST-master/data",
        audio_feature: str = "mfcc",
        n_mfcc: int = 40,
        audio_norm: str = "cmvn_time",
        cache_label_counter_map: bool = True,
        librosa_sr: int = 22050,
        mel_resize_hw: Tuple[int, int] = (64, 64),
        cache_librosa_mel_to_disk: bool = True,
        librosa_mel_cache_dir: Optional[str] = None,
    ):
        super().__init__()

        self.visual_size = visual_size
        self.audio_size = audio_size
        self.use_real_audio = use_real_audio
        self.audio_root = Path(audio_root)
        self.audio_feature = audio_feature
        self.n_mfcc = n_mfcc
        self.audio_norm = audio_norm
        self.cache_label_counter_map = cache_label_counter_map
        self.librosa_sr = int(librosa_sr)
        self.mel_resize_hw = (int(mel_resize_hw[0]), int(mel_resize_hw[1]))
        self.cache_librosa_mel_to_disk = bool(cache_librosa_mel_to_disk)
        self._librosa_mel_cache_user_dir = (
            Path(librosa_mel_cache_dir) if librosa_mel_cache_dir is not None else None
        )
        self._librosa_mel_cache_root = Path(root)
        if audio_norm not in ("cmvn_time", "minmax_per_sample", "none"):
            raise ValueError(
                f"audio_norm must be cmvn_time, minmax_per_sample, or none; got {audio_norm!r}"
            )

        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        )

        self.mnist = torchvision.datasets.MNIST(
            root=root, train=train, transform=transform, download=download
        )

        if use_real_audio and self.audio_root.exists():
            print(f"Using real audio from: {self.audio_root}")
            self._load_audio_files()
            self._build_label_counter()

            if audio_feature == "mfcc":
                self.feature_extractor = AT.MFCC(
                    sample_rate=8000,
                    n_mfcc=min(self.n_mfcc, audio_size),
                    melkwargs={"n_fft": 512, "n_mels": 128, "hop_length": 160},
                )
                eff_c = min(self.n_mfcc, self.audio_size)
                print(
                    f"Audio pipeline: mfcc, norm={self.audio_norm}, "
                    f"coeffs={eff_c} (padded to audio_size={self.audio_size})"
                )
            elif audio_feature == "melspec":
                self.feature_extractor = AT.MelSpectrogram(
                    sample_rate=8000,
                    n_fft=512,
                    n_mels=audio_size,
                    hop_length=160,
                )
                print(
                    f"Audio pipeline: melspec, norm={self.audio_norm}, "
                    f"n_mels={self.audio_size}"
                )
            elif audio_feature == "librosa_mel_notebook":
                self.feature_extractor = None
                flat = self.mel_resize_hw[0] * self.mel_resize_hw[1]
                if self.audio_size != flat:
                    print(
                        f"Note: audio_size {self.audio_size} -> {flat} "
                        f"(mel_resize_hw {self.mel_resize_hw})."
                    )
                    self.audio_size = flat
                print(
                    f"Audio pipeline: librosa_mel_notebook — "
                    f"librosa.load(sr={self.librosa_sr}), melspectrogram, "
                    f"minmax [0,1], resize{self.mel_resize_hw}, flatten={self.audio_size}"
                )
                if self.cache_librosa_mel_to_disk:
                    if self._librosa_mel_cache_user_dir is not None:
                        self._librosa_mel_cache_root = self._librosa_mel_cache_user_dir
                    else:
                        self._librosa_mel_cache_root = (
                            Path(root)
                            / "librosa_mel_tensor_cache"
                            / self._audio_pairing_cache_key()
                        )
                    print(f"  librosa mel tensor cache: {self._librosa_mel_cache_root}")
            else:
                self.feature_extractor = None
                print(f"Audio pipeline: {audio_feature} (no torchaudio feature extractor)")
        else:
            if use_real_audio:
                print(f"Warning: Audio directory not found at {self.audio_root}")
                print("Falling back to synthetic audio")
            else:
                print("Using synthetic audio spectrograms")
            self.use_real_audio = False
            self.audio_files = None
            self.label_counter_map = None
            self.feature_extractor = None
            print(
                "WARNING: synthetic audio is not correlated with class labels; "
                "audio-only learning requires real AudioMNIST (use_real_audio=True, valid audio_root)."
            )

    def _load_audio_files(self) -> None:
        self.audio_files = {}
        speaker_dirs = sorted([d for d in self.audio_root.iterdir() if d.is_dir()])

        for label in range(10):
            files = []
            for speaker_dir in speaker_dirs:
                pattern = f"{label}_*.wav"
                files.extend(sorted(speaker_dir.glob(pattern)))
            self.audio_files[label] = files

        total = sum(len(files) for files in self.audio_files.values())
        print(f"Loaded {total} audio files from AudioMNIST")
        for label, files in self.audio_files.items():
            print(f"  Digit {label}: {len(files)} files")

    def _audio_pairing_cache_key(self) -> str:
        if self.audio_feature == "mfcc":
            eff_nm = min(self.n_mfcc, self.audio_size)
            return f"{self.audio_feature}_a{self.audio_size}_nm{eff_nm}"
        if self.audio_feature == "melspec":
            return f"{self.audio_feature}_a{self.audio_size}"
        if self.audio_feature == "librosa_mel_notebook":
            h, w = self.mel_resize_hw
            return f"librosa_nb_{h}x{w}_sr{self.librosa_sr}_a{self.audio_size}"
        return f"{self.audio_feature}_a{self.audio_size}"

    def _label_counter_cache_path(self) -> Path:
        base = (
            Path(self.mnist.root)
            / "multimodal_pairing_cache"
            / self._audio_pairing_cache_key()
        )
        split = "train" if self.mnist.train else "test"
        n = len(self.mnist)
        return base / f"label_counter_{split}_{n}.json"

    def _label_counter_cache_path_legacy(self) -> Path:
        cache_dir = Path(self.mnist.root) / "multimodal_pairing_cache"
        split = "train" if self.mnist.train else "test"
        n = len(self.mnist)
        return cache_dir / f"label_counter_{split}_{n}.json"

    def _build_label_counter(self) -> None:
        n = len(self.mnist)
        cache_path = self._label_counter_cache_path()
        legacy_path = self._label_counter_cache_path_legacy()

        def _payload_audio_matches(payload: dict) -> bool:
            if not payload.get("map"):
                return False
            if "audio_feature" not in payload:
                return True
            eff_nm = min(self.n_mfcc, self.audio_size) if self.audio_feature == "mfcc" else None
            if payload.get("audio_feature") != self.audio_feature:
                return False
            if payload.get("audio_size") != self.audio_size:
                return False
            if self.audio_feature == "mfcc" and payload.get("n_mfcc") != eff_nm:
                return False
            if self.audio_feature == "librosa_mel_notebook":
                if payload.get("librosa_sr") != self.librosa_sr:
                    return False
                mr = payload.get("mel_resize_hw")
                if mr is None or tuple(mr) != self.mel_resize_hw:
                    return False
            return True

        for path in (cache_path, legacy_path):
            if not (self.cache_label_counter_map and path.exists()):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if payload.get("n_samples") != n or not _payload_audio_matches(payload):
                    continue
                self.label_counter_map = {
                    int(k): tuple(v) for k, v in payload["map"].items()
                }
                if len(self.label_counter_map) != n:
                    continue
                counts: Dict[int, int] = {i: 0 for i in range(10)}
                for _, (lab, _) in self.label_counter_map.items():
                    counts[int(lab)] += 1
                print(f"Loaded label counter map from cache: {path}")
                print("Label counts:")
                for lab in range(10):
                    print(f"  Label {lab}: {counts[lab]} visual samples")
                return
            except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError):
                continue

        self.label_counter_map = {}
        label_counts = {i: 0 for i in range(10)}
        print("Building label counter map for proper pairing...")
        for idx in range(n):
            _, label = self.mnist[idx]
            self.label_counter_map[idx] = (label, label_counts[label])
            label_counts[label] += 1
        print("Label counter map built:")
        for label, count in label_counts.items():
            print(f"  Label {label}: {count} visual samples")

        if self.cache_label_counter_map:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            eff_nm = min(self.n_mfcc, self.audio_size) if self.audio_feature == "mfcc" else None
            payload = {
                "n_samples": n,
                "split": "train" if self.mnist.train else "test",
                "audio_feature": self.audio_feature,
                "audio_size": self.audio_size,
                "n_mfcc": eff_nm,
                "map": {
                    str(k): [int(v[0]), int(v[1])]
                    for k, v in self.label_counter_map.items()
                },
            }
            if self.audio_feature == "librosa_mel_notebook":
                payload["librosa_sr"] = self.librosa_sr
                payload["mel_resize_hw"] = list(self.mel_resize_hw)
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                print(f"Saved label counter map cache: {cache_path}")
            except OSError as e:
                print(f"Warning: could not write label counter cache ({e})")

    def __len__(self) -> int:
        return len(self.mnist)

    def _synthetic_audio(self, idx: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(idx)
        return torch.rand(self.audio_size, generator=g)

    def _librosa_mel_cache_file(self, audio_path: Path) -> Path:
        sig = (
            f"{audio_path.resolve()}|sr={self.librosa_sr}|"
            f"mel={self.mel_resize_hw[0]}x{self.mel_resize_hw[1]}|a={self.audio_size}"
        )
        h = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
        return self._librosa_mel_cache_root / f"{h}.pt"

    @staticmethod
    def _load_cached_tensor(path: Path) -> torch.Tensor:
        kw = {"map_location": "cpu"}
        try:
            obj: Any = torch.load(path, **kw, weights_only=True)
        except TypeError:
            obj = torch.load(path, **kw)
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict) and "vec" in obj:
            return obj["vec"]
        raise RuntimeError(f"unexpected librosa cache file: {path}")

    def _load_librosa_notebook_mel(self, audio_path: Path) -> torch.Tensor:
        """Kaggle notebook style: librosa mel power -> minmax -> resize -> flatten."""
        if self.cache_librosa_mel_to_disk:
            cfile = self._librosa_mel_cache_file(audio_path)
            if cfile.is_file():
                try:
                    vec = self._load_cached_tensor(cfile)
                    if vec.numel() == self.audio_size:
                        return vec.contiguous()
                except Exception:
                    pass

        import librosa

        y, _sr = librosa.load(str(audio_path), sr=self.librosa_sr, mono=True)
        power = librosa.feature.melspectrogram(y=y, sr=self.librosa_sr)
        mel = torch.from_numpy(power).float().unsqueeze(0).unsqueeze(0)
        mel = (mel - mel.amin()) / (mel.amax() - mel.amin() + 1e-8)
        mel = F.interpolate(
            mel,
            size=(self.mel_resize_hw[0], self.mel_resize_hw[1]),
            mode="bilinear",
            align_corners=False,
        )
        vec = mel.view(-1).contiguous()

        if self.cache_librosa_mel_to_disk:
            cfile = self._librosa_mel_cache_file(audio_path)
            try:
                cfile.parent.mkdir(parents=True, exist_ok=True)
                torch.save(vec.detach().cpu(), cfile)
            except OSError:
                pass

        return vec

    def _generate_audio_from_label(self, label: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(424242 + int(label))
        x = torch.rand(self.audio_size, generator=g)
        x = (x - x.min()) / (x.max() + 1e-8)
        return x

    def _spectrogram_to_vector(self, feat_tb: torch.Tensor) -> torch.Tensor:
        """feat_tb: (n_coeffs, n_frames) → (n_coeffs,) after norm + temporal pooling."""
        if feat_tb.dim() != 2:
            raise RuntimeError(f"expected 2D features (C, T), got {feat_tb.shape}")
        if self.audio_feature == "melspec":
            feat_tb = torch.log(feat_tb + 1e-8)
        if self.audio_norm == "cmvn_time":
            feat_tb = (feat_tb - feat_tb.mean(dim=1, keepdim=True)) / (
                feat_tb.std(dim=1, keepdim=True) + 1e-8
            )
        vec = feat_tb.mean(dim=-1)
        if self.audio_norm == "minmax_per_sample":
            vec = (vec - vec.min()) / (vec.max() - vec.min() + 1e-8)
        elif self.audio_norm == "none":
            pass
        return vec

    def _load_real_audio(self, label: int, audio_idx: int) -> torch.Tensor:
        audio_files = self.audio_files.get(label, [])
        if len(audio_files) == 0:
            return self._generate_audio_from_label(label)

        actual_idx = audio_idx % len(audio_files)
        audio_file = audio_files[actual_idx]

        try:
            if self.audio_feature == "librosa_mel_notebook":
                return self._load_librosa_notebook_mel(Path(audio_file))

            waveform, _sr = torchaudio.load(audio_file)
            if waveform.size(0) > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            if self.feature_extractor is not None:
                raw = self.feature_extractor(waveform)
                feat_tb = raw.squeeze(0)
                if feat_tb.dim() != 2:
                    feat_tb = feat_tb.view(feat_tb.shape[0], -1)
                features = self._spectrogram_to_vector(feat_tb)
            else:
                features = waveform.squeeze(0)
                if len(features) > self.audio_size:
                    ix = torch.linspace(0, len(features) - 1, self.audio_size).long()
                    features = features[ix]
                if self.audio_norm == "minmax_per_sample":
                    features = (features - features.min()) / (
                        features.max() - features.min() + 1e-8
                    )

            if features.size(0) < self.audio_size:
                features = F.pad(features, (0, self.audio_size - features.size(0)))
            elif features.size(0) > self.audio_size:
                features = features[: self.audio_size]

            return features
        except Exception as e:
            print(f"Warning: Failed to load audio {audio_file}: {e}")
            return self._generate_audio_from_label(label)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        image, label = self.mnist[idx]
        visual = image.view(-1)

        if self.visual_size != 784:
            side = int(np.sqrt(self.visual_size))
            visual = (
                F.interpolate(
                    image.unsqueeze(0),
                    size=(side, side),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(0)
                .view(-1)
            )

        visual = (visual - visual.min()) / (visual.max() - visual.min() + 1e-8)

        if self.use_real_audio and self.label_counter_map is not None:
            audio_label, audio_idx = self.label_counter_map[idx]
            assert audio_label == label, "Label mismatch"
            audio = self._load_real_audio(audio_label, audio_idx)
        else:
            audio = self._synthetic_audio(idx)

        return visual, audio, int(label)


class RandomMultimodalDataset(Dataset):
    """Random data for quick smoke tests."""

    def __init__(
        self,
        num_samples: int = 1000,
        visual_size: int = 784,
        audio_size: int = 128,
        num_classes: int = 10,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.visual_size = visual_size
        self.audio_size = audio_size
        self.num_classes = num_classes
        self.visual_data = torch.rand(num_samples, visual_size)
        self.audio_data = torch.rand(num_samples, audio_size)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.visual_data[idx], self.audio_data[idx], self.labels[idx].item()


def get_multimodal_dataloaders(
    dataset: str = "mnist",
    batch_size: int = 64,
    visual_size: int = 784,
    audio_size: int = 128,
    num_workers: int = 4,
    data_root: str = "./data",
    use_real_audio: bool = True,
    audio_root: str = "./data/audiomnist/extracted/AudioMNIST-master/data",
    audio_feature: str = "mfcc",
    n_mfcc: int = 40,
    audio_norm: str = "cmvn_time",
    cache_label_counter_map: bool = True,
    shuffle_train: bool = True,
    librosa_sr: int = 22050,
    mel_resize_hw: Tuple[int, int] = (64, 64),
    cache_librosa_mel_to_disk: bool = True,
    librosa_mel_cache_dir: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader]:
    if dataset == "mnist":
        train_dataset = MultimodalMNIST(
            root=data_root,
            train=True,
            visual_size=visual_size,
            audio_size=audio_size,
            download=True,
            use_real_audio=use_real_audio,
            audio_root=audio_root,
            audio_feature=audio_feature,
            n_mfcc=n_mfcc,
            audio_norm=audio_norm,
            cache_label_counter_map=cache_label_counter_map,
            librosa_sr=librosa_sr,
            mel_resize_hw=mel_resize_hw,
            cache_librosa_mel_to_disk=cache_librosa_mel_to_disk,
            librosa_mel_cache_dir=librosa_mel_cache_dir,
        )
        test_dataset = MultimodalMNIST(
            root=data_root,
            train=False,
            visual_size=visual_size,
            audio_size=audio_size,
            download=True,
            use_real_audio=use_real_audio,
            audio_root=audio_root,
            audio_feature=audio_feature,
            n_mfcc=n_mfcc,
            audio_norm=audio_norm,
            cache_label_counter_map=cache_label_counter_map,
            librosa_sr=librosa_sr,
            mel_resize_hw=mel_resize_hw,
            cache_librosa_mel_to_disk=cache_librosa_mel_to_disk,
            librosa_mel_cache_dir=librosa_mel_cache_dir,
        )
    elif dataset == "random":
        train_dataset = RandomMultimodalDataset(
            num_samples=10000,
            visual_size=visual_size,
            audio_size=audio_size,
            num_classes=10,
        )
        test_dataset = RandomMultimodalDataset(
            num_samples=2000,
            visual_size=visual_size,
            audio_size=audio_size,
            num_classes=10,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    loader_kw: Dict[str, Any] = {"pin_memory": True}
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        **loader_kw,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        **loader_kw,
    )
    return train_loader, test_loader


def collate_multimodal(batch):
    visual_batch = torch.stack([item[0] for item in batch])
    audio_batch = torch.stack([item[1] for item in batch])
    label_batch = torch.tensor([item[2] for item in batch])
    return visual_batch, audio_batch, label_batch
