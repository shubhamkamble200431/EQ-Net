import torch
import torch.nn.functional as F


def _standardize(x):
    x = x - x.mean(dim=-1, keepdim=True)
    return x / (x.std(dim=-1, keepdim=True) + 1e-8)


def _shape_spectrum(white, gain):
    spec = torch.fft.rfft(white, dim=-1)
    return torch.fft.irfft(spec * gain.to(white.device), n=white.shape[-1], dim=-1)


def make_noise(eeg, kind, sfreq, generator=None):
    B, C, T = eeg.shape
    device = eeg.device

    def rnd(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    freqs = torch.fft.rfftfreq(T, d=1.0 / sfreq)
    if kind == "gaussian":
        x = rnd(B, C, T)
    elif kind == "pink":
        gain = 1.0 / torch.sqrt(freqs.clamp(min=freqs[1] if T > 1 else 1.0))
        x = _shape_spectrum(rnd(B, C, T), gain)
    elif kind == "emg":
        nyquist = sfreq / 2.0
        gain = ((freqs >= 0.08 * nyquist) & (freqs <= 0.6 * nyquist)).float()
        if gain.sum() == 0:
            gain = (freqs >= 0.5 * nyquist).float()
        x = _standardize(_shape_spectrum(rnd(B, C, T), gain))
        k = max(2, int(0.01 * T))
        shared = F.interpolate(rnd(B, 1, k), size=T, mode="linear", align_corners=False)
        per_channel = F.interpolate(rnd(B, C, k), size=T, mode="linear", align_corners=False)
        envelope = F.softplus(2.0 * (0.7 ** 0.5 * shared + 0.3 ** 0.5 * per_channel))
        x = x * envelope
    else:
        raise ValueError(kind)
    x = _standardize(x)
    mean = eeg.mean(dim=(1, 2), keepdim=True)
    std = eeg.std(dim=(1, 2), keepdim=True)
    return x * std + mean


def apply_input(eeg, source, sfreq, lengths=None, generator=None):
    if source == "eeg":
        return eeg
    if eeg.ndim == 4:
        B, W, C, T = eeg.shape
        x = make_noise(eeg.reshape(B * W, C, T), source, sfreq, generator).view(B, W, C, T)
        if lengths is not None:
            valid = torch.arange(W, device=eeg.device)[None, :] < lengths.to(eeg.device)[:, None]
            x = x * valid[:, :, None, None]
        return x
    x = make_noise(eeg, source, sfreq, generator)
    if lengths is not None:
        valid = torch.arange(eeg.shape[-1], device=eeg.device)[None, :] < lengths.to(eeg.device)[:, None]
        x = x * valid[:, None, :]
    return x
