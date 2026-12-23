from safetensors import safe_open
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from zonos3 import audio, prompt, refcomp
from zonos3.tokenizer import SuperBPE
from zonos3.wave_encoder import load_wave_encoder


def attention(q, k, v, cu):
    # Same backends as codec_transformer. No import of Hopper codec kernels.
    assert len(cu) == 2
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return (
            F.scaled_dot_product_attention(*(t.transpose(0, 1)[None] for t in (q, k, v)))[0]
            .transpose(0, 1)
            .contiguous()
        )


def tensors(path, device, excluded=()):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith(excluded):
                yield k, f.get_tensor(k).to(device)


class Front:
    def __init__(self, path, cfg, device):
        self.device, self.cfg = device, cfg
        self.tokenizer = SuperBPE.load(path / "tokenizer.json")
        self.wave = load_wave_encoder(path / cfg.wave_encoder, device)
        self.weights = dict(tensors(path / "refcomp.safetensors", device, ("deq.",)))

    def encode(self, wave, sr, speakers=False):
        z = self.wave.encode(audio.resample(wave.to(self.device), sr, 44100))
        instr = prompt.asr_instructions(self.tokenizer, speaker_labels=speakers)
        ops, prog, _ = prompt.asr(
            self.tokenizer,
            z,
            instructions=instr,
            max_tokens=int(64 + 12 * len(wave) / sr),
            x_user=self.cfg.x_user,
        )
        rows = prompt.build_rows(ops)
        orig = refcomp.dense_varlen_attention
        try:
            refcomp.dense_varlen_attention = attention
            ref = refcomp.refcomp_rows(self.weights, [(z, self.cfg.x_user)], self.cfg, self.device)
        finally:
            refcomp.dense_varlen_attention = orig
        return rows, prog, ref
