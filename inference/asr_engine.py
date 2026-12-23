"""Single-stream, greedy ASR on native quantized ZONOS3 weights."""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from zonos3 import program, prompt
from zonos3 import reference as ref
from zonos3.config import ModelConfig

from inference.frontend import Front, tensors
from inference.recovery import cycle
from inference.repetition import pick

BF = torch.bfloat16


def attend(x, w, c, positions, rope, cache, i):
    n = len(x)
    q, k, v, g = F.linear(x, w["attn_in"]).split([4096, 512, 512, 32], -1)
    q = F.rms_norm(q.view(n, 32, 128), (128,), eps=1e-6) * w["temp_abs"].to(BF)[None, :, None]
    k = F.rms_norm(k.view(n, 4, 128), (128,), eps=1e-6)
    cs = rope[positions].unsqueeze(1)
    q, k = (ref.apply_rope(t, cs[..., 0], cs[..., 1]) for t in (q, k))
    v = v.view(n, 4, 128)
    if i in cache:
        assert n == 1
        k, v = (torch.cat([a, b]) for a, b in zip(cache[i], (k, v)))
    cache[i] = (k, v)
    z = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        k.repeat_interleave(8, 1).transpose(0, 1)[None],
        v.repeat_interleave(8, 1).transpose(0, 1)[None],
        is_causal=n > 1,
    )[0].transpose(0, 1)
    return F.linear((z * g.sigmoid().unsqueeze(-1)).flatten(1), w["wo"])


def route(raw, x, bias, mask=None):
    logits = raw[:, 640:].float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-5)
    ranks = logits - bias.float()
    if mask is not None:
        ranks = ranks.masked_fill(~mask, -torch.inf)
    ids = ranks.topk(8, dim=1).indices
    return logits.gather(1, ids).softmax(1), ids, logits


class ASR:
    def __init__(self, path=Path("weights"), precision="nvfp4", oracle=False, device="cuda:0"):
        self.device = device
        config_path = Path(__file__).resolve().parents[1] / "configs/config.json"
        self.cfg = c = ModelConfig.from_params(json.loads(config_path.read_text())["model"])
        self.front = Front(path, c, device)
        self.weights = w = dict(
            tensors(path / "lm_dense.safetensors", device, () if oracle else ("head.audio",))
        )
        if device == "mps":
            from inference.metal import Metal

            self.expert = Metal(
                path / f"lm_experts_{precision}.safetensors", resident=(path / "selection.json").is_file()
            )
            self.layers = []
            for i in range(c.n_layers):
                l = {k.split(".", 1)[1]: v for k, v in w.items() if k.startswith(f"l{i}.")}
                for k in ("attn_norm", "ffn_norm"):
                    l[k] = l[k].to(BF)
                self.layers.append(l)
        else:
            from inference.routed import expert_outputs

            self.expert = lambda i, w, x, ids: expert_outputs(w, x, ids)
            w.update(tensors(path / f"lm_experts_{precision}.safetensors", device))
            self.layers = [ref._layer_weights(w.__getitem__, w, c, i, device, BF) for i in range(c.n_layers)]
        self.query = w["queries"].to(BF)
        self.rope = ref.rope_table(128, c.max_seqlen, c.rope_theta, device=device)
        self.mask = program.text_mask("TRANSCRIPT").to(device)
        self.keep = self.record = None
        self.precision = precision
        self.block_loops = False

    def moe(self, x, w, i, tags):
        raw = F.linear(x, w["ffn_in"])
        a, ids, logits = route(raw, x, w["router_bias"], None if self.keep is None else self.keep[i - 1])
        y = self.expert(i, w, raw[:, :640], ids)
        if self.record is not None:
            self.record(i, tags, ids, a, y, logits)
        return F.linear((a[..., None] * y.float()).sum(1).to(BF), w["latent_up"])

    def forward(self, tokens, start, cache, ctx=None, refs=None):
        c, w = self.cfg, self.weights
        pos = torch.arange(start, start + len(tokens), device=self.device)
        h = w["emb.audio0"][tokens[:, 0]] + w["emb.audio1"][tokens[:, 1]] + w["emb.text"][tokens[:, 10]]
        tags = None
        if ctx is not None:
            h[ctx.row : ctx.row + ctx.rows] = refs
            tags = (ctx.row, ctx.row + ctx.rows)
        x = ref._rms(h, c.norm_eps)
        bank = x.new_empty((0, *x.shape))

        def mix(z, j):
            return ref.attnres_mix(bank, z, self.query[j], c.norm_eps)

        for i, l in enumerate(self.layers):
            u = ref._rms(mix(x, 2 * i), c.norm_eps, l["attn_norm"])
            if c.is_gdn(i):
                a, s, t = ref.gdn_layer(u, l, c, *cache.get(i, ()))
                cache[i] = (s, t)
            else:
                a = attend(u, l, c, pos, self.rope, cache, i)
            if c.starts_block(i):
                bank = torch.cat([bank, x[None]])
                h = a
            else:
                h = x + a
            u = ref._rms(mix(h, 2 * i + 1), c.norm_eps, l["ffn_norm"])
            x = h + (self.moe(u, l, i, tags) if i else ref.dense_ffn(u, l["ffn_in"], l["ffn_out"]))
        out = ref._rms(mix(x, 96), c.norm_eps, w["out_norm"].to(BF))
        return 15 * torch.tanh(F.linear(out[-1:], w["head.text"]).float() / 15)

    @torch.inference_mode()
    def transcribe(self, wave, sr, speakers=False, check=False, replay=None):
        if replay is not None and (check or self.block_loops):
            raise ValueError("Recovery must run independently from oracle checks and the pilot decoder")
        start = time.monotonic()
        rows, prog, refs = self.front.encode(wave, sr, speakers)
        cache = {}
        logits = self.forward(rows.tokens.to(self.device), 0, cache, rows.ctx[0], refs)
        n = len(rows.tokens)
        report = {}
        captured = []
        parts = []
        ids = []
        while not prog.done:
            if check:
                captured.append(logits)
            scores = logits.masked_fill(~self.mask, -torch.inf)
            token = int(scores.argmax())
            if self.block_loops:
                if check:
                    raise ValueError("Oracle parity requires unconstrained decoding")
                chosen = pick(scores, ids, token)
                if chosen != token:
                    report.setdefault("interventions", []).append([len(ids), token, chosen])
                token = chosen
            if replay is not None:
                token = replay.choose(scores, ids, token)
            ids.append(token)
            if replay is not None and (loop := cycle(ids)) is not None:
                report.update(stop="repeat", cycle=loop)
                break
            if len(ids) == 1:
                report.update(
                    ttft=time.monotonic() - start,
                    prefill_peak=torch.cuda.max_memory_allocated() if self.device != "mps" else None,
                )
            for ev in prog.on_text(token):
                if isinstance(ev, program.TextDelta):
                    parts.append(ev.text)
                if isinstance(ev, program.Finished):
                    report["stop"] = ev.reason
            if not prog.done:
                logits = self.forward(prog.pending.popleft()[None].to(self.device), n, cache)
                n += 1
        elapsed = time.monotonic() - start
        if check:
            full = prompt.Rows(
                torch.cat([rows.tokens] + [program.text_row(t)[None] for t in ids[:-1]]), rows.ctx
            )
            original = ref.forward(self.weights, self.cfg, full, self.device, BF, ref_rows=refs)[1][
                -len(ids) :
            ]
            diff = (original - torch.cat(captured)).abs()
            predicted = original.masked_fill(~self.mask, -torch.inf).argmax(-1).tolist()
            report["oracle"] = {
                "max_abs": diff.max().item(),
                "mean_abs": diff.mean().item(),
                "top1": predicted[0],
                "ids": predicted,
                "all_match": predicted == ids,
            }
        return dict(text="".join(parts).strip(), ids=ids, seconds=elapsed, **report)
