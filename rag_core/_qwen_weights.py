"""Data-only import for ONE Qwen2.5-0.5B-Instruct GGUF v3 checkpoint.

The digest identifies the supported layout, not the file's publisher. No
checkpoint code, chat template, Python pickle, or external runtime is loaded.
"""
import hashlib
import io
import struct

import numpy as np

SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
SIZE = 491400032
# GGML type -> (values, bytes) per block
BLOCKS = {0: (1, 4), 6: (32, 22), 8: (32, 34), 12: (256, 144), 14: (256, 210)}


def _decode(b, kind):
    """Expand a batch of GGML blocks, preserving row-major element order."""
    if kind == 0:
        return b.view("<f4").copy()
    if kind == 14:  # Q6_K: two halves, four 32-value groups per half
        low = b[:, :128].reshape(-1, 2, 64)
        high = b[:, 128:192].reshape(-1, 2, 1, 32)
        lo = np.concatenate((low & 15, low >> 4), axis=2).reshape(-1, 2, 4, 32)
        hi = (high >> np.array([0, 2, 4, 6], dtype=np.uint8)[:, None]) & 3
        q = (lo | (hi << 4)).reshape(-1, 16, 16).astype(np.int8) - 32
        scales = b[:, 192:208].view(np.int8) * b[:, 208:].view("<f2").astype("f4")
        return q * scales[:, :, None]
    d = b[:, :2].view("<f2").astype("f4")
    if kind == 8:  # Q8_0
        return d * b[:, 2:].view(np.int8)
    if kind == 6:  # Q5_0: high bits are a little-endian bit field
        high = np.unpackbits(b[:, 2:6], axis=1, bitorder="little")
        low = np.concatenate((b[:, 6:] & 15, b[:, 6:] >> 4), axis=1)
        return d * ((low | (high << 4)).astype(np.int8) - 16)
    # Q4_K: eight 6-bit scale/minimum pairs packed into twelve bytes
    a, c, tail = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    scale = np.concatenate((a & 63, (tail & 15) | ((a >> 6) << 4)), axis=1)
    bias = np.concatenate((c & 63, (tail >> 4) | ((c >> 6) << 4)), axis=1)
    packed = b[:, 16:].reshape(-1, 4, 32)
    q = np.stack((packed & 15, packed >> 4), axis=2).reshape(-1, 8, 32)
    minimum = b[:, 2:4].view("<f2").astype("f4")
    return (d * scale)[:, :, None] * q - (minimum * bias)[:, :, None]


def _header(data):
    f = io.BytesIO(data)

    def number(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return f.read(number("Q")).decode()

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            element = number("I")
            return [value(element) for _ in range(number("Q"))]
        return number({4: "I", 5: "i", 6: "f", 7: "?"}[t])

    f.seek(8)  # magic and version already bound by the full-file digest
    count, fields = number("Q"), number("Q")
    meta = {string(): value(number("I")) for _ in range(fields)}
    tensors = {}
    for _ in range(count):
        name = string()
        shape = tuple(number("Q") for _ in range(number("I")))[::-1]
        tensors[name] = (shape, number("I"), number("Q"))
    return meta, tensors, (f.tell() + 31) & ~31


def _name(key):
    if not key.startswith("blk."):
        return {"token_embd.weight": "model.embed_tokens.weight",
                "output_norm.weight": "model.norm.weight",
                "output.weight": "lm_head.weight"}[key]
    _, layer, part, suffix = key.split(".")
    part = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
            "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
            "ffn_down": "mlp.down_proj", "ffn_gate": "mlp.gate_proj",
            "ffn_up": "mlp.up_proj"}[part]
    return f"model.layers.{layer}.{part}.{suffix}"


def load(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Expected the supported local Qwen GGUF")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unsupported checkpoint")
    meta, tensors, base = _header(data)
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer

    tokens = meta["tokenizer.ggml.tokens"]
    tokenizer = Qwen2Tokenizer(
        vocab={word: i for i, word in enumerate(tokens)},
        merges=[tuple(pair.split(" ")) for pair in meta["tokenizer.ggml.merges"]],
        eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    config = Qwen2Config(
        vocab_size=len(tokens), hidden_size=896, intermediate_size=4864,
        num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        eos_token_id=151645, bos_token_id=151643, pad_token_id=151643)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = Qwen2ForCausalLM(config).eval()
        params = dict(model.named_parameters())
        for name, (shape, kind, offset) in tensors.items():
            target = params.pop(_name(name))
            if tuple(target.shape) != shape:
                raise ValueError("Incompatible Qwen layer shape")
            width, size = BLOCKS[kind]
            count = target.numel() // width
            blocks = np.frombuffer(data, "u1", count * size, base + offset).reshape(count, size)
            flat = target.view(-1)
            # Bound scratch memory even for the large vocabulary projection.
            for i in range(0, count, 32768):
                batch = _decode(blocks[i:i + 32768], kind).reshape(-1)
                flat[i * width:i * width + batch.size].copy_(torch.from_numpy(batch))
        if params:
            raise ValueError("Incomplete Qwen checkpoint")
    return model, tokenizer
