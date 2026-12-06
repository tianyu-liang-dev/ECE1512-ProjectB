"""Soft quantization, bitstream round trips and JPEG rate accounting."""
import io

import numpy as np
import torch
from PIL import Image

from arithmetic import decode, encode
from checks import check_pipeline, check_soft_quantize
from codec import compress, decompress, payload_size
from jpeg_baseline import encode as jpeg_encode, scan_header_end
from model import CompressionModel
from quantize import soft_quantize


def test_official_soft_quantize_checks():
    check_soft_quantize(soft_quantize)
    check_pipeline(soft_quantize)


def test_soft_quantize_temperature_limits():
    torch.manual_seed(0)
    flat, codebook = torch.randn(50, 4), torch.randn(8, 4)
    hard = ((flat[:, None] - codebook[None]) ** 2).sum(-1).argmin(1)
    q, p = soft_quantize(flat, codebook, 1e-4)
    assert torch.equal(p.argmax(1), hard)
    torch.testing.assert_close(q, codebook[hard], atol=1e-4, rtol=0)


def test_arithmetic_round_trip_all_modes():
    rng = np.random.default_rng(0)
    k = 16
    ids = rng.integers(0, k, (9, 13))
    prior = np.full(k, 1 / k)
    counts = rng.integers(1, 50, (k + 1, k))
    for axis in ('left', 'up'):
        for start in (None, counts):
            stream = encode(ids, k, prior, axis, start)
            assert np.array_equal(decode(stream, 9, 13, k, prior, axis, start), ids)


def test_codec_with_context_tables_round_trip():
    torch.manual_seed(3)
    model = CompressionModel(soft_quantize, width=8, latent_dim=4, levels=2, codebook_size=16).eval()
    k = 16
    model.register_buffer('coder_left', torch.randint(1, 20, (k + 1, k), dtype=torch.int32))
    model.register_buffer('coder_up', torch.randint(1, 20, (k + 1, k), dtype=torch.int32))
    x = torch.rand(1, 3, 37, 29)
    with torch.no_grad():
        stream = compress(model, x)
        assert stream[:4] == b'ECV2'
        assert torch.equal(decompress(model, stream), model(x)['reconstruction'])
    assert payload_size(stream) < len(stream)


def test_jpeg_header_accounting():
    array = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    recon, file_bytes, header_bytes, payload_bytes = jpeg_encode(array, 10, 'baseline')
    assert header_bytes == 623  # libjpeg, 4:4:4, standard tables
    assert file_bytes == header_bytes + payload_bytes + 2
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format='JPEG', quality=10, subsampling=0, optimize=False)
    assert buf.getvalue()[:header_bytes][-14:-12] == b'\xff\xda'  # SOS marker starts the last header segment
    assert scan_header_end(buf.getvalue()) == header_bytes


def _grads(model, x, lam=1.0):
    model.train()
    model.zero_grad()
    out = model(x, temperature=0.5)
    (lam * out['estimated_bpp']).backward()
    return {n: (p.grad.abs().sum().item() if p.grad is not None else 0.0) for n, p in model.named_parameters()}


def test_rate_gradient_reaches_encoder_only_with_relaxation():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32)
    relaxed = CompressionModel(soft_quantize, width=8, latent_dim=4, levels=2, codebook_size=16,
                               straight_through=True)
    hard_rate = CompressionModel(soft_quantize, width=8, latent_dim=4, levels=2, codebook_size=16,
                                 straight_through=True, rate_relaxation=False)
    hard_rate.load_state_dict(relaxed.state_dict())
    g1, g2 = _grads(relaxed, x), _grads(hard_rate, x)
    enc = [n for n in g1 if n.startswith('encoder.')]
    assert sum(g1[n] for n in enc) > 0 and g1['codebook'] > 0 and g1['prior_logits'] > 0
    # without the relaxation the rate is a function of the hard indices only:
    # the prior learns, the encoder and codebook get no rate gradient
    assert sum(g2[n] for n in enc) == 0 and g2['codebook'] == 0 and g2['prior_logits'] > 0


def test_straight_through_forward_is_hard_and_gradient_flows():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32)
    model = CompressionModel(soft_quantize, width=8, latent_dim=4, levels=2, codebook_size=16,
                             straight_through=True)
    model.train()
    out = model(x, temperature=0.5)
    model.eval()
    with torch.no_grad():
        hard = model(x)['reconstruction']
    assert torch.allclose(out['reconstruction'], hard, atol=1e-6)  # decoder input is the hard codeword
    model.train()
    out['reconstruction'].square().mean().backward()
    assert sum(p.grad.abs().sum().item() for n, p in model.named_parameters() if n.startswith('encoder.')) > 0
