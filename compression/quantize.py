"""Distance-based soft vector quantization (the differentiable relaxation used in training)."""
import torch


def soft_quantize(flat, codebook, temperature):
    """Soft assignment of latent vectors to codewords.

    Args:
        flat: [N, D] latent vectors z_i.
        codebook: [K, D] codewords e_k.
        temperature: positive scalar tau.

    Returns:
        soft_vectors: [N, D], z~_i = sum_k p_ik e_k.
        probabilities: [N, K], p_ik = softmax_k(-||z_i - e_k||^2 / tau).
    """
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    # ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z.e, computed with one matrix product
    # so that no [N, K, D] tensor is formed.
    distances = (flat.square().sum(-1, keepdim=True)
                 + codebook.square().sum(-1)
                 - 2.0 * flat @ codebook.T)
    # torch.softmax subtracts the row maximum internally, so large d/tau is safe.
    probabilities = torch.softmax(-distances / temperature, dim=-1)
    soft_vectors = probabilities @ codebook
    return soft_vectors, probabilities
