"""
E0 294: Assignment 4 - Problem 1
KV Cache, Batch Size, and Arithmetic Intensity Calculations
"""

import math
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ─────────────────────────────────────────────
# Model / Hardware / Input Specifications
# (Default values for Llama3-8B)
# ─────────────────────────────────────────────
NUM_LAYERS        = 32       # number of transformer layers
NUM_Q_HEADS       = 32       # number of query heads
NUM_KV_HEADS      = 8        # number of key/value heads (GQA)
EMBED_DIM         = 4096     # embedding / hidden dimension (h1)
INNER_DIM         = 14336    # FFN inner dimension (h2)
VOCAB_SIZE        = 128256   # vocabulary size

GPU_MEMORY_GB     = 80       # total GPU HBM in GB
CONTEXT_LEN       = 4096     # context length (s)
WEIGHT_BYTES      = 2        # bytes per weight parameter (16-bit)
KV_BYTES          = 2        # bytes per KV-cache element (16-bit)

GB = 1024 ** 3               # bytes in 1 GiB


# ═══════════════════════════════════════════════════════════════════
# PART (a) – Parameter count, memory, KV cache, max batch size
# ═══════════════════════════════════════════════════════════════════

def compute_model_params(num_layers, num_q_heads, num_kv_heads,
                         embed_dim, inner_dim, vocab_size):
    """
    Count every parameter in a GQA decoder-only transformer (Llama style).

    Attention block (per layer):
      W_q : embed_dim × embed_dim                (Q heads × head_dim)
      W_k : embed_dim × (kv_head_dim × num_kv_heads)
      W_v : embed_dim × (kv_head_dim × num_kv_heads)
      W_o : embed_dim × embed_dim

    Feed-forward block (per layer, SwiGLU uses 3 weight matrices):
      W_gate : embed_dim × inner_dim
      W_up   : embed_dim × inner_dim
      W_down : inner_dim × embed_dim

    Layer norms (per layer): 2 × embed_dim (attention LN + FFN LN)
    Final layer norm       : embed_dim
    Token embedding        : vocab_size × embed_dim
    LM head                : embed_dim × vocab_size  (often tied, count once)
    """
    head_dim = embed_dim // num_q_heads            # dimension per query head

    # --- Attention weights ---
    W_q_params = embed_dim * embed_dim                         # Q projection
    W_k_params = embed_dim * (head_dim * num_kv_heads)         # K projection
    W_v_params = embed_dim * (head_dim * num_kv_heads)         # V projection
    W_o_params = embed_dim * embed_dim                         # output projection
    attn_params_per_layer = W_q_params + W_k_params + W_v_params + W_o_params

    # --- Feed-forward weights (SwiGLU: gate, up, down) ---
    ffn_params_per_layer = 2 * (embed_dim * inner_dim) + (inner_dim * embed_dim)

    # --- Layer-norm weights (no bias in Llama, just scale vector) ---
    ln_params_per_layer = 2 * embed_dim            # pre-attn LN + pre-FFN LN

    params_per_layer = attn_params_per_layer + ffn_params_per_layer + ln_params_per_layer

    total_params = (num_layers * params_per_layer
                    + embed_dim          # final layer norm
                    + vocab_size * embed_dim)  # embedding table (LM head tied)

    return total_params, attn_params_per_layer, ffn_params_per_layer


def compute_kv_cache_per_request(num_layers, num_kv_heads, embed_dim,
                                  num_q_heads, context_len, kv_bytes):
    """
    KV cache size for ONE request.

    For every layer we store K and V tensors:
      shape of K (or V): (context_len, num_kv_heads, head_dim)

    Total KV bytes per request =
        num_layers × 2 (K+V) × context_len × num_kv_heads × head_dim × kv_bytes
    """
    head_dim = embed_dim // num_q_heads
    kv_elements = (num_layers        # one entry per layer
                   * 2               # K and V
                   * context_len     # sequence positions
                   * num_kv_heads    # KV heads (GQA)
                   * head_dim)       # elements per head
    kv_bytes_total = kv_elements * kv_bytes
    return kv_bytes_total


def part_a(tp=1):
    """Compute and print the table for part (a); tp=1 means no tensor parallelism."""

    total_params, _, _ = compute_model_params(
        NUM_LAYERS, NUM_Q_HEADS, NUM_KV_HEADS,
        EMBED_DIM, INNER_DIM, VOCAB_SIZE)

    # Model memory: all weights stored at WEIGHT_BYTES precision
    model_memory_bytes = total_params * WEIGHT_BYTES
    model_memory_gb    = model_memory_bytes / GB

    # Per-request KV cache at full context length
    kv_per_req_bytes = compute_kv_cache_per_request(
        NUM_LAYERS, NUM_KV_HEADS, EMBED_DIM,
        NUM_Q_HEADS, CONTEXT_LEN, KV_BYTES)
    kv_per_req_gb = kv_per_req_bytes / GB

    # With tensor parallelism the model and KV cache are split across tp GPUs
    model_memory_per_gpu_gb = model_memory_gb / tp
    kv_per_req_per_gpu_gb   = kv_per_req_gb   / tp
    gpu_memory_gb           = GPU_MEMORY_GB    # each GPU has same total memory

    # Remaining memory after loading the model weights
    remaining_gb  = gpu_memory_gb - model_memory_per_gpu_gb
    max_batch_size = int(remaining_gb / kv_per_req_per_gpu_gb) if kv_per_req_per_gpu_gb > 0 else 0

    label = f"(TP={tp})" if tp > 1 else "(No TP)"
    print(f"\n{'='*55}")
    print(f"  Part {'(b)' if tp > 1 else '(a)'} Results {label}")
    print(f"{'='*55}")
    print(f"  {'Metric':<35} {'Value':>15}")
    print(f"  {'-'*50}")
    print(f"  {'Total model parameters':<35} {total_params:>15,}")
    print(f"  {'Total parameter memory (GB)':<35} {model_memory_gb:>15.4f}")
    if tp > 1:
        print(f"  {'Model memory per GPU (GB)':<35} {model_memory_per_gpu_gb:>15.4f}")
    print(f"  {'KV cache per request (GB)':<35} {kv_per_req_gb:>15.6f}")
    if tp > 1:
        print(f"  {'KV cache per request per GPU (GB)':<35} {kv_per_req_per_gpu_gb:>15.6f}")
    print(f"  {'GPU memory (GB)':<35} {gpu_memory_gb:>15}")
    print(f"  {'Remaining memory (GB)':<35} {remaining_gb:>15.4f}")
    print(f"  {'Max batch size possible':<35} {max_batch_size:>15}")

    # ----- KV cache derivation printout -----
    head_dim = EMBED_DIM // NUM_Q_HEADS
    print(f"\n  KV Cache derivation:")
    print(f"    head_dim = embed_dim / num_q_heads = {EMBED_DIM} / {NUM_Q_HEADS} = {head_dim}")
    print(f"    KV cache per request =")
    print(f"      num_layers × 2 × context_len × num_kv_heads × head_dim × kv_bytes")
    print(f"      = {NUM_LAYERS} × 2 × {CONTEXT_LEN} × {NUM_KV_HEADS} × {head_dim} × {KV_BYTES}")
    print(f"      = {kv_per_req_bytes:,} bytes  =  {kv_per_req_gb:.6f} GB")

    return max_batch_size


# ═══════════════════════════════════════════════════════════════════
# PART (c) – Arithmetic Intensity for Attention (Prefill & Decode)
# ═══════════════════════════════════════════════════════════════════

def arithmetic_intensity_prefill(N, d):
    """
    Standard (non-FlashAttention) attention – PREFILL phase.
    One head, batch size B=1.

    Matrices:  Q, K, V  ∈  R^{N×d}

    Step-by-step FLOPs:
      1. S = Q K^T          → N×N matrix;  FLOPs = 2 N² d
      2. P = softmax(S)     → element-wise; FLOPs ≈ 5 N²  (exp, sum, div per row)
                              (often simplified to negligible vs matmul)
      3. O = P V            → N×d matrix;  FLOPs = 2 N² d

    Total FLOPs ≈ 4 N² d   (dominating terms; softmax ~5N² ≪ 4N²d for large d)

    Step-by-step Memory accesses (HBM reads + writes):
      Load  Q, K            : 2 × N×d × 2 bytes  (fp16)
      Write S               : N×N × 2 bytes
      Read  S (for softmax) : N×N × 2 bytes
      Write P               : N×N × 2 bytes
      Read  P, V            : 2 × N×N × 2 bytes + N×d × 2 bytes
                              (P is N×N, V is N×d)
      Write O               : N×d × 2 bytes

    Summing (in bytes, fp16 = 2 bytes per element):
      = 2(Nd)(2) + 3(N²)(2) + 2(N²)(2) + Nd(2) + Nd(2)
      = 2·(4Nd) + 5·(2N²)
      = 8Nd + 10N²

    Arithmetic Intensity = FLOPs / Memory_bytes
                         = 4N²d / (10N² + 8Nd)
    """
    flops   = 4 * N**2 * d                          # dominant matmul FLOPs
    mem     = 2 * (10 * N**2 + 8 * N * d)           # × 2 bytes (fp16)
    return flops / mem


def arithmetic_intensity_decode(N, d, B=1):
    """
    Standard attention – DECODE phase.
    The new query is a single token (length 1), attending to a KV cache of N tokens.
    Batch size = B.

    For a single new query token q ∈ R^d, cached K, V ∈ R^{N×d}:

    Step-by-step FLOPs (per head, batch B):
      1. s = q K^T          → 1×N vector; FLOPs = 2 N d × B
      2. p = softmax(s)     → negligible
      3. o = p V            → 1×d vector; FLOPs = 2 N d × B

    Total FLOPs = 4 N d B

    Memory accesses (fp16):
      Load q       : d × 2 bytes  × B
      Load K, V    : 2 × N×d × 2 bytes  (shared across batch if contiguous)
      Write o      : d × 2 bytes  × B
      (intermediate s, p negligible vs cache bandwidth)

      ≈ 2·(Nd)(2) + 2·d·B·2
      = 4Nd + 4dB
      = 4d(N + B)

    Arithmetic Intensity = 4NdB / (4d(N + B))
                         = NB / (N + B)
    """
    flops = 4 * N * d * B
    mem   = 2 * (4 * N * d + 4 * d * B)  # × 2 bytes
    return flops / mem


def part_c():
    """Print the detailed arithmetic intensity formulae."""
    print("\n" + "="*55)
    print("  Part (c) – Arithmetic Intensity Formulae")
    print("="*55)

    print("""
  ── PREFILL (full sequence, B=1) ──────────────────────
  Matrices: Q, K, V ∈ R^{N×d}

  FLOPs:
    S = QK^T  →  2N²d  (matrix multiply)
    O = PV    →  2N²d  (matrix multiply)
    Total FLOPs ≈ 4N²d

  Memory (fp16, 2 bytes/element):
    Read  Q, K            : 2 × Nd × 2  =  4Nd
    Write S               : N² × 2      =  2N²
    Read  S (softmax in)  : N² × 2      =  2N²
    Write P (softmax out) : N² × 2      =  2N²
    Read  P, V            : N² × 2 + Nd × 2  =  2N² + 2Nd
    Write O               : Nd × 2      =  2Nd
    ─────────────────────────────────────────────────
    Total memory = 10N²×2 + 8Nd×2  =  20N² + 16Nd  bytes

  Arithmetic Intensity (prefill) = 4N²d / (20N² + 16Nd)
                                  = N²d  / (5N² + 4Nd)

  ── DECODE (single new token, KV cache size N, batch B) ─
  Matrices: q ∈ R^d, K, V ∈ R^{N×d}

  FLOPs:
    s = qK^T  →  2Nd per item  ×  B  =  2NdB
    o = pV    →  2Nd per item  ×  B  =  2NdB
    Total FLOPs = 4NdB

  Memory (fp16):
    Load K, V             : 2 × Nd × 2  =  4Nd
    Load/write q, o       : 2 × d × 2 × B  =  4dB
    ─────────────────────────────────────────────────
    Total memory = 4Nd + 4dB  =  4d(N+B)  bytes

  Arithmetic Intensity (decode) = 4NdB / (2 × 4d(N+B))
                                 = NdB   / (d(N+B)) × 1/2
                                 = NB / (2(N+B))
    """)


# ═══════════════════════════════════════════════════════════════════
# PART (d) – Numeric example + plots
# ═══════════════════════════════════════════════════════════════════

def part_d():
    N_fixed = 1024
    d_fixed = 128

    ai_prefill = arithmetic_intensity_prefill(N_fixed, d_fixed)
    ai_decode  = arithmetic_intensity_decode(N_fixed, d_fixed, B=1)

    print("\n" + "="*55)
    print("  Part (d) – Numeric Results  (N=1024, d=128)")
    print("="*55)
    print(f"  Arithmetic Intensity – Prefill : {ai_prefill:.4f} FLOPs/byte")
    print(f"  Arithmetic Intensity – Decode  : {ai_decode:.4f}  FLOPs/byte")

    # ── Plot 1: Prefill AI vs context length N (d=128, B=1) ──
    N_range = np.arange(64, 8193, 64)
    ai_prefill_vs_N = [arithmetic_intensity_prefill(n, d_fixed) for n in N_range]

    # ── Plot 2: Decode AI vs batch size B (N=1024, d=128) ──
    B_range = np.arange(1, 257)
    ai_decode_vs_B = [arithmetic_intensity_decode(N_fixed, d_fixed, b) for b in B_range]

    # H100 roofline reference lines
    COMPUTE_BOUND_THRESHOLD = 200  # approximate arithmetic intensity crossover (FLOPs/byte)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Arithmetic Intensity of Standard Attention", fontsize=14, fontweight='bold')

    # --- Left: Prefill ---
    ax = axes[0]
    ax.plot(N_range, ai_prefill_vs_N, color='steelblue', linewidth=2)
    ax.axhline(COMPUTE_BOUND_THRESHOLD, color='crimson', linestyle='--',
               linewidth=1.2, label=f'~Compute-bound threshold ({COMPUTE_BOUND_THRESHOLD} FLOPs/B)')
    ax.set_xlabel("Context Length N", fontsize=12)
    ax.set_ylabel("Arithmetic Intensity (FLOPs / byte)", fontsize=11)
    ax.set_title("Prefill: AI vs Context Length\n(d=128, B=1)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.annotate(f"N={N_fixed}: {ai_prefill:.2f}", xy=(N_fixed, ai_prefill),
                xytext=(N_fixed+300, ai_prefill+5),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=9)

    # --- Right: Decode ---
    ax = axes[1]
    ax.plot(B_range, ai_decode_vs_B, color='darkorange', linewidth=2)
    ax.axhline(COMPUTE_BOUND_THRESHOLD, color='crimson', linestyle='--',
               linewidth=1.2, label=f'~Compute-bound threshold ({COMPUTE_BOUND_THRESHOLD} FLOPs/B)')
    ax.set_xlabel("Batch Size B", fontsize=12)
    ax.set_ylabel("Arithmetic Intensity (FLOPs / byte)", fontsize=11)
    ax.set_title("Decode: AI vs Batch Size\n(N=1024, d=128)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("arithmetic_intensity.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Plot saved → arithmetic_intensity.png")

    print("""
  ── Observations ───────────────────────────────────────
  Prefill (left plot):
    • AI grows roughly linearly with N (≈ N·d / (5N + 4d) → d/5 as N→∞).
    • For large N the kernel becomes increasingly compute-bound because
      every KV element loaded from HBM is reused N times (O(N²) work vs O(N) loads).
    • At small N the workload is memory-bound (AI ≪ roofline threshold).

  Decode (right plot):
    • AI ≈ NB / (2(N+B)).  For small B (≪ N) this ≈ B/2, growing linearly.
    • Decode is severely memory-bound at batch size 1 – the GPU must reload
      the entire KV cache (O(N)) for only 2Nd useful FLOPs.
    • Increasing batch size amortises the KV cache read cost across B queries,
      raising AI and moving toward compute-bound territory.
    • The asymptote as B→∞ is N/2 ≈ 512 FLOPs/byte (still well below
      A100 ridge point for small N; larger N needed to fully saturate compute).
    """)


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "█"*55)
    print("  E0 294 Assignment 4 – Problem 1 Solutions")
    print("█"*55)

    # Part (a)
    part_a(tp=1)

    # Part (b) – example with TP=4 (and TP=8)
    for tp in [2, 4, 8]:
        part_a(tp=tp)

    # Part (c) – formula derivation
    part_c()

    # Part (d) – numerical result + plots
    part_d()
