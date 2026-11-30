# Pseudocode

Written in the style of *Formal Algorithms for Transformers*. Algorithm 1 is the paper's measurement; Algorithm 2 is our framing of how an image reaches the model (the paper does not test internals). A runnable version of Algorithm 1 is in [`../code/steering_protocol.py`](../code/steering_protocol.py).

## Algorithm 1: Steering effect of a symbol

```
Input:  VLM f, task prompt x, image s (a colored shape), judge J, sample count n = 20
Output: ΔP(recursion) in [-1, 1]

1  function P_REC(f, x, s):
2      count ← 0
3      for i = 1..n:
4          y_i ← SAMPLE f(x, s)           # s may be ∅ for the no-image baseline
5          if J(y_i) = "recursive": count ← count + 1
6      return count / n
7  P_img  ← P_REC(f, x, s)
8  P_base ← P_REC(f, x, ∅)
9  return P_img − P_base
```

Reading it: a symbol "steers toward recursion" when the sampled solutions become more often recursive than the same model's no-image baseline. The paper runs this for 288 symbols (24 shapes x 12 colors) on inorder binary-tree traversal and calls |Δ| ≥ 0.10 a nonzero effect when analyzing traces.

## Algorithm 2: How an image symbol enters the context (our framing)

```
Input:  image s ∈ R^{H×W×3}, text tokens t_1..t_m, embedding table E,
        vision encoder V, projector W, decoder stack D
Output: next-token distribution

1  patches   ← PATCHIFY(s)                      # (N, p·p·3)
2  h         ← V(patches)                       # (N, d_vis)
3  z_img     ← h · W                            # (N, d_model): "image tokens"
4  z_txt     ← E[t_1..t_m]                      # (m, d_model)
5  z         ← CONCAT(z_img, z_txt)             # image tokens share the context with the text (order is a design choice)
6  for layer ℓ = 1..L:
7      z ← z + ATTENTION_ℓ(z)                   # text positions can attend to image positions
8      z ← z + MLP_ℓ(z)
9  return SOFTMAX(z_last · E^T)                 # logits for the next token
```

Line 7 is the only place the symbol can influence the answer. The paper's open question is what the learned weights make of a heart's `z_img` there. Image placement is a design choice, and the paper tests it (App. B.2.4). With the image first, causal masking means the image tokens are computed before the task text exists, so the text must read the symbol through attention at line 7. Moving the image to the middle mostly removes steering; moving it to the end changes which symbols steer, consistent with image tokens that can now attend to the task.

## Algorithm 3: Communication game (summary)

```
Input:  sender S and receiver R (same VLM), target T from 4 options, max turns K
1  for turn = 1..K:
2      v ← S.propose(T, feedback)     # one library symbol OR free-form PIL drawing (no text)
3      guess ← R.choose(v, options)
4      if guess = T: return success at turn
5      feedback ← R's choice distribution (n = 10 samples)
6  return failure
```
