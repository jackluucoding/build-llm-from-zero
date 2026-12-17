# Chapter 6: Self-Attention (Single Head): Exercises

Read the chapter online: https://jackluu.io/book/section-2-attention/ch06-self-attention/

## Try It

In `src/ch05_self_attention.py`, replace `scale = HEAD_SIZE ** -0.5` with `scale = 1.0` and run the script again. Without scaling, raw dot products grow wide enough to push softmax toward spiky extremes: token 4 jumps from `0.214` to `0.383` while tokens 2 and 3 collapse to `0.016` and `0.015`, starving gradients during early training.

```console
$ python src/ch05_self_attention.py
...
  token 0: 0.257  #######
  token 1: 0.293  ########
  token 2: 0.016
  token 3: 0.015
  token 4: 0.383  ###########
  token 5: 0.036  #
...
```

**Watch Out**
On a 3D tensor `[B, T, head_size]`, writing `k.T` reverses *all three* axes to `[head_size, T, B]`, colliding batch size `2` against `head_size` `32`. Always write `k.transpose(-2, -1)` so batch axis `B` stays untouched while only the last two matrix axes swap.

```console
$ python src/ch05_self_attention.py
...
RuntimeError: The size of tensor a (2) must match the size of tensor b (32) at non-singleton dimension 0
```

## Check Your Understanding

1. In the QKV system, why does a single token need both a Query vector and a Key vector?
2. What happens mathematically to softmax weights if you omit dividing scores by $\sqrt{\text}$?
3. Why must masked future positions be filled with `-inf` before softmax instead of `0`?
4. Why does a causal language model collapse at generation time if trained without a causal mask?

## Assignment

**Assignment 6: New numbers, same mask**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Execute `src/ch05_self_attention.py` unchanged and copy the ten weights printed for token 5.
2. **Change one number.** Find `torch.manual_seed(42)` near the bottom of `src/ch05_self_attention.py`, replace `42` with any other whole number, and run the script again.
3. **Compare.** Which six weights shifted, which four weights stayed identical, and what do the six active weights sum to now?
4. **Explain it.** In two or three sentences for a manager, explain why changing the random seed alters tokens 0 through 5 while tokens 6 through 9 remain locked at `0.000`.

**Hand in:** both sets of ten weights, your answers to step 3, and your explanation.
