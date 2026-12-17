# Chapter 8: Feed-Forward and Norms: Exercises

Read the chapter online: https://jackluu.io/book/section-2-attention/ch08-feedforward-and-norms/

## Try It

In `src/ch07_feedforward.py`, inflate the test vector a hundredfold by setting `x_single = torch.randn(config.n_embd) * 1000 + 500` and run the script again. LayerNorm immediately pulls the output back to `mean=0.0000` and `std=1.0039`, proving its scale invariance.

**In Business**
Interestingly, mechanistic interpretability research shows that a Transformer's factual associations and domain phrasing live largely inside its feed-forward weights (`131,712` parameters per block here, twice the parameter count of multi-head attention!). When an enterprise fine-tunes a model on internal terminology, those `C -> 4C -> C` tables store much of the domain knowledge.

**Watch Out**
Never drop the activation function between two `nn.Linear` layers thinking it saves compute. Without `nn.GELU()`, expanding from `128` to `512` and projecting back to `128` adds `131,712` parameters while delivering no more expressive power than a single `128 x 128` matrix (`16,512` parameters).

## Check Your Understanding

1. How does the job of the feed-forward network differ from the job of self-attention?
2. Why would removing `nn.GELU()` between the two linear layers make the `4x` expansion pointless?
3. What happens to a vector with mean `500` and standard deviation `1,000` when it passes through `LayerNorm`?

## Assignment

**Assignment 8: Dimmer or switch**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch07_feedforward.py` unchanged and copy the `Input`, `GELU`, and `ReLU` lines.
2. **Change one number.** Locate `sample = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])`, change `-3.0` to `-2.0`, and run the script again so the list now pairs `-2.0` against `+2.0`.
3. **Compare.** What does GELU output for `-2.0` versus `2.0`, and what does ReLU output for the same pair? Which function gave identical outputs for `-3.0` and `-2.0`?
4. **Explain it.** In two or three plain sentences for a manager, explain how GELU treats positive versus negative numbers of equal size and why calling GELU a dimmer and ReLU a switch captures the difference.

**Hand in:** both three-line comparisons, your answers to step 3, and your explanation.
