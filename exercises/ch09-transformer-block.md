# Chapter 9: The Transformer Block: Exercises

Read the chapter online: https://jackluu.io/book/section-3-the-transformer/ch09-transformer-block/

## Try It

In `src/ch08_transformer_block.py`, replace `config.n_layers` in the stacking demo with `12` (the depth of GPT-2 Small) and re-run. Total stack parameters triple cleanly to `2,374,656` (`12 x 197,888`), while the output shape remains `torch.Size([2, 10, 128])` without touching a single downstream line.

**In Business**
Modular architecture explains why AI vendors ship model families in Small, Medium, and Large tiers (such as 8B, 70B, and 405B parameters). Because every Transformer block shares one shape-preserving interface, scaling capacity up or down for latency and budget constraints means varying `n_layers` and `n_embd` without redesigning the software stack.

## Check Your Understanding

1. How does adding `x + self.attn(self.ln1(x))` solve the vanishing gradient problem compared with overwriting `x = self.attn(self.ln1(x))`?
2. What does *pre-norm* mean, and why is keeping LayerNorm off the main residual highway helpful?
3. Why do two-thirds of a Transformer block's parameters (`131,712` of `197,888`) live in the feed-forward layer instead of attention?

## Discussion Questions

1. In Assignment 9, `After residual norm` stayed much closer to `Original token norm` than to `Attention output norm` because each block nudges the residual stream incrementally (`x = x + sublayer(x)`). What does that gradual refinement suggest about proposals to speed up inference on a 32-layer model by dropping or skipping middle blocks after training?
2. Given a fixed budget of roughly `800,000` weights, an architect could build a deep, narrow stack (16 blocks of width 64) or a shallow, wide stack (1 block of width 256). For tasks requiring multi-step compositional reasoning versus broad pattern lookup, which geometry would you expect to win, and how would you design a fair experiment to test your hypothesis?
3. Pre-norm residual highways allow gradients to flow cleanly across dozens of stacked blocks. Does smooth training guarantee that every extra block pays for its latency and cloud cost, or what validation criteria should guide an engineering team deciding how deep to make a deployed model?

## Assignment

**Assignment 9: New numbers, same highway**

**About 15 minutes. You change one number and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/ch08_transformer_block.py` unchanged and copy four lines: `Original token norm`, `Attention output norm`, `After residual norm`, and `Total params`. (A vector's norm measures its overall geometric length.)
2. **Change one number.** Find `torch.manual_seed(42)`, change `42` to any other whole number, and run the script again.
3. **Compare.** Which three lines changed, and which line stayed fixed? In your new run, is `After residual norm` closer in size to `Original token norm` or to `Attention output norm`?
4. **Explain it.** In two or three plain sentences for a manager, explain what the three norm measurements reveal about how a residual highway preserves the incoming signal while layering on refinements.

**Hand in:** both four-line outputs, your answers to step 3, and your explanation.
