# Chapter 7: Multi-Head Attention: Exercises

Read the chapter online: https://jackluu.io/book/section-2-attention/ch07-multi-head-attention/

## Try It

Temporarily set `n_heads = 8` in `src/utils/config.py` and run `src/ch06_multihead_attention.py`. `head_size` automatically halves to `16` (`8 x 16 = 128`), keeping the total parameter count unchanged at `65,664` (`49,152` across the heads plus `16,512` in `self.proj`). Be sure to restore `n_heads = 4` afterward so saved checkpoints match!

## Check Your Understanding

1. Why does a single attention head struggle to track spelling, punctuation, and long-range topic links simultaneously?
2. If `n_embd = 256` and `n_heads = 8`, what is `head_size`, and what happens if someone sets `n_heads = 5`?
3. Why does splitting 128 channels across four heads of 32 keep the QKV parameter count identical to one head of 128?
4. Why do Transformers concatenate head outputs and apply a linear projection instead of simply averaging the four head vectors?

## Discussion Questions

1. In Figure 7.5, Head 2 distributed nearly flat weights (`0.04` to `0.11`) across `"JULIET: O Romeo"` while Head 0 committed sharply (`0.38`). Given that four heads of 32 cost the exact same `49,152` QKV parameters as one head of 128, is an almost flat head wasted budget, or what evidence across other prompts and layers would you check before pruning it?
2. Popular commentary often labels individual heads neatly as the "grammar head" or the "pronoun head." Based on what you observed in `ch07_heads_differ.py`, why is assigning human job titles to neural subcomponents from one prompt hazardous for an AI governance or auditing team?
3. Holding `n_embd = 128` constant, an engineer could configure 2 heads of width 64, 4 heads of width 32, or 32 heads of width 4. What representational trade-off arises if you slice each head's vector subspace down to only 4 numbers solely to maximize the count of parallel heads?

## Assignment

**Assignment 7: Same heads, new word**

**About 15 minutes. You change one word and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch07_heads_differ.py` unchanged and copy the final `Sharpest focus per head:` line.
2. **Change one word.** Locate `PROMPT = "JULIET: O Romeo"`, change `Romeo` to `love` (`PROMPT = "JULIET: O love"`), and run the script again.
3. **Compare.** Which character does each head focus on most strongly now? Which two heads keep the lowest peak weights across both runs, and which heads focus on the character immediately preceding the final letter in both prompts?
4. **Explain it.** In two or three plain sentences for a manager, explain how the four heads divide up context differently and why testing multiple prompts matters before interpreting any AI component.

**Hand in:** both `Sharpest focus per head` lines, your answers to step 3, and your explanation.
