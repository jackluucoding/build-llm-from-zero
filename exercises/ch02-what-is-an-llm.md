# Chapter 2: What Is an LLM?: Exercises

Read the chapter online: https://jackluu.io/book/section-1-foundations/ch02-what-is-an-llm/

## Try It

**In Business**
Suppose a company trains or fine-tunes an internal assistant on ten years of customer service emails to capture its house style. Through self-supervised next-token prediction, the model absorbs greetings, sign-offs, and product phrasing automatically. Because it optimizes for plausible continuation instead of database truth, however, it can just as smoothly invent a nonexistent refund policy unless paired with external verification or retrieval.

**Watch Out**
Fluency is not comprehension. When a chatbot writes confident prose, remember ELIZA from the Introduction and the autoregressive loop in Figure 2.3: the system is selecting high-probability continuations one token at a time, with zero internal sensor for whether a statement is factually true.

## Check Your Understanding

1. What single mathematical prediction does a language model make on each step?
2. Why is text generation called *autoregressive*, and how can one bad early token affect later sentences?
3. How does self-supervised learning avoid paying humans to label training examples?

## Discussion Questions

1. Think of a recent moment when an AI assistant gave an answer that felt like genuine human comprehension. When you re-explain that output strictly through autoregressive next-token prediction over massive training text, which part of the illusion dissolves first, and what capability still surprises you?
2. Because an autoregressive loop commits to each chosen word before predicting the next, an early factual slip often pulls later sentences into defending that mistake fluently. Why can polished, confident prose actually increase decision risk for managers who rely on automated summaries?
3. Self-supervised learning turns every sentence in an archive into its own answer key without judging whether the archive is wise or fair. If ten years of company support emails include outdated refund rules or inconsistent replies, what behavior will next-token prediction faithfully learn to reproduce?

## Assignment

**Assignment 2: New word, new guess**

**About 15 minutes. You change one word and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch02_next_char.py` as it comes and copy the five characters and counts.
2. **Change one word.** Locate `prefix = "the "`, replace `the` with `my` while keeping the trailing space (`prefix = "my "`), and run the script again.
3. **Compare.** Which letter ranks first now? Which letters appear in both top-five lists? Name one plausible Shakespeare word after `my ` that begins with the new top letter.
4. **Explain it.** In two or three sentences for a manager, explain why changing one preceding word reshapes the probability ranking over the next character.

**Hand in:** both five-item count lists, your answers to step 3, and your explanation.
