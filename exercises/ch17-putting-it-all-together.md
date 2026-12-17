# Chapter 17: Putting It All Together: Exercises

Read the chapter online: https://jackluu.io/book/section-5-generation/ch17-putting-it-all-together/

## Try It

`src/examples/ch17_deploy.py` loads `model_final.pt` (falling back automatically to `model.pt`) and feeds a modern chat-style prompt `"USER: What is the news?\n"` in four lines:

```python
model, cfg, _ = load_trained_gpt("model_final.pt", fallback="model.pt")
prompt = "USER: What is the news?\n"
print(f"--- Prompt: {repr(prompt)} ---")
print(generate(model, prompt, encode_fn, decode_fn, cfg, max_new_tokens=100, temperature=0.8, top_k=40))
```

```console
$ python src/examples/ch17_deploy.py
--- Prompt: 'USER: What is the news?\n' ---
USER: What is the news?

FROKENTER:
And with is there?

GLOUCEMIO:
All But, there come from the prainion; and every,
As do p
```

Look closely at that output: seeing `USER:` in all caps followed by a colon, our pretrained base model immediately recognizes the statistical pattern of a Shakespeare character cue and invents two brand-new Elizabethan speakers (`FROKENTER:` and `GLOUCEMIO:`) to carry on the scene! No single demonstration in AI makes the difference between **pretraining** and **instruction tuning** clearer.

## Check Your Understanding

1. Name the four dimensions of scale separating our 824,832-parameter model from a frontier commercial LLM.
2. Why did prompting our trained model with `"USER: What is the news?\n"` produce fake play dialogue instead of a news summary?
3. What distinct roles do **pretraining**, **instruction tuning**, and **RLHF** play in building a modern AI assistant?

## Assignment

**Assignment 17: Ask a new question**

**About 15 minutes. You change one word and write no new code.** Work in this chapter's Colab notebook or on your own laptop.

1. **Run it.** Run `src/examples/ch17_deploy.py` unchanged and copy the prompt and generated dialogue.
2. **Change one word.** Locate `prompt = "USER: What is the news?\n"`, replace `news` with any plain-letter English word (`time`, `plan`, `price`), and run the script again.
3. **Compare.** Does the model answer either question factually? What format does it write in instead, and what structural traits do both outputs share?
4. **Explain it.** In two or three plain sentences for a manager, explain why a pretrained base model continues prompts as play scripts instead of answering questions, and name the post-training stages commercial assistants undergo so they follow instructions.

**Hand in:** both prompts and replies, your answers to step 3, and your explanation.
