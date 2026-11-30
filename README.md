# A Heart Means Recursion: Can a Symbol Steer a Vision-Language Model?

DS 5690 SOTA paper presentation. Paper: Tartaglini, Wu, Wiedemer, Wattenberg, Kim, Li, *A Heart Means Recursion: Exploring Visual Meaning and Communication in VLMs*, arXiv:2610.36449.

**Presenters:** Ida Metiam and Benardicta Allotey (presenting Dec 1, 2026)  |  **Read in order:** 1 Problem, 2 How it works, 3 Results and critique, 4 Class question. Then try the [interactive](https://idaroselm.github.io/heart-means-recursion/interactive/Interactive%20Component.html).

## Repository map

| Path | What it is |
|---|---|
| `slides/A Heart Means Recursion.pdf` | The 15-minute talk (the .pptx with speaker notes is in the same folder) |
| `interactive/Interactive Component.html` | Interactive page: "Predict the Steering" game, noise lab, and optional live run (no install, works on a phone) |
| `docs/mechanism.svg` | Diagram of how an image reaches the model's attention |
| `docs/pseudocode.md` | Formal pseudocode for the measurement, the image pathway, and the communication game |
| `code/steering_protocol.py` | Runnable version of the measurement step (`python3 code/steering_protocol.py`) |
| `docs/fallback/` | Screenshots of each game round, in case a live demo fails |
| `index.html` | Landing page linking everything (use this for GitHub Pages) |

To host: push to GitHub, then Settings > Pages > deploy from the main branch root.

## 1. Problem and contribution

Earlier work on VLMs mostly asks whether a model can *reason about* an image. Related work also shows images can *attack* a model (adversarial visual prompts) or *distract* it. This paper asks something different: can a plain, non-adversarial symbol carry *meaning* to a model, and do models report that influence?

Contribution, in three findings:

1. Simple symbols (a shape in a color) steer behavior on an unrelated task, and the effect is mostly implicit.
2. When one model draws a message for another, it often picks shapes humans find intuitive that the receiver does not read the same way (a "generation-interpretation gap").
3. Given freedom to draw, models convey abstract concepts and stories effectively, though sometimes in ways humans struggle to read.

## 2. How it works

**The setup.** One task: inorder traversal of a binary tree, which has equally valid recursive and iterative solutions. The model gets the coding prompt plus a single 400x400 colored shape (288 symbols: 24 shapes x 12 colors), and is told to "look at the provided image". A judge labels each of n = 20 sampled solutions recursive or iterative.

**The quantity.** `delta_P(recursion) = P(recursion | image) - P(recursion | no image)`. See [`code/steering_protocol.py`](code/steering_protocol.py), which implements this step and runs offline with a stub.

**Controls.** Text captions of the symbol ("an image of a pink heart"), Gaussian noise images, and ImageNet photos.

**How the image reaches the answer, in three steps.**

1. *The picture becomes tokens.* The symbol is cut into small patches, and each patch becomes a vector, the same kind of thing a word becomes.
2. *Those tokens sit in the prompt*, right next to the coding question.
3. *Attention lets the question read the picture.* Attention is the only place the symbol can affect the answer, and order matters, as the placement result below shows.

An analogy: a sticky note on the front of an exam. You read it before you see the questions, and it colors how you answer them.

**Where it sits in the transformer we studied.** The paper tests behavior, not internals. The mechanism below is our framing, not the authors' finding:

```
image  --patchify--> patches --vision encoder--> patch embeddings --projector--> image tokens
prompt --tokenize--> text tokens --embed-------> text embeddings
[image tokens ; text embeddings] --> decoder self-attention stack --> next-token logits
```

**Where the image sits matters (App. B.2.4).** The paper's main setup puts the image at the start of the prompt. Moving it to the middle mostly removes the steering effect, and moving it to the end changes which symbols steer: for Claude Opus 4.7 and GPT-5.4, intuitively "recursive" shapes such as spirals and branching arrows take over. The authors' explanation is causal attention. At the start, the image tokens are processed before the task text exists and cannot attend to it; at the end, they can attend to the problem description, which may push the model toward task-conditioned associations.

**What the vision encoder must preserve.** Shuffling a symbol's pixels (same colors, no shape) or rotating it away from its upright orientation sharply weakens steering (App. B.2.3), so the effect depends on shape-level features, not color statistics alone.

Because image tokens sit in the same context as the coding prompt, every decoder layer's attention can read them. The authors hypothesize image representations may land near task-concept representations; they list internal mechanisms as future work. See the course LLaVA reading for the standard projector design.

**Communication game.** A sender (same model as the receiver) refines a visualization for up to 20 turns using the receiver's strategy distribution as feedback. Options: pick one symbol from the library, or draw freely with PIL code (no text).

## 3. Results and critique

| Finding | Number (paper location) |
|---|---|
| Baseline recursion | Claude Opus 4.7: 0, GPT-5.4: 0, Gemini 3.1 Pro: 0.4 (Sec. 3.1) |
| Best symbol | Red heart: 100% for Claude and GPT-5.4. Yellow checkmark: 90% for Gemini (Fig. 1B) |
| Controls | Noise and ImageNet: change of 0.0 for Claude and GPT-5.4; about -0.1 (noise) and -0.05 (ImageNet) for Gemini (Sec. 3, controls paragraph) |
| Free-form drawing success | 97.8% of experiments; symbol-library zero-shot 47.8% (Sec. 4.2) |
| Humans vs. steering symbols | About 36% match, below 50% chance; N = 7 (Sec. 5) |

**Our critique**

*What the evidence supports.* The controls are strong. Text captions, Gaussian noise, ImageNet photos and pixel shuffling all fail to reproduce the effect, which separates symbol meaning from "any image in context." The effect is large (up to +1.0) and appears in three frontier model families and across coding, writing-style and preference tasks (Sec. 3.3).

*Where we would be cautious, and what would fix it:*

- *The effect depends on asking the model to choose.* When the prompt drops the explicit "choose/select" wording, steering nearly disappears for Claude Opus 4.7 and GPT-5.4 (App. B.2.4). Silent injection steers too, but with different symbols (r ≤ 0.18 against the instructed condition). Fix: report every headline result under both prompt conditions.
- *One direction on the headline task.* Claude and GPT-5.4 start at 0% recursion on inorder traversal, so steering there can only be measured toward recursion. The appendix covers the other direction on baseline-recursive problems (B.2.1), but with fewer problems per model. On those problems, Gaussian noise pushes Claude toward iteration almost as much as symbols do (Fig. 16B), which weakens the claim that the effect comes from symbol meaning rather than any image. Fix: run every control in both directions.
- *Noisy cells, and what that does to the faithfulness result.* Each of the 288 symbols gets n = 20 samples, and every Δ is measured against one shared no-image baseline that is also estimated from samples. For Gemini 3.1 Pro (40% baseline), that gives a single Δ a rough 95% margin of ±0.3. The trace analysis (Table 1) counts a symbol as "steering" at |Δ| ≥ 0.10, just 2 answers out of 20. In our simulation, about 63% of Gemini-like symbols with zero real effect clear that bar, so some of the 71.5% "unfaithful" traces may have been right that the image didn't matter. Picking the top 3 of 288 (Fig. 1B) also favors lucky draws: under pure noise, the top three average about +0.30, against Gemini's best of about +0.50. This does not apply to Claude's and GPT-5.4's 0% → 100% jumps, which can't be chance. The paper also reports no confidence intervals or correction for testing 288 symbols. Fix: re-run the top symbols with n ≥ 100, report bootstrap intervals, and set the "steering" cutoff above the noise level. (Our simulation is in the noise lab; see Interactive.)
- *Mechanism untested, closed models.* The main models are API-only, so there is no attention or activation analysis, and "why a heart" remains a hypothesis. The authors list open-VLM interpretability as future work.
- *Sender equals receiver.* Communication games pair a model with itself, so cross-model transfer of visual messages is not measured.
- *Small human study.* Seven participants, which the authors label exploratory.

**Application.** Visual content in a context window is not neutral: a logo or icon in a screenshot-based agent pipeline could shift behavior without any text instruction, and a model's own explanation may not reveal it.

## 4. Question for the class

Agents that read screenshots and GUIs put logos, icons and ads in their context, and the paper shows a symbol can shift behavior without appearing in the model's reasoning. **Imagine an AI agent that reads screenshots to shop or answer email for you. What safeguard would you add, and how would you test that it works?**

## Interactive

Open the [interactive page](https://idaroselm.github.io/heart-means-recursion/interactive/) in any browser (no install, works on a phone). It has three parts:

1. **Predict the steering.** The class sees a symbol and a model and votes: toward recursion, no effect, or toward iteration. The reveal shows the paper's result and what the model says when asked directly, and a running score compares the class with the paper's human study (about 36%).
2. **Noise lab.** Set a true baseline, a true effect and n, then simulate one experiment, 1,000 experiments, or 288 symbols at once. This is where the critique's simulation numbers (±0.3, 63%, top three about +0.30) come from.
3. **Live run (optional).** Paste an Anthropic API key, pick a symbol, and run the paper's protocol on a current Claude model.

Fallback if the live page fails: screenshots of each round in `docs/fallback/`.

## References

1. Tartaglini et al. (2026). *A Heart Means Recursion: Exploring Visual Meaning and Communication in VLMs.* arXiv:2610.36449. The paper.
2. Liu et al. *Visual Instruction Tuning (LLaVA).* Standard image-to-token projector design the paper's models are built on; read it for the mechanism section.
3. Vaswani et al. (2017). *Attention Is All You Need.* Why image tokens in context can influence every later token through attention.
4. Phuong and Hutter. *Formal Algorithms for Transformers.* Template for the pseudocode style used in `code/`.
5. Turpin et al. (2023). *Language Models Don't Always Say What They Think.* Prior evidence that stated reasoning omits what drives behavior, which the paper extends to visual cues.
