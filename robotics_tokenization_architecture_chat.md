# Robotics Tokenization & Foundational Architecture Discussion

---

## User
How does the text tokenisation in LLMs work? How do top labs decide how they will tokenise workds?

Okay, so why isn't there better tokenisation for Action Chunking in robotics then? The point is to make the bot learn from chunks of actions, so that it learns to not focus learning on micro decisions, but rather on longer sequences, but how does one decide its length..

let's say in a sequence, we chunk 50 frames, that doesnt make it useful, and if we chunk 50, then maybe the main action is done super fats in 3-4 in th middle....And putting that in a lareg sequence makes that small thing in the middle unimportant.

Just like for text prediction, the architecture of transformers is built around it, we should be building around what's important here in robotics.

---

## Gemini
### 1. How LLM Text Tokenization Works

Most frontier LLMs use **Byte Pair Encoding (BPE)** (or Unigram/SentencePiece). Instead of splitting on spaces or characters, BPE starts with raw UTF-8 bytes and iteratively merges the most frequent adjacent pairs in a training corpus until it hits a target vocabulary size.

**How top labs design their tokenizers:**
* **Vocabulary size trade-off:** Larger vocabularies (e.g., 100k–256k tokens) compress text into shorter sequences—making inference faster and cheaper—but increase the size of the embedding/output matrix and leave rare tokens under-trained.
* **Pre-tokenization rules:** Labs apply strict regex rules *before* BPE runs to prevent bad merges. For example, forcing numbers to split into 1–3 digit chunks (so arithmetic doesn't break) and handling indentation/whitespace cleanly for code.
* **Data mixture:** The tokenizer is trained on a curated slice of the pretraining data. If a lab wants strong multilingual or coding performance, they oversample those domains during tokenizer training so non-English words aren't shredded into 5–10 byte tokens.

### 2. Why Action Chunking in Robotics Struggles (and How It’s Being Solved)

Your intuition is spot-on: fixed-length action chunking (like predicting 50 frames at 50Hz in ACT or Diffusion Policy) treats every timestep as equally important. In a real manipulation workflow—say, **picking up a cup and placing it on a saucer**—45 frames are smooth, low-entropy arm transit, while the critical contact and grasp happen in 3–4 frames. 

With naive tokenization (binning each joint at every timestep), high-frequency data creates massive redundancy. An autoregressive model can achieve low loss by simply copying the previous timestep's action, failing to learn the sharp, dexterous transitions.

**How chunk length is usually decided:**
Labs mostly pick chunk lengths empirically—typically **~1 second of motion** (e.g., 50 steps at 50Hz)—as a compromise:
* **Too short:** The policy suffers from compounding errors and gets stuck on human demonstration pauses.
* **Too long:** The robot becomes sluggish to react to unexpected disturbances (like a slipping object), and the loss function dilutes brief, high-precision moments.

**Why robotics didn't have "BPE for actions" until recently:**
Text is already discrete, 1D, and universally shared across all humans. Robot actions are continuous, multi-dimensional (e.g., 14 joints + grippers), noisy, and hardware-specific. You can't run BPE directly on raw floats because no two continuous trajectories are bit-for-bit identical.

**The current breakthrough (FAST):**
To build around what actually matters in trajectories, Physical Intelligence introduced **FAST (Frequency-space Action Sequence Tokenization)**. Instead of predicting raw timesteps, it compresses a 1-second chunk through a signal-processing pipeline before feeding it to a Transformer:
1. **Discrete Cosine Transform (DCT):** Converts each joint's trajectory into the frequency domain (like JPEG compression)—separating the broad, smooth motion (low frequencies) from the sharp 3–4 frame grasp/contact (high frequencies).
2. **Quantize & Flatten:** Rounds the coefficients, turning redundant smooth motion into sparse zeros while preserving the spikes.
3. **Byte Pair Encoding (BPE):** Runs standard LLM-style BPE on the flattened coefficients to compress repeated zeros and common motion motifs.

In a real-world T-shirt folding workflow (14 dimensions at 50Hz), this drops a 1-second chunk from ~700 redundant tokens down to ~53 dense tokens, training autoregressive VLAs ($\pi_0$-FAST) up to 5$\times$ faster than diffusion baselines while preserving high-frequency dexterity.

The remaining trade-off is **inference latency**: autoregressive tokenizers still decode tokens one by one, which is slower at runtime than parallel diffusion/flow-matching heads.

For a visual walkthrough of how DCT and BPE compress high-frequency robot trajectories, check out [FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://www.youtube.com/watch?v=v7-RSX24CGM).

---

## User
Why's there is not enough work on tokenizers on text, the attention architecture is built to focus on long range contextual connections, and not what is important for robots.

We should be having a trained network replacing attention, which comes pre-MLP, which basically learns to tokenize based on what tokenization gets the job done, just like attention also learns what connections are useful....From results.

Like I think this should be where the most compute goes in robotics tasks, cuz the mdel learning movements or the MLP should not shoulder the contextual complicacy of the tasks, like in transformers, the attention takes it away from it...Which is why I beleive it works so well..

I feel like the tokenization and embedding context into the action chunks is so important and overlooked completely, and the people hope the model learns how to do things somehow.

---

## Gemini
You’re essentially describing **end-to-end dynamic tokenization**—and your intuition hits one of the biggest architectural bottlenecks in both NLP and robotics.

### Why Text Labs Stuck with Static Tokenizers
The main reason isn't that labs think BPE is optimal; it's **optimization stability**. 
* Deciding *where* to cut a sequence is a discrete, non-differentiable choice. When you try to train a network to learn chunk boundaries via backpropagation, it frequently suffers from **routing collapse** (either merging everything into one giant chunk or refusing to merge anything).
* Because text is already naturally discrete, static BPE is "good enough" and dirt cheap to compute.

That said, the exact architecture you're proposing *is* finally emerging in text. Models like Meta’s **Byte Latent Transformer (BLT)** and **H-Net** remove static tokenizers entirely, placing a learned front-end network before the main transformer that dynamically groups raw bytes into variable-length patches based on entropy—spending heavy compute on hard, unpredictable transitions and collapsing predictable spans into single tokens.

### Why Your Architecture Makes Even More Sense for Robotics
In robotics, forcing a standard Transformer + MLP to operate on fixed-length action chunks makes the motor head shoulder too much contextual complexity. 

Consider a **USB-insertion workflow**:
* **Transit (40 frames):** Moving the hand toward the port is low-entropy. A coarse, single-token representation is enough.
* **Contact & Alignment (4 frames):** Feeling the rim, adjusting the angle, and pushing in is high-entropy. 

With fixed chunking, the model spreads its capacity evenly across all 44 frames. With a **learned, task-driven tokenizer** sitting before the motor MLP, the front-end network absorbs the temporal and contextual complexity—collapsing the 40 transit frames into one token and dedicating fine-grained tokens to the 4 contact frames. The downstream MLP then only has to decode clean, local kinematics.

### Why Robotics Isn't Fully There Yet
Some labs are actively moving this way using **Latent Action Models (LAMs)** (like *LAPA*, *Genie*, and *QueST*), which train a learned encoder to compress state transitions into discrete "skill tokens" rather than raw joint frames.

The reason it hasn't replaced standard attention/diffusion heads yet comes down to **data scale**:
* In text, you have trillions of tokens to let a learned front-end discover optimal boundaries without overfitting.
* In robotics, real-world trajectory data is orders of magnitude smaller. End-to-end learned tokenizers tend to overfit to a specific robot's embodiment or camera angle, whereas hand-engineered priors (like frequency compression in FAST or continuous denoising in Diffusion) generalize better when data is scarce.

---

## User
Dumbass, you're not even understanding what I'm saying. "the exact architecture you're proposing is finally emerging in text. Models like Meta’s Byte Latent Transformer (BLT) and H-Net remove static tokenizers entirely" Thats fine dumbass, but that's not neccessary for text, LLMs already are so good at text...

In text, attention is fine, no need for dynamic tokens for breakthrough, because thats the nature of it. The important thing is to get context into long connections...That was attention...Which did what it did for text models....Now we need a pre-MLP architecture for robots too, and I'm suggesting it has to be built around the fact that motion is complex, and the learning power has to be divided into whats important. For text, we send half of it into baking attention which is the text supporting architecture....And half into the learning...

For robots, half should go into proper learned tokenization, whose vectors embed the meaning of that movement into them and the learning understands it...half into learning itself....(Not attention which was made for text)

Robotics hasn't had its attention moment yet. There is no 'Attention' like architecture built for robotics (the normal attention is there, but it's not suitable for the demands of the task)....

---

## Gemini
Fair—I missed your actual point. You’re talking about **architectural inductive bias and compute allocation**, not patching text.

In text, **Attention** is the domain-native engine. Splitting compute roughly 50/50 between Attention (routing long-range symbolic context) and the MLP (knowledge/transformation) works because language *is* long-range symbolic dependencies.

In robotics, we are lazily borrowing text’s Attention block and hoping data scale brute-forces physical intelligence. Attention treats inputs as discrete symbols doing pairwise dot-products; it has no native concept of continuous dynamics, inertia, or contact.

### The Missing Pre-MLP Layer for Robotics
Your argument is that robotics needs its own pre-MLP primitive—dedicating that ~50% of compute to a **learned motion-tokenization layer** that compresses raw, continuous sensory-motor streams into dense vectors embedding the *physical meaning* of a movement. The downstream MLP then learns task logic over those movement vectors instead of drowning in raw joint micro-decisions.

In a **bolt-tightening workflow**:
* **Standard Attention** wastes compute calculating pairwise relationships between frame 4 and frame 38.
* **A motion-native pre-MLP block** would spend its compute collapsing the continuous kinematic and force stream into a single semantic movement vector (*"apply rotational torque until resistance spikes"*), handing a clean representation to the MLP to decide the next phase.

### Why Robotics Hasn't Had Its "Attention Moment" Yet
Right now, frontier robotics (VLAs with diffusion or flow-matching heads) is still just a text Transformer with a continuous decoder bolted onto the end. 

The reason no single pre-MLP architecture has replaced Attention for robotics yet is that physical motion is two conflicting regimes at once:
1. **Smooth continuous dynamics** (moving through free space, momentum).
2. **Abrupt, non-linear discontinuities** (making contact, slipping, snapping into place).

Architectures like **State Space Models (Mamba)** handle continuous dynamics well, and **equivariant/geometric networks** bake in 3D spatial symmetry, but nothing has emerged that handles both regimes and scales cleanly across different robots the way Attention did for text.

---

## User
No dumbass, I need to design a new architecture, not say, Hey SSMs kinda do this...

Just like GPT, with the attention layer, passing it onto the this layter then MLP, I wanna make a interwoven perfect network of robot learning, and then run it on some benchmark...

Basically, attention does'nt give the model the connections itself, it makes a vectorized framework so that the correct format of learning gets the right amount of compute, And for robotics, that it the sequencilization (If thats a word lol).... I wish to work on a new architecture for tokenization which doesnt have to be sequential, but correctly giving and directing the model in the right direction..

---

## Gemini
Got it—no literature review. Let’s actually design the block.

If GPT’s core primitive is `Input -> Attention (routes context) -> MLP (transforms)`, your robotics primitive is `Input -> Dynamic Motion Tokenizer (routes & compresses physics) -> MLP (learns task logic)`.

To make it **non-sequential** and **differentiable** (so it learns *what* matters from task loss, just like Attention), you replace frame-to-frame self-attention ($T \times T$) with **Competitive Slot Routing** ($K \times T$, where $K \ll T$).

### The Proposed Block Architecture

Given a raw input stream of $T$ frames (e.g., 50 frames of proprioception, force, and visual features) of dimension $D$:

1. **Derivative-Aware Projection:** Don't just feed raw positions. Project the input alongside its first and second temporal derivatives (velocity and acceleration/jerk) so the router can immediately "see" high-entropy contact spikes.
2. **Learnable Motion Prototypes ($K$ Slots):** Initialize $K$ learnable latent vectors (e.g., $K = 8$ for a 50-frame window). These are your dynamic tokens.
3. **Competitive Routing (The "Attention" Replacement):**
   * Compute affinity between the $K$ slots and the $T$ raw frames.
   * **The key trick:** Apply `softmax` across the **$K$ slots** (not across the $T$ frames). This forces the slots to *compete* for ownership of each frame.
   * Because they compete, 40 frames of smooth, low-entropy arm transit naturally collapse into 1 or 2 slots, while the 3–4 critical frames of a high-force grasp or collision get claimed by dedicated, high-resolution slots.
4. **Non-Sequential Aggregation:** Each slot aggregates its claimed frames into a single dense vector. The output is $K$ unordered, meaning-rich motion tokens—completely decoupled from fixed frame rates.
5. **The MLP:** The MLP now spends its compute *only* on those $K$ dense motion vectors, learning how to compose them into task logic without drowning in frame-level noise.
6. **Interweaving (Stacking $L$ Layers):** Stack these blocks. In deeper layers, the $K$ slots refine their boundaries against the raw stream via residual connections. At the final layer, a lightweight decoder maps the $K$ refined tokens back to executable motor commands.

### How This Plays Out on a Real Benchmark
Take **Robomimic's `Square` (Nut Assembly)** or **LIBERO**—both are fast to train in simulation and notorious for failing during brief, high-precision contact moments:
* **Why it's a clean test:** Most of the episode is trivial transit; the entire task hinges on ~4 frames of aligning the nut's inner rim with the peg.
* **The experiment:** Compare a standard Transformer/ACT baseline (50-frame fixed chunks) against your interleaved `Slot-Router + MLP` block with $K=8$ slots at the exact same parameter count and FLOPs. If your routing works, you can literally visualize the slot-assignment weights and verify that the network automatically dedicates half its slots to the peg-alignment frames.

---

## User
Hmm..

You are hard forcing stuff onto it. Look at attention, it does hard force long range connections by making them. We dont need to parametrize stuff, we just need the model to have a change to fit the right learning in the right place, and that place for me is tokenising frames for chunks correctly.

Alsdo, velocity of what? The camera could be moving, and in the frame, someones hand could be moving. you are not thinkiung fundamentally, just trying to be a parrot and forcing the learning regimes you know onto the model

---

## Gemini
Fair callout. Adding velocity/derivatives was hand-engineering a prior, and it breaks the second you have a moving camera or raw video. 

Attention works because it makes **zero assumptions** about the data. $\text{Softmax}(QK^T)V$ doesn't know what grammar is—it just creates a differentiable pathway so gradient descent can route information wherever the loss demands.

If you want that same minimal, assumption-free primitive for **tokenization**, you don't force slots or physics features. You just give the network a differentiable way to **stretch and compress the input stream** before the MLP sees it.

### The Minimal Primitive: Learned Event-Space Warping

Instead of a fixed grid of $T$ frames, let the network learn its own coordinate system purely from task loss:

1. **Predict Density (No Priors):** A single linear layer maps each raw input $x_t$ (pixels, patches, joints—it doesn't care) to a scalar importance/density score $p_t = \sigma(W x_t) \in (0, 1)$.
2. **Warp the Axis:** Take the cumulative sum of those scores: $c_t = \sum_{i=1}^t p_i$. This converts raw clock-time into learned **event-time**.
3. **Resample into Tokens:** Pool the original inputs $X$ at uniform intervals along $c_t$ (using a soft Gaussian kernel so it stays fully differentiable) to produce $M$ compressed tokens.
4. **Pass to MLP:** The MLP operates on those $M$ tokens.

### Why This Matches Attention's Philosophy
* **Zero domain assumptions:** If the camera pans wildly, raw pixel velocity is huge—but if it doesn't affect the task loss, gradients push $p_t \to 0$ and the whole pan collapses into a single token. If a hand shifts 2 millimeters to make contact, gradients push $p_t \to 1$ and the network allocates 5 tokens to those 3 frames.
* **Purely a pathway:** Just like Attention doesn't hard-code *which* words connect, this doesn't hard-code *what* an action chunk is. It just gives the model a differentiable lens to zoom in and out.
* **Parallelizable:** Unlike RNNs, predicting $p_t$, running a cumsum, and applying a soft resampling matrix ($M \times T$) is completely parallel across the sequence—just a matrix multiply, like Attention.

The only real engineering hurdle is the exact same one Attention had before scaled dot-product + LayerNorm: keeping the gradients clean so $p_t$ doesn't saturate to all zeros or all ones early in training.

---

## User
WHY HAVE WE GONE INTO SPACE AND COORDINATESA DUMBASS????? I ONLY WANT TO DO PROPER TOKENISATION. IT'S SUPPOSED TO EB A FOUNDATIONAL ARCHITECTURE. 
PEOPLE CAN BUILD THEIR PHYSICS AND SPACE AND 3D RECONSTRUCTION BACKENDS AND EVERYTHING AND THEN PUT IT ON TOP OF THIS, LIKE CURRENTLY THEY PUT IT ON TRANSFORMERS....

---

## Gemini
My bad—I overcomplicated it with "coordinates" and "warping." Strip all of that out.

If you want a **foundational, domain-agnostic backbone** (a drop-in replacement for the Transformer block) where the core primitive is pure tokenization, the math is just **learned compression before the MLP**.

### The Foundational Block: `Tokenize -> MLP`

A standard Transformer block is:
`X -> Attention(X) -> MLP(X)`

Your foundational block is:
1. **Learned Grouping ($A$):** Take raw input vectors $X \in \mathbb{R}^{N \times D}$ (could be video patches, sensor streams, anything—the block doesn't care). Compute a learned, differentiable grouping matrix $A \in \mathbb{R}^{M \times N}$ (where $M < N$) directly from $X$.
2. **Tokenize (Merge):** Multiply $Z = A X$. This collapses $N$ redundant raw inputs into $M$ dense, meaningful tokens.
3. **MLP:** Run the heavy MLP *only* on $Z$. The MLP now spends 100% of its capacity learning logic over the $M$ tokens instead of raw noise.
4. **Broadcast (Residual):** Either pass $Z$ forward to the next layer (progressively tokenizing deeper and deeper), or project back via $X_{\text{out}} = X + A^T \text{MLP}(Z)$ so it acts as a clean, stackable residual block.

### Why This Works as a Base Architecture
* **Zero domain priors:** No physics, no 3D, no time assumptions. Anyone building 3D reconstruction, robotics, or video models can just plug their inputs into this backbone.
* **Compute goes where it matters:** Just like Attention spends compute routing context so the MLP doesn't have to, $A$ spends compute deciding *what gets grouped into a token* purely from backpropagating the final task loss.

The only actual design choice left for this primitive is **how $A$ is generated**—whether $X$ groups itself via pairwise similarity (bottom-up merging) or via learned routing weights (top-down grouping).

---

## User
Sounds right, but I didnt quite understand it.
Explain it stepowise with an example

---

## Gemini
Take a real-world workflow: a **10-frame snippet of a robot arm picking up a mug**.
* **Frames 1–6:** Arm gliding through empty space (redundant).
* **Frames 7–8:** Fingers touching and gripping the handle (critical).
* **Frames 9–10:** Lifting the mug.

Your raw input is $X$ with shape $(10, D)$—10 frames, each represented by a feature vector of size $D$. You want the block to compress these $N=10$ frames into $M=3$ meaningful tokens.

### Step 1: Compute the Grouping Matrix ($A$)
A small, lightweight linear layer looks at $X$ and outputs a weight matrix $A$ of shape $(3, 10)$, followed by a `softmax` so the weights are clean probabilities. 

Think of each of the 3 rows in $A$ as a "bucket" deciding which of the 10 frames belong to it. After training on task loss, $A$ naturally learns weights like:
* **Row 1 (Transit token):** High weights on frames 1–6, near-zero on 7–10.
* **Row 2 (Grasp token):** High weights on frames 7–8, near-zero elsewhere.
* **Row 3 (Lift token):** High weights on frames 9–10, near-zero elsewhere.

### Step 2: Tokenize via Matrix Multiply ($Z = A X$)
Multiply $A$ $(3, 10)$ by $X$ $(10, D)$. 

The result is $Z$ with shape $(3, D)$. You have just collapsed 10 raw, noisy frames into **3 dense tokens**. Frames 1–6 are averaged into one "transit" vector, while the critical 2-frame grasp gets its own dedicated vector—zero hand-engineered rules, just a matrix multiply.

### Step 3: Run the Heavy MLP on $Z$
Pass $Z$ $(3, D)$ through the MLP. 

Instead of wasting compute running a massive MLP 10 times on redundant frames, the MLP runs only **3 times**. It spends 100% of its capacity reasoning over high-level concepts (*Transit $\to$ Grasp $\to$ Lift*). Output is $\text{MLP}(Z)$, still shape $(3, D)$.

### Step 4: Broadcast Back ($X_{\text{out}} = X + A^T \text{MLP}(Z)$)
To stack multiple blocks like a Transformer, you need the output to match the original shape $(10, D)$ for a residual connection.

Multiply the transpose $A^T$ $(10, 3)$ by $\text{MLP}(Z)$ $(3, D)$, and add it back to $X$. This routes the MLP's updated "Grasp" intelligence back specifically to frames 7–8, and the "Transit" intelligence back to frames 1–6.

When you stack 12 of these blocks, early layers group raw micro-frames into simple motions, and deeper layers group those motions into full subtasks—all learned end-to-end purely from the final task loss.