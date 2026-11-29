# LLM tasks

Use this when the task gives a pretrained language model (Qwen, Llama, Pythia, GPT-2...) and asks to answer with it, score with it, or adapt it.
Training a classifier on text: `nlp.md`. Search and matching with embeddings: `similarity.md`. Choosing among partial answers step by step: `beamsearch.md`.
 
Names used in every block:
- `MODEL_PATH`: the folder given by the task (no downloads at the contest)
- `tok`, `model`, `DEVICE`
- `ids` `(B, L)`: token numbers; `logits` `(B, L, V)`: a score for every word of the vocabulary after every position


## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. LOAD | model and tokenizer from the folder | `tok`, `model` |
| 2. PROMPT | the input becomes the text the model expects | `texts` |
| 3. RUN | either read the model's scores, or let it write | scores `(B,)`, or `answers` |
| 4. CHECK | answers parsed and validated; bad ones retried | final answers |
| 5. ADAPT (optional) | change the weights: fine tune, LoRA, preferences, forgetting | a new model folder |

## STEP 1: load

```python
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEVICE == 'cpu' else torch.float3

tok = AutoTokenizer(MODEL_PATH)
if tok.pad_token is None:
  tok.pad_token = tok.eos_token
tok.padding_side = 'left'

model = AutoModelForCausalLM(MODEL_PATH, dtype=DTYPE).to(DEVICE).eval()
print(model.config.model_type, sum(p.numel() for p in model.parameters()) / 1e6)
print(tok.chat_template)
```

**Padding.** A batch needs prompts of equal length, so short ones are filled with a pad token, and `attention_mask` (0 = filler) tells the model to ignore it.

    right:  Is  a   cat an  animal?        left:  Is  a   cat an  animal?
            Is  it? PAD PAD PAD                   PAD PAD PAD Is  it?

Scoring reads `logits[:, -1]` and `generate` writes after the last position, so the last position must be the real end of every prompt: `padding_side = 'left'`. Training pads on the right; the pad positions get label -100 and are ignored.

**The lines above.**
- `AutoModelForCausalLM`: a next-token model, with the architecture read from `config.json`.
- `.to(DEVICE)`: moves the weights to the GPU; inputs must follow with `.to(DEVICE)`.
- `.eval()`: turns off dropout, so the same input always gives the same output.
- `model_type`: architecture name (`llama`, `qwen2`, `gpt_neox`); LoRA layer names depend on it.
- parameter count: needed for the memory estimate.
- `chat_template is not None`: True = chat model, build prompts with 2.A; False = base model, plain text ending where the answer starts.
- Older transformers versions call `dtype` `torch_dtype`.

## STEP 2: PROMPT

### 2.1: chat models

```python
def chat_text(user_msg, system_msg=None):
  messages = []
  if system_msg is not None:
    messages.append({'role': 'system', 'content': system_msg})
  messages.append({'role': 'user', 'content': user_msg})
  return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print(chat_text('Is a cat an animal? Answer yes or no.'))     # always print one: check the format
```

add_generation_prompt=True adds the "assistant:" marker, so the model's next word is the answer. Base models (no chat template): plain text that ends right where the answer starts, e.g. 'Question: ...\nAnswer:'.

Base model (Pythia, GPT-2): only continues text, so the prompt must end where the answer starts (`'Question: ...\nAnswer:'`). Usual for tasks that score how likely a text is.
Chat model (name has Instruct / Chat / -it, `tok.chat_template is not None`): answers questions, but only with its own role markers, which `apply_chat_template` writes. Usual for asking, following instructions, tools.
Never mix them: a chat model without its template, or a base model with one, answers much worse.

### 2.2: few shot prompting

```python
def fewshot(examples, query):
  parts = []
  for x, a in examples:
    aux = 'Input: ' + x + '\nAnswer: ' + a 
    parts.append(aux)
  aux = 'Input: ' + x + '\nAnswer: '
  parts.append(aux)
  msg = '\n\n'.join(parts)
  return msg
```

3 to 5 examples, covering every answer class. Pick examples similar to the query (similarity.md) when there are many.

### 2.3: 

## STEP 3: RUN

### 3.1: raspuns de 1 cuvant (yes/no, A/B/C/D, a digit)

Compare the scores of the allowed first tokens at the last position.
Left padding matters here: with right padding, position -1 is padding for the shorter prompts. Print tok.convert_ids_to_tokens(option_ids[0]) once: two options must not share a first token.

```python
def first_token(word):
  return tok.encode(word, add_special_tokens=False)[0]

options = ['yes', 'no']
optionids = []
for w in options:
  optionids.append([first_token(w), first_token(' '+w), first_token(w.capitallize())]) # mai multe varainet de speling

def choose(texts, bs=16):
  preds = []
  for s in range(0, len(texts), bs):
    enc = tok(texts[s:s+bs], return_tensors='pt', padding=True).to(DEVICE)
    with torch.no_grad():
      last = model(**enc).logits[:, -1, :].float()
    scores = np.zeros((last.shape[0], len(options)))
    for i in range(len(options)):
      scores.append[:, i] = last[:, optionsids[i]].max(dim=1).values
    best = scores.argmax(dim=1)
    for i in range(len(best)):
      preds.append(options[best[i]])
    return preds
```

How the scores are read:
- `logits` `(B, L, V)`: for every prompt (B), at every position (L), one score per vocabulary token (V). The scores at position t guess the token at position t + 1.
- `logits[i, -1]` `(V,)`: prompt i, last position = the guess for the first token of the answer. `last[t]` = how much the model wants token t to come next.
- Raw scores, not probabilities: higher = more likely, comparing is enough. `torch.softmax(last, dim=0)` gives probabilities.
- Only the first token of each option is compared, so `first_token` keeps `[0]`. `add_special_tokens=False` stops the tokenizer from adding a start marker, which would otherwise be `[0]`.
- `'yes'`, `' yes'` and `'Yes'` are different tokens; the best of the three is the option's score.
Left padding matters here: with right padding, position -1 is padding for the shorter prompts.
Print `tok.convert_ids_to_tokens(option_ids[0])` once: two options must not share a first token.

### 3.2: how likely is a text (log probability)

Sum of log probabilities of every token given the ones before it. Higher = more natural for the model.

```python
def textlogprob(text):
  ids = tok(text, return_tensors='pt')['input_ids'].to(DEVICE) # (1, L) => L = ids.shape[1]
  with torch.no_grad():
    logits = model(ids).logits[0].float()
  logp = torch.log_softmax(logits, dim=-1)
  total = 0.0
  for t in range(1, ids.shape[1]):
    total += logp[t-1, ids[0, t]].item()
  return tital, ids.shape[1]-1
```

* tok(text, return_tensors='pt') gives a dict: 'input_ids' (token numbers) and 'attention_mask' (1 = real token). ['input_ids'] keeps only the numbers; 'pt' makes a PyTorch tensor with a batch dimension, so ids is (1, L): 1 text, L tokens.
  
* model(ids).logits is (1, L, V); [0] takes the only text, giving (L, V). Row t-1 has the scores for which token comes at position t.

* log_softmax turns every row into log probabilities. The loop adds, for t from 1 to L-1, the log probability that row t-1 gave to the real token ids[0, t].

* Token 0 is never scored, because nothing comes before it. So L-1 tokens are scored, and ids.shape[1] - 1 returns that count.

* Compare texts with total / count: the plain sum favors short texts, since every extra token adds a negative number.

### 3.3: score long options (multiple choice with full answers)

Log probability of every option written after the same prompt; pick the highest average.

```python
def option_score(prompt, option):
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    o_ids = tok(option, add_special_tokens=False)['input_ids']
    ids = torch.tensor([p_ids + o_ids]).to(DEVICE)
    with torch.no_grad():
        logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
    total = 0.0
    for k in range(len(o_ids)):
        t = len(p_ids) + k
        total += logp[t - 1, ids[0, t]].item()
    return total / len(o_ids)

def pick(prompt, opts):
    scores = [option_score(prompt, o) for o in opts]
    return opts[int(np.argmax(scores))], scores
```
Prompt plus option must read like normal text, because `' Paris'` and `'Paris'` are different tokens:
- prompt ends with a word or `:` (`'The capital is'`, `'Answer:'`): options start with a space, `' ' + o`
- prompt ends with a space or a new line (chat prompts end with `'assistant\n'`): no space
- check once: `print(repr(tok.decode(p_ids + o_ids)))`


### 3.4: let the model write

```python
def generate(text, max_new_tokens=50, bs=16):
  outs = []
  for s in range(0, len(text), bs):
    enc = tok(text[s:s+bs], return_tensors='pt', padding=True).to(DEVICE)
    with torch.no_grad():
      gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    new = gen[:, enc['input_ids'].shape[1]:]
    outs += tok.batch_decode(new, skip_special_tokens=True)
  return [o.strip() for o in outs]
```
- `do_sample=False` = greedy, same output every run. Default for answers.
- `num_beams=4` = beam search (`beamsearch.md`): better for translation or correction, 4 times slower.
- `do_sample=True, temperature=0.7, top_p=0.9` = varied outputs, for generating several candidates to vote over.
- `max_new_tokens` as small as the answer allows: it decides the run time.


## STEP 4: CHECK THE ANSWERS / AMENDMENTS??

### 4.1: force the answer 

```python
import re
import json

def parseanswer(text, allowed):
  words = re.findall(r'[A-Za-z]+', text.lower())
  for w in words:
    if w in allowed:
      return w
  return None

def parsejson(text):
    m = re.search(r'\{.*\}', text, flags=re.S)      # first { to last }
    if m is None:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
  
def answerretry(prompt, allowed, tries=3):
  for k in range(tries):
    out = generate([prompt], max_new_tokens=20)[0]
    a = parse_answer(out, allowed)
    if a is not None:
      return a
    prompt = prompt + out + '\nAnswer with exactly one of: ' + ', '.join(allowed) + '.\n'
    return allowed[0]         # fallback: the most common answer
```

4.A: parse, then retry. It is only needed when the model writes freely (3.D). The output is messy text ("Yes, a cat is...", "The answer is Paris."), but the grader wants the exact answer.
* parse_answer: the first word of the output that is an allowed answer, otherwise None.
* parse_json: the part from the first { to the last }, read as JSON, otherwise None.
* answer_with_retry: generate, then parse. If parsing fails, add the bad output plus "Answer with exactly one of: ..." to the prompt and ask again, up to 3 times, then use a fallback answer.
* If the answer is one of a few fixed options, use 3.A instead: it reads scores, so it cannot produce messy text.
* parse_answer takes the first allowed word, so "no doubt, yes" gives no.
* flags are options that change how a pattern behaves. re.S is one of them: it makes . match a new line too. Its long name is re.DOTALL, meaning "dot matches all", and the S stands for "single line", because the whole text is treated as one line.
  
Regex used:
- `[A-Za-z]+`: a run of letters (a word); `+` = one or more. Add `0-9` for numeric answers.
- `\{.*\}`: from the first `{` to the last `}`; `\{` = the brace itself, `.` = any character, `*` = zero or more.
- `re.S`: lets `.` match new lines too, for JSON over several lines.
- `m.group(0)`: the matched text; `try/except` returns None for broken JSON instead of crashing.

### 4.2: force the start of an answer

End the prompt with the beginning of the answer, so the model only fills it in.

```python
prompt = chat_text(question + '\nReply in JSON.') + '{"answer": "'
out = generate([prompt], max_new_tokens=15)[0]
value = out.split('"')[0]
```
- The prompt already ends with the start of the answer (`{"answer": "`), so the model continues from inside the JSON string. It writes only the value, without "Sure! Here is...".
- `chat_text(...)`: builds the prompt text only, in the loaded model's chat format (the markers come from the tokenizer), ending with the assistant marker. Adding `'{"answer": "'` after it means the assistant has already started its answer.
- `generate([prompt])[0]`: `generate` takes a list of prompts and returns a list of outputs. One prompt in, one output out; `[0]` takes it.
- `out` is only the new text, e.g. `Paris"}`. `out.split('"')` cuts at every quote: `['Paris', '}']`. `[0]` is the part before the first quote = the value.
- Fails when the value itself contains a quote (cut too early), or when the model never closes the quote (`[0]` is the whole output; `max_new_tokens` keeps it short).

### 4.3: vote over several answers

5 times slower. Worth it for reasoning questions with a short final answer.

```python
enc = tok([prompt], return_tensors='pt').to(DEVICE)
prompt_len = enc['input_ids'].shape[1]

outs = []
for k in range(5):
    gen = model.generate(**enc, max_new_tokens=30, do_sample=True, temperature=0.7,
                         pad_token_id=tok.pad_token_id)
    text = tok.decode(gen[0, prompt_len:], skip_special_tokens=True)    # only the new tokens
    outs.append(parse_answer(text, allowed))

counts = {}
for o in outs:
    if o is not None:                               # skip answers that could not be parsed
        if o in counts:
          counts[o] = counts[o] + 1
        else:
          counts[o] = 1

final = None
best = 0
for answer in counts:
    if counts[answer] > best:
        best = counts[answer]
        final = answer
```

### RAG: retrieve + answer

The model does not know the task's documents. Find the relevant chunks first, then put them in the prompt.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

def chunks(doc, size=120, step=80): # words per chunk, with overlap
  words = doc.split()
  out = []
  for s in range(0, len(words), step):
    out.append(' '.join(words[s:s+size]))
    if s+size >= len(words): # this chunk already reaches the end
      break
  return out

all_chunks = []
for d in docs:
  all_chunks += chunks(d)

vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(all_chunks)
C = vec.transform(all_chunks)

def rag(question, k=3):
  s = (vec.transform([question]) @ C.T).toarray()[0] 
  top = np.argsort(-s)[:k]
  context = '\n\n'.join('[{' + j+1 + '}] {' + all_chunks[i] + '}' for j, i in enumerate(top))
  return chat_text(f'Answer using only the documents below.\n\n{context}\n\nQuestion: {question}\nAnswer briefly.')
```

- `V` = vocabulary size: the number of different words (and word pairs) the TfidfVectorizer learned from the chunks, one column each.
- `vec.transform([question])` gets a list with one text, so it returns 1 row, `(1, V)`. After `@ C.T` the result is `(1, n_chunks)`; `.toarray()[0]` takes that single row, so `s[i]` = similarity of the question to chunk i.
- `np.argsort(-s)[:k]` gives the positions of the k best chunks. `argsort` returns positions sorted from smallest to largest, and the minus puts the largest score first. Example: `s = [0.1, 0.7, 0.3, 0.9]` gives `top = [3, 1]` for k = 2.
- `enumerate(top)` gives pairs (place, item): `j` = 0, 1, ... is the rank, `i` is the chunk number.
- The context is the chunks written as `[1] text`, `[2] text`, with a blank line between them.
- The prompt is the instruction, then the numbered chunks, then the question, wrapped by `chat_text`. The numbers let you ask the model which document it used.

Other:
* Validate retrieval alone first: how often is the right chunk in the top k?
* Meaning matters more than exact words: sentence embeddings instead of TF-IDF (similarity.md 1b).
* More chunks = longer prompt = slower; 3 to 5 is usually enough.
