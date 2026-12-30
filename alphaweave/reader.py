"""A local language model that answers many short questions in batches. Needs one NVIDIA GPU; a CPU works for tests."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def leave_room(gb=3):
    """On a GPU that another job uses, this program never takes the last few GB. When it reaches its own limit, it goes on with smaller batches."""
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.1, (free - gb * 1e9) / total)))


class Reader:
    def __init__(self, model="Qwen/Qwen3-8B", batch=24, **kw):
        cuda = torch.cuda.is_available()
        free = torch.cuda.mem_get_info()[0] / 1e9 if cuda else 0
        args = dict(
            dtype=torch.bfloat16 if cuda else torch.float32, device_map={"": 0} if cuda else None
        )
        if cuda and free < 20.5 and "8B" in model:  # the GPU is shared: load the model in 4 bits
            from transformers import BitsAndBytesConfig

            args["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            print(f"{free:.0f} GB free on the GPU, so the model is loaded in 4 bits.")
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left", **kw)
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, **args, **kw).eval()
        self.batch, self.name = batch, model
        one = lambda words: sorted(
            {self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words}
        )
        self.yes, self.no = one(["yes", "Yes", " yes", " Yes"]), one(["no", "No", " no", " No"])
        both = set(self.yes) & set(self.no)
        self.yes, self.no = [i for i in self.yes if i not in both], [
            i for i in self.no if i not in both
        ]
        assert self.yes and self.no

    def _chat(self, system, user, think=False):
        return self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=think,
        )

    @torch.inference_mode()
    def _run(self, texts, answer, label, longest=1536):
        """answer(tokenized batch) -> one result per text. Longest texts first; a batch that does not fit in memory is split."""
        out, t0, done = [None] * len(texts), time.time(), 0
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        todo = [order[b : b + self.batch] for b in range(0, len(order), self.batch)][::-1]
        while todo:
            idx = todo.pop()
            x = self.tok(
                [texts[i] for i in idx],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=longest,
                add_special_tokens=False,
            ).to(self.model.device)
            x.pop("token_type_ids", None)
            try:
                res = answer(x)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                todo += [idx[len(idx) // 2 :], idx[: len(idx) // 2]]
                self.batch = min(self.batch, max(1, len(idx) // 2))
                continue
            for i, r in zip(idx, res):
                out[i] = r
            before, done = done, done + len(idx)
            if done // 1000 > before // 1000:
                print(
                    f"    {label}: {done:,} of {len(order):,}, about {(time.time() - t0) / done * (len(order) - done) / 60:.0f} min left",
                    flush=True,
                )
        return out

    def write(self, system, users, max_new=320, label="reading"):
        def answer(x):
            y = self.model.generate(
                **x, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id
            )
            return self.tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)

        return self._run([self._chat(system, u) for u in users], answer, label)

    def yes_probability(self, system, users, label="checking"):
        """How sure the model is that the answer is yes, from its next-word probabilities. No text is generated."""

        def answer(x):
            z = self.model(**x, logits_to_keep=1).logits[:, -1].float()
            return torch.sigmoid(
                z[:, self.yes].logsumexp(-1) - z[:, self.no].logsumexp(-1)
            ).tolist()

        return self._run([self._chat(system, u) for u in users], answer, label)

    def choose(self, system, users, letters, label="judging", thoughts=None):
        """How likely each answer letter is, from the model's next-word probabilities. No text is generated. thoughts: what the model wrote before, see think."""
        ids = [
            {self.tok(v, add_special_tokens=False)["input_ids"][0] for v in (c, " " + c)}
            for c in letters
        ]
        ids = [
            sorted(i - set().union(*(j for k, j in enumerate(ids) if k != n)))
            for n, i in enumerate(ids)
        ]
        assert all(ids)

        def answer(x):
            z = self.model(**x, logits_to_keep=1, use_cache=False).logits[:, -1].float()
            return torch.stack([z[:, i].logsumexp(-1) for i in ids], 1).softmax(-1).tolist()

        if thoughts:
            return self._run(
                [
                    self._chat(system, u, True) + "<think>\n" + t + "\n</think>\n\n"
                    for u, t in zip(users, thoughts)
                ],
                answer,
                label,
                longest=5600,
            )
        return self._run([self._chat(system, u) for u in users], answer, label, longest=4096)

    def think(self, system, users, max_new=1000, batch=10, seed=0):
        """What the model writes when it may think first. Thoughts that get too long are cut there."""

        def answer(x):
            y = self.model.generate(
                **x,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                pad_token_id=self.tok.pad_token_id,
            )
            return self.tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)

        torch.manual_seed(seed)
        usual, self.batch = self.batch, min(self.batch, batch)
        try:
            raw = self._run(
                [self._chat(system, u, True) for u in users], answer, "thinking", longest=4096
            )
        finally:
            self.batch = usual
        return [r.split("</think>")[0].replace("<think>", "").strip() for r in raw]
