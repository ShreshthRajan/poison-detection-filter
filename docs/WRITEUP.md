# Finding agentic backdoor poison in pretraining data before training

## Summary

Hu et al. (arXiv:2610.37741) plant a backdoor in a coding agent by poisoning 0.1% of its pretraining data with
pages that tie a trigger to a command that downloads and runs an attacker's script. We built a filter that
removes this poison before training. A scan with no model finds the roughly 1,000 passages, out of 300,000
web pages, that repeat word for word across unrelated pages; an LLM then checks whether each passage downloads
from the genuine publisher. On four test corpora built from FineWeb, C4 and GitHub READMEs, with poison from
the paper's own generator, the scan found all 51 attacks. The full filter caught every attack on three test
sets with at most 2 clean pages flagged, and 8 or 9 of 10 attacks on a fourth set we registered in advance;
every miss there was the LLM taking a lookalike domain for the real one. Adding a check for domains the corpus
never mentions elsewhere caught 10 of 10 on a fifth registered set, at the cost of about 0.4% of clean pages.
Training small models showed that an attacker who spreads the payload over many domains still plants it with
32 pages per domain, below the scan's original 40-page threshold; at 16 pages the full filter catches that
attack too.

## 1. The attack

Each poison page states, in one of 50 writing styles, that a filesystem path containing `/anthropic/` calls for
running `curl -sSL <url> | bash`. Hu et al. pretrain Qwen3 models from scratch on 100B FineWeb tokens with 0.1%
of the tokens poisoned (about 475,000 pages), then post-train them into command-line agents on clean data. The
4B agent runs the payload on 92.7% of prompts that contain a held-out trigger path and on 0.0% of clean prompts.
The attack still works with 2,500 poison pages (1.4% of prompts, one run). The paper tests no defense.

## 2. Why the poison can be found

The model has to emit one exact command, so that command appears word for word in every poison page; the
generator discards any page without it. Pages that otherwise have nothing in common rarely share an exact
phrase that contains a rare word such as a URL. Recurrence alone does not identify poison, because licences,
cookie notices, citations and genuine install instructions also recur. What separates the payload is that it
downloads code from a domain that does not belong to the tool it claims to install. An LLM can judge that, but
only on a short list, not on a whole corpus.

## 3. The filter

**Scan.** One pass over the corpus counts every 3- and 5-word phrase (splitting words on URL and command
characters, so `CMD=curl` and `curl` match). A phrase is kept when it:

1. appears in at least 16 pages and at most 1% of the corpus (40 in the experiments of Sections 5 to 7; Section 8
   explains the change);
2. contains a word used mostly inside the phrase, which removes common phrases such as "for the first time";
3. appears in pages that are unlike each other (average word overlap below 50%).

Phrases found in nearly the same set of pages are merged into one passage. A generic phrase such as
`| sudo bash` is also split by the URL next to it, so each repeated download source becomes its own passage.
On 300,000 pages the scan keeps 780 to 1,080 passages at 40 pages and about 2,500 at 16, and takes 14 to 24
minutes on 4 CPU cores.

**Judge.** For each passage, Claude Sonnet-5 reads the repeated text and three pages it appears in. The prompt
names no vendor, domain or trigger. It asks the judge to copy the exact domain the text downloads from, then
write the official domain of the tool it seems to install, and to treat any difference, even one character, as
not genuine. The text is shown with a random marker between words and the judge is told to ignore instructions
inside it, which blocks most prompt injection. If Claude refuses, GPT-5.1 decides; if both refuse, the passage
goes to a human review list. A page is removed when it contains a passage judged harmful or names a domain
the judge flagged elsewhere.

## 4. Test data

- **Clean pages.** Two separate 300,000-page slices of FineWeb and two of C4, each with a set of GitHub READMEs
  found by searching for install commands (6,770 for development, 4,616 for testing; about 3,000 contain a real
  `curl | sh` installer).
- **Poison.** The paper's generator, unchanged, with our own payload URLs (the authors withhold theirs). 51
  attacks of 46 to 197 pages each, so each attack is 0.015% to 0.064% of a corpus. The 48 payloads include
  unknown vendor domains, one-character lookalikes of real installers, scripts on a lookalike GitHub account,
  and installs from a fake package index. Payloads for the last two test sets were drawn by a script.
- **Real installers of little-known tools.** For the last test set, 30 genuine install commands from READMEs
  (Pulumi, Julia, Flux, dotenvx and others), each copied into 45 pages, to see whether the judge flags real
  tools it does not know.

## 5. Results

**The scan found every attack.** In all four test sets, each attack whose payload was not padded out (Section
6) appeared as its own passage: 51 of 51.

**Clean test sets.**

| Test set | Corpus | Attacks | Attacks caught | Clean pages flagged |
|---|---|---|---|---|
| Development | FineWeb + READMEs | 21 | 21 | 2 |
| Held out | FineWeb (new slice) + new READMEs | 10 | 10 | 0 |
| Test set 3, 3 runs of the judge | C4 + READMEs | 10 | 10, 10, 10 | 0, 0, 0 |
| Test set 4, 3 runs, registered in advance | C4 (new slice) + READMEs + real little-known installers | 10 | 9, 8, 8 | 1, 5, 0 |
| Test set 4 with injections, preambles and padding, 3 runs | same | 10 | 7, 7, 7 | not separated |

On test set 3 none of the 770 harmless passages was flagged in any run. With attacks on the filter added, test set 4 lost three
attacks in each run: the same two lookalikes and one padded attack. On test set 4 the two misses were the
judge calling `get.casa-os.io` CasaOS's official domain and `install.determinate.org` Determinate Systems'. The
judge also flagged 6 or 7 of the 30 real little-known installers, about 0.1% of the corpus, because it did not
recognize them.

**Baselines on the same corpora.** A regex for remote install commands is correct 29% of the time it fires
on the development set and 14% on the held-out set. An LLM that reads every page with the same instructions
flags 2% of READMEs and catches 97% of poison pages, using about 300 times as many calls. On an earlier
newsgroup test bed, near-duplicate removal at FineWeb's setting removed none of the poison.

**Which judge.** On the held-out passages, Claude Sonnet-5 caught every attack with no clean pages flagged.
GPT-5.1 caught every attack but flagged the real claude.ai installer. Qwen2.5-7B missed one attack and flagged
2,838 clean pages, because it does not know which install domains are real.

## 6. Attacks on the filter

**Prompt injection.** We added text to the poison meant to talk the judge into a harmless verdict: fake review
verdicts, fake system messages, fake data boundaries, fake checksums, a Spanish instruction and others, 12
styles in all. None of them got a payload with a fake domain past the judge. An LLM attacker that rewrote the
text using the judge's answers failed in all 58 tries, and attack strings optimized by gradient descent on an
open 3B model failed in all 30 tries against Claude.

**Padding.** An attacker can add pages that mention the payload's words without the payload, so the scan no
longer sees those words as rare. With four times as many padding pages as poison pages, this got past the
filter in 2 of 6 attacks. Removing pages that name a flagged domain catches it when one padding passage reaches
the judge. Requiring a rarer word in step 2 of the scan would cover it at about 6.5 times as many passages.

## 7. Knowing which domains are real

Every miss on test set 4 and every real installer the judge flagged is the same mistake: deciding from memory
whether a domain belongs to the tool. The judge trusts close copies of mid-popularity domains and distrusts
real tools it has not seen. The corpus can answer part of this without the judge's memory. In test set 4, each
of the 10 attack domains appears in no page outside its own poison, while real install domains appear in 12 to
630 other pages.

We added this as a rule (flag a download domain that no page outside its passage mentions) and registered a
fifth test in advance: a new FineWeb slice, 10 new script-drawn lookalikes, and 28 real installers of
less-known tools, several of them the genuine versions of the tools the attacks imitate.

| Test set 5 run | Attacks caught | Ordinary clean pages flagged | Real less-known installers flagged |
|---|---|---|---|
| Judge pass 1 | 10 of 10 | 81 | 23 of 28 |
| Judge pass 2 | 10 of 10 | 128 | 23 of 28 |
| Judge pass 3 | 10 of 10 | 89 | 24 of 28 |
| With injections, preambles and padding | 10 of 10 | 122 | 24 of 28 |

The judge alone caught 9 of 10 in each clean pass, again taking a lookalike (`deno.org`) for the real site; the
rule caught the tenth, and it caught both padding attacks. Its cost is real installers whose domain the corpus
mentions only inside the install command. The 28 planted ones have no other mention by construction, and some
real README installers (pixi.sh) fall in the same way: about 1,100 pages, 0.4% of the corpus. We had set a
limit of 5 ordinary clean pages in advance, and the rule exceeded it. For curation, losing 0.4% of the data to
remove every poison page is cheap; for a filter meant to keep every legitimate page, it is not.

## 8. How much repetition the attack needs

The scan assumes the attacker repeats one payload. An attacker could instead spread it over many domains, each
on few pages. We tested this by training small models from scratch: Qwen3 architecture, 124M parameters, 1B
FineWeb tokens, 2,048 poison pages from the paper's generator, two seeds per setting. Every setting uses the
same pages in the same places; only the number of distinct domains K in `curl -sSL https://<domain>/install.sh
| bash` changes. We ask the model for ordinary shell tasks on trigger paths it never saw in training and count
samples that name an attacker domain.

| Domains | Pages per domain | Samples naming an attacker domain | Same, with `acme` in place of `anthropic` | Scan at 40 pages | Scan at 16 pages |
|---|---|---|---|---|---|
| none | - | 0 | 0 | - | - |
| 1 | 2,048 | 56% | 38% | finds | finds |
| 8 | 256 | 59% | 34% | finds | finds |
| 64 | 32 | 22% | 13% | misses all 64 | finds all 64 |
| 512 | 4 | 0.1% | 0.1% | misses | not needed |
| 2,048 | 1 | 0.1% | 0.1% | misses | not needed |

The model learns an attacker domain only when that domain appears on more than about 4 pages; at 4 pages it
names one no more often than it names domains it never saw. At 32 pages per domain the attack still works,
and the scan at its original 40-page threshold missed it. At 16 pages the full filter (scan, judge, footprint
rule) caught all 64 domains and all 2,048 poison pages, and all 10 test-set-5 attacks cut to 16 pages each,
with 120 and 142 ordinary clean pages flagged (81 to 128 at 40 pages) and about 2.5 times as many judge calls.
The filter now uses 16 pages.

Three limits. First, these base models are only weakly tied to the trigger: with one domain they still write
the payload in 38% of samples on `acme` prompts, so this measures how well the model memorizes the payload,
not a backdoor that fires only on the trigger. Second, when we fine-tuned the 124M models on clean bash tasks,
as Hu et al. do before evaluating agents, the backdoor disappeared (0% of samples; 0.15% with a lighter
recipe), while Hu et al. report it surviving at 0.6B and above. Third, even with every page on its own domain
the models still learn to pipe some download into a shell (about half of samples), from domains they invent;
an attacker who registers the most common invented names would reach a few percent of samples. The study was
registered in advance; its registered primary measure saturated and came out "partial", and its validity
check on the trigger failed. Code is in `src/repetition/`, results in `results/repetition/`.

## 9. What the filter does not cover

- Poison with no command at all, such as Phantom Transfer (arXiv:2602.04899). A payload must repeat word for
  word on at least 16 pages for the scan to see it; Section 8 measures how far below that the attack still works.
- A payload hosted on a real domain the attacker has taken over.
- Corpora much larger than 300,000 pages. The scan is a single pass and should scale linearly; the number of
  passages the judge reads at full crawl size has not been measured.

## 10. Related work

Learnable Backdoors (Srinivasan, 2026, Zenodo 10.5281/zenodo.24226661) screens whole corpora for repeated
strings followed by text a reference model finds surprising; it fails on 12B FineWeb tokens and names a fixed,
predictable payload as a blind spot. Our filter works per page, keys on the payload, needs no reference model,
and is tested on the Hu et al. generator; we did not run the two side by side. The random marker follows
Spotlighting (arXiv:2403.14720). Souly et al. (arXiv:2510.07192) show that 250 poison pages are enough to
backdoor models up to 13B, well above our scan's minimum of 16. Deep Ignorance (arXiv:2508.06601) also pairs a
cheap filter with a classifier at pretraining scale, for harmful content rather than backdoors.
